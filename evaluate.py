"""Evaluate a trained run: grading, segmentation, calibration, evidence-gated deferral, external test.

    python evaluate.py --run outputs/D_s42
Writes results.json, predictions_*.csv and figures into the run folder.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from data import (LESIONS, MEAN, STD, FundusDataset, build_fgadr_records, build_idrid_grade_records,
                  build_idrid_seg_records, build_ddr_grade_records, build_ddr_seg_records, split_records)
from metrics import (bootstrap_ci, dice_iou_from_stats, grading_metrics, reliability, risk_at_coverage,
                     risk_coverage)
from model import CLOEN, VARIANTS, evidence_cum, grade_probs, inconsistency, predict_grade

COLORS = {"MA": (255, 0, 0), "HE": (255, 128, 0), "EX": (255, 255, 0),
          "SE": (0, 255, 255), "IRMA": (255, 0, 255), "NV": (0, 255, 0)}


@torch.no_grad()
def infer(model, loader, mc, device, amp):
    model.eval()
    R = {k: [] for k in ["id", "y", "logits", "mc_logits", "area", "score", "inter", "psum", "tsum", "avail"]}
    for b in loader:
        x = b["image"].to(device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            f = model.features(x)
        h = f["head_input"].float()
        model.eval()
        R["logits"].append(model.head(h).float().cpu())
        model.enable_mc_dropout()
        R["mc_logits"].append(torch.stack([model.head(h).float().cpu() for _ in range(mc)], 0))
        model.eval()
        R["id"] += list(b["id"]); R["y"].append(b["grade"]); R["avail"].append(b["seg_avail"])
        if model.use_seg:
            R["area"].append(f["lesion_area"].cpu()); R["score"].append(f["lesion_score"].cpu())
            pr = (torch.sigmoid(f["seg_logits"].float()) > 0.5).float().cpu()
            t = b["mask"]
            R["inter"].append((pr * t).sum((2, 3))); R["psum"].append(pr.sum((2, 3))); R["tsum"].append(t.sum((2, 3)))
    out = {"id": np.array(R["id"])}
    for k in ["y", "logits", "area", "score", "inter", "psum", "tsum", "avail"]:
        out[k] = torch.cat(R[k]).numpy() if R[k] else None
    out["mc_logits"] = torch.cat(R["mc_logits"], 1).numpy()
    return out


def fit_temperature(logits, y, ordinal):
    lg, yt = torch.tensor(logits), torch.tensor(y)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        cls, _ = grade_probs(lg, ordinal, T=logT.exp())
        loss = -torch.log(cls[torch.arange(len(yt)), yt].clamp_min(1e-8)).mean()
        loss.backward()
        return loss
    opt.step(closure)
    # keep T in a sane range; T outside [0.05, 20] means the val set is too small or the model is broken
    return float(logT.detach().clamp(-3, 3).exp())


def summarize(R, ordinal, T, cfg):
    """MC-averaged probabilities + uncertainty and inconsistency scores."""
    mc = torch.tensor(R["mc_logits"])
    cls_s, cum_s = zip(*[grade_probs(mc[m], ordinal, T) for m in range(mc.shape[0])])
    cls_s, cum_s = torch.stack(cls_s), torch.stack(cum_s)
    cls, cum = cls_s.mean(0), cum_s.mean(0)
    ent = -(cls * cls.clamp_min(1e-8).log()).sum(1)
    exp_ent = -(cls_s * cls_s.clamp_min(1e-8).log()).sum(2).mean(0)
    p_ref = cls[:, cfg["referable_from"]:].sum(1)
    S = {"cls": cls.numpy(), "cum": cum.numpy(), "pred": predict_grade(cls, cum, ordinal).numpy(),
         "u_msp": (1 - cls.max(1).values).numpy(), "u_entropy": ent.numpy(), "u_mi": (ent - exp_ent).numpy(),
         "u_ref": (1 - (2 * p_ref - 1).abs()).numpy()}
    if R["area"] is not None:
        ev = evidence_cum(torch.tensor(R["area"]), torch.tensor(R["score"]), cfg["loss"]["he_area_tau"])
        S["u_incons"] = inconsistency(cum, ev, cfg["loss"].get("consist_levels", (0, 1, 2, 3))).numpy()
        S["evidence_cum"] = ev.numpy()
    return S


def ref_error(S, y, rf):
    return ((S["pred"] >= rf) != (y >= rf)).astype(float)


def zstats(x):
    return float(x.mean()), float(x.std() + 1e-8)


def combined(S, a, st):
    (m1, s1), (m2, s2) = st
    return a * (S["u_entropy"] - m1) / s1 + (1 - a) * (S["u_incons"] - m2) / s2


def grading_block(S, y, rf, B):
    m = grading_metrics(y, S["pred"], S["cls"], S["cum"], rf)
    ci = bootstrap_ci(lambda i: grading_metrics(y[i], S["pred"][i], S["cls"][i], S["cum"][i], rf), len(y), B)
    return {k: {"value": float(v), "ci95": ci.get(k)} for k, v in m.items()}


def seg_block(R, B):
    if R["inter"] is None or R["avail"].sum() == 0:
        return None
    inter, psum, tsum = (R[k] * R["avail"] for k in ("inter", "psum", "tsum"))
    d, iou = dice_iou_from_stats(inter, psum, tsum)

    def fn(i):
        dd, _ = dice_iou_from_stats(inter[i], psum[i], tsum[i])
        return {f"dice_{l}": dd[j] for j, l in enumerate(LESIONS)}
    ci = bootstrap_ci(fn, len(inter), B)
    return {l: {"dice": None if np.isnan(d[j]) else float(d[j]), "iou": None if np.isnan(iou[j]) else float(iou[j]),
                "dice_ci95": ci.get(f"dice_{l}")} for j, l in enumerate(LESIONS)}


def selective_block(S, y, rf, scores, outpng, title):
    res, plt_rows = {}, []
    err = ref_error(S, y, rf)
    for name, sc in scores.items():
        cov, risk, aurc = risk_coverage(sc, err)
        res[name] = {"aurc_referral": aurc, "risk@cov0.8": risk_at_coverage(cov, risk, 0.8),
                     "risk@cov0.9": risk_at_coverage(cov, risk, 0.9), "risk@cov1.0": float(risk[-1])}
        plt_rows.append((name, cov, risk))
    plt.figure(figsize=(4, 3.2))
    for name, cov, risk in plt_rows:
        plt.plot(cov, risk, label=name)
    plt.xlabel("Coverage (fraction not deferred)"); plt.ylabel("Referral error"); plt.title(title, fontsize=9)
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(outpng, dpi=300); plt.close()
    return res


def plot_reliability(S, y, outpng, title):
    r = reliability(S["cls"], y)
    plt.figure(figsize=(3.2, 3.2))
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    if len(r):
        plt.bar(r[:, 0], r[:, 1], width=1 / 15, edgecolor="k", alpha=0.7, label="accuracy")
    plt.xlabel("Confidence"); plt.ylabel("Accuracy"); plt.title(title, fontsize=9)
    plt.tight_layout(); plt.savefig(outpng, dpi=300); plt.close()


@torch.no_grad()
def lesion_figure(model, ds, idxs, S, y, defer_score, outpng, device):
    n = len(idxs)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.6))
    axes = np.array(axes).reshape(2, n)
    for c, i in enumerate(idxs):
        b = ds[i]
        f = model.features(b["image"][None].to(device))
        prob = torch.sigmoid(f["seg_logits"].float())[0].cpu().numpy()
        img = (b["image"].permute(1, 2, 0).numpy() * STD + MEAN).clip(0, 1)
        img8 = (img * 255).astype(np.uint8)
        over_gt, over_pr = img8.copy(), img8.copy()
        for j, l in enumerate(LESIONS):
            for over, m in ((over_gt, b["mask"][j].numpy()), (over_pr, prob[j] > 0.5)):
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(over, cnts, -1, COLORS[l], 1)
        axes[0, c].imshow(over_gt); axes[0, c].set_title(f"GT grade {y[i]}", fontsize=8)
        axes[1, c].imshow(over_pr)
        axes[1, c].set_title(f"pred {S['pred'][i]} | defer {defer_score[i]:.2f}", fontsize=8)
        for a in axes[:, c]:
            a.axis("off")
    handles = [plt.Line2D([], [], color=np.array(COLORS[l]) / 255, label=l) for l in LESIONS]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(outpng, dpi=300); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mc", type=int, default=None)
    ap.add_argument("--boot", type=int, default=None)
    ap.add_argument("--idrid_root", default=None, help="IDRiD folder (overrides the run's config)")
    ap.add_argument("--ddr_root", default=None, help="DDR folder (second external test set)")
    ap.add_argument("--deterministic", action="store_true",
                    help="one pass with dropout off instead of MC-Dropout; writes results_det.json")
    ap.add_argument("--external_only", action="store_true",
                    help="only IDRiD (plus FGADR val for temperature); writes results_external.json")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    if args.idrid_root:
        cfg["paths"]["idrid_root"] = args.idrid_root
    if args.ddr_root:
        cfg["paths"]["ddr_root"] = args.ddr_root
    if "ddr" not in cfg:                     # runs trained with older code: take the DDR layout from config.yaml
        cfg["ddr"] = yaml.safe_load(open(Path(__file__).parent / "config.yaml")).get("ddr", {})
    ec = cfg["eval"]
    mc, B = args.mc or ec["mc_passes"], args.boot or ec["bootstrap"]
    variant = cfg["run"]["variant"]
    v = VARIANTS[variant]
    rf = cfg["referable_from"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["train"]["amp"]

    model = CLOEN(cfg, variant).to(device)
    model.load_state_dict(torch.load(run / "best.pth", map_location=device, weights_only=False)["model"])

    def loader(recs):
        ds = FundusDataset(recs, cfg["data"]["img_size"], train=False, cache_dir=cfg["paths"]["cache_dir"],
                           color_norm=cfg["data"].get("color_norm", "none"))
        return ds, DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=False,
                              num_workers=cfg["data"]["num_workers"])

    splits = split_records(build_fgadr_records(cfg), cfg["paths"]["split_csv"])
    sets = {"val": splits["val"]} if args.external_only else {"val": splits["val"], "test": splits["test"]}
    if cfg["paths"].get("idrid_root") and Path(cfg["paths"]["idrid_root"]).exists() and not args.ddr_root:
        sets["idrid_grade"] = build_idrid_grade_records(cfg)
        sets["idrid_seg"] = build_idrid_seg_records(cfg)
    if args.ddr_root:
        if not Path(args.ddr_root).exists():
            raise SystemExit(f"DDR folder not found: {args.ddr_root!r}")
        sets["ddr_grade"] = build_ddr_grade_records(cfg)
        sets["ddr_seg"] = build_ddr_seg_records(cfg)
    if args.external_only and not any(k.startswith(("idrid", "ddr")) for k in sets):
        raise SystemExit("no external set found (use --idrid_root or --ddr_root)")
    R, DS = {}, {}
    for name, recs in sets.items():
        if recs:
            DS[name], dl = loader(recs)
            R[name] = infer(model, dl, mc, device, amp)
            if args.deterministic:            # a single deterministic pass replaces the MC passes
                R[name]["mc_logits"] = R[name]["logits"][None]
            print(f"inferred {name}: {len(recs)} images")

    T = fit_temperature(R["val"]["logits"], R["val"]["y"], v["ordinal"])
    S = {k: summarize(r, v["ordinal"], T, cfg) for k, r in R.items()}
    results = {"variant": variant, "seed": cfg["run"]["seed"], "temperature": T,
               "mc_passes": 1 if args.deterministic else mc}
    suffix = "_det" if args.deterministic else ""

    # choose the entropy/inconsistency mixing weight on validation only
    alpha, st = None, None
    if v["use_seg"]:
        sv, yv = S["val"], R["val"]["y"]
        st = (zstats(sv["u_entropy"]), zstats(sv["u_incons"]))
        err = ref_error(sv, yv, rf)
        grid = np.linspace(0, 1, 11)
        aurcs = [risk_coverage(combined(sv, a, st), err)[2] for a in grid]
        alpha = float(grid[int(np.argmin(aurcs))])
        results["deferral_alpha"] = alpha

    for name in S:
        y = R[name]["y"]
        block = {}
        if (y >= 0).all():
            block["grading"] = grading_block(S[name], y, rf, B)
            scores = {"MSP": S[name]["u_msp"], "Entropy": S[name]["u_entropy"], "MI": S[name]["u_mi"],
                      "Referral boundary": S[name]["u_ref"]}
            if v["use_seg"]:
                scores["Inconsistency"] = S[name]["u_incons"]
                scores["CLOEN (combined)"] = combined(S[name], alpha, st)
            block["selective"] = selective_block(S[name], y, rf, scores, run / f"risk_coverage_{name}.png", name)
            plot_reliability(S[name], y, run / f"reliability_{name}.png", name)
        seg = seg_block(R[name], B)
        if seg:
            block["segmentation"] = seg
        results[name] = block
        df = pd.DataFrame({"id": R[name]["id"], "y": y, "pred": S[name]["pred"],
                           **{f"p{k}": S[name]["cls"][:, k] for k in range(S[name]["cls"].shape[1])},
                           "u_msp": S[name]["u_msp"], "u_entropy": S[name]["u_entropy"], "u_mi": S[name]["u_mi"],
                           "u_ref": S[name]["u_ref"]})
        if v["use_seg"]:
            df["u_incons"] = S[name]["u_incons"]
            df["defer_score"] = combined(S[name], alpha, st)
            for j, l in enumerate(LESIONS):
                df[f"area_{l}"] = R[name]["area"][:, j]
        if not (args.external_only and name == "val"):
            df.to_csv(run / f"predictions_{name}{suffix}.csv", index=False)

    if args.external_only:
        ext = "ddr" if args.ddr_root else "external"
        out_json = run / f"results_{ext}{suffix}.json"
        json.dump(results, open(out_json, "w"), indent=2)
        print(f"\nT={T:.3f}")
        for name in [k for k in results if k.startswith(("idrid", "ddr"))]:
            b = results[name]
            if "grading" in b:
                print(f"{name.upper()}  " + "  ".join(f"{k}={x['value']:.4f}" for k, x in b["grading"].items()))
            if "segmentation" in b:
                print(f"{name.upper()} Dice " + "  ".join(f"{l}={x['dice']:.3f}" for l, x in b["segmentation"].items()
                                                      if x["dice"] is not None))
        print(f"saved {out_json}")
        return

    if v["use_seg"] and not args.deterministic:
        st_ = S["test"]; y = R["test"]["y"]
        d = st_["u_ref"]
        conf = np.where(st_["pred"] == y)[0]
        conf = conf[np.argsort(d[conf])][: ec["n_figure_examples"] // 2]
        defer = np.argsort(-d)[: ec["n_figure_examples"] // 2]
        lesion_figure(model, DS["test"], list(conf) + list(defer), st_, y, d, run / "lesion_examples_test.png", device)

    json.dump(results, open(run / f"results{suffix}.json", "w"), indent=2)
    t = results["test"]["grading"]
    print(f"\nT={T:.3f}  alpha={alpha}")
    print("TEST  " + "  ".join(f"{k}={x['value']:.4f}" for k, x in t.items()))
    if "segmentation" in results["test"]:
        print("TEST Dice " + "  ".join(f"{l}={x['dice']:.3f}" for l, x in results["test"]["segmentation"].items()
                                       if x["dice"] is not None))
    print("TEST AURC " + "  ".join(f"{k}={x['aurc_referral']:.4f}" for k, x in results["test"]["selective"].items()))
    print(f"saved {run / f'results{suffix}.json'}")


if __name__ == "__main__":
    main()
