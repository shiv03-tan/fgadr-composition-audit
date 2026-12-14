"""Train CLOEN or an ablation variant on FGADR.

    python train.py --variant D --seed 42
    python train.py --variant D --seed 42 --resume      # continue after an interruption
Outputs go to outputs/<variant>_s<seed>/ (best.pth, last.pth, log.csv, config.yaml).
"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from data import (FundusDataset, build_aptos_records, build_ddr_grade_records, build_fgadr_records,
                  split_records, style_key)
from losses import consistency_loss, corn_loss, seg_loss, corn_loss_per_sample
from metrics import cohen_kappa_score, dice_iou_from_stats, f1_score
from model import CLOEN, VARIANTS, evidence_cum, grade_probs, predict_grade


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_loader(recs, cfg, train):
    dc = cfg["data"]
    style = dc.get("style") if dc.get("style", {}).get("enabled", False) else None
    ds = FundusDataset(recs, dc["img_size"], train=train, cache_dir=cfg["paths"]["cache_dir"],
                       color_norm=dc.get("color_norm", "none"), style=style)
    n_draw = dc.get("samples_per_epoch") or len(recs)
    nw = dc["num_workers"]
    sampler = None
    if train and dc.get("sampler", "none") == "group_grade":
        # within each grade, give filename groups (_1 vs _2/_3) equal total weight; grade mix unchanged
        g = np.array([r["grade"] for r in recs])
        grp = np.array([int(str(r["id"]).endswith("_1")) for r in recs])
        w = np.zeros(len(recs))
        for k in np.unique(g):
            sel = g == k
            cells = np.unique(grp[sel])
            for c in cells:
                m = sel & (grp == c)
                w[m] = sel.sum() / (len(cells) * m.sum())
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(recs),
                                                         replacement=True)
    if train and dc.get("sampler", "none") == "style_grade":
        # v7: within each grade, every style cell (FGADR _1, FGADR _2/_3, DDR, APTOS) gets equal total weight
        g = np.array([r["grade"] for r in recs])
        key = np.array([style_key(r) for r in recs])
        w = np.zeros(len(recs))
        for k in np.unique(g):
            sel = g == k
            cells = np.unique(key[sel])
            for c in cells:
                m = sel & (key == c)
                w[m] = sel.sum() / (len(cells) * m.sum())
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), n_draw,
                                                         replacement=True)
    if train and dc.get("sampler", "none") == "sqrt_balanced":
        # oversample rare grades (e.g. grade 0): weight 1/sqrt(class count)
        g = np.array([r["grade"] for r in recs])
        cnt = np.bincount(g, minlength=cfg["num_grades"]).astype(float)
        w = 1.0 / np.sqrt(np.maximum(cnt[g], 1))
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(recs),
                                                         replacement=True)
    return DataLoader(ds, batch_size=dc["batch_size"], shuffle=train and sampler is None, sampler=sampler,
                      drop_last=train, num_workers=nw,
                      pin_memory=dc.get("pin_memory", False) and torch.cuda.is_available(),
                      persistent_workers=nw > 0)


def apply_overrides(cfg, items):
    """--set data.color_norm=graham  ->  cfg['data']['color_norm'] = 'graham' (value parsed as YAML)."""
    for it in items or []:
        key, val = it.split("=", 1)
        d = cfg
        *path, last = key.split(".")
        for k in path:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
        print(f"override: {key} = {d[last]!r}")


_DRO = {"q": torch.ones(3) / 3}


def compute_loss(out, batch, cfg, v, K):
    lc = cfg["loss"]
    y = batch["grade"]
    logs = {}
    if lc.get("group_dro", False):
        # group DRO (Sagawa et al., 2020) over three cells: _1 non-severe, _1 severe, _2/_3 severe
        if v["ordinal"]:
            per = corn_loss_per_sample(out["grade_logits"], y, K)
        else:
            per = torch.nn.functional.cross_entropy(out["grade_logits"].float(), y, reduction="none")
        cell = torch.where(batch["group"] < 0.5, torch.full_like(y, 2), (y >= 3).long())
        q = _DRO["q"].to(per.device)
        gl = torch.stack([per[cell == c].mean() if (cell == c).any() else per.sum() * 0 for c in range(3)])
        if torch.is_grad_enabled():
            present = torch.stack([(cell == c).any() for c in range(3)]).float()
            # update only the cells present in this batch and keep their total mass, so a cell that is
            # missing from a batch (e.g. _1 severe with batch size 4) is not shrunk by renormalisation
            mass = (q * present).sum()
            qp = q * torch.exp(lc.get("dro_eta", 0.01) * gl.detach()) * present
            q = torch.where(present > 0, qp * mass / qp.sum().clamp_min(1e-12), q)
            q = q.clamp_min(lc.get("dro_qmin", 0.05)); q = q / q.sum()       # floor: no cell is ever ignored
            _DRO["q"] = q.detach().cpu()
        l_grade = (q.detach() * gl).sum()
        logs["dro_q1sev"] = float(q[1])
    elif v["ordinal"]:
        l_grade = corn_loss(out["grade_logits"], y, K)
    else:
        l_grade = torch.nn.functional.cross_entropy(out["grade_logits"].float(), y)
    loss = lc["w_grade"] * l_grade
    logs["grade"] = l_grade.item()
    if v["use_seg"]:
        avail = batch["seg_avail"]
        if lc.get("seg_weights"):                    # v7: up-weight rare lesions (IRMA, NV) in the focal term
            avail = avail * torch.tensor(lc["seg_weights"], device=avail.device, dtype=avail.dtype)
        l_seg = seg_loss(out["seg_logits"], batch["mask"], avail, lc["focal_gamma"])
        loss = loss + lc["w_seg"] * l_seg
        logs["seg"] = l_seg.item()
    if "group_logit" in out:
        # adversary sees severe images only: there all three filename groups occur, so the group
        # carries no grade information and removing it cannot remove legitimate severity cues
        sev = (y >= 3).float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(out["group_logit"].float(), batch["group"],
                                                                   reduction="none")
        l_adv = (bce * sev).sum() / sev.sum().clamp_min(1.0)
        loss = loss + l_adv
        logs["adv"] = l_adv.item()
    if v["use_consist"]:
        _, cum = grade_probs(out["grade_logits"], v["ordinal"])
        ev = evidence_cum(out["lesion_area"].detach(), out["lesion_score"].detach(), lc["he_area_tau"])
        l_c = consistency_loss(cum, ev, lc["consist_margin"], lc.get("consist_levels", (0, 1, 2, 3)))
        loss = loss + lc["w_consist"] * l_c
        logs["consist"] = l_c.item()
    return loss, logs


@torch.no_grad()
def validate(model, loader, cfg, v, device):
    model.eval()
    K = cfg["num_grades"]
    ys, preds, losses = [], [], []
    inter, psum, tsum = [], [], []
    for b in loader:
        b = {k: (t.to(device, non_blocking=True) if torch.is_tensor(t) else t) for k, t in b.items()}
        with torch.autocast(device.type, enabled=cfg["train"]["amp"] and device.type == "cuda"):
            out = model(b["image"])
        loss, _ = compute_loss(out, b, cfg, v, K)
        losses.append(loss.item())
        cls, cum = grade_probs(out["grade_logits"], v["ordinal"])
        preds.append(predict_grade(cls, cum, v["ordinal"]).cpu()); ys.append(b["grade"].cpu())
        if v["use_seg"]:
            pr = (torch.sigmoid(out["seg_logits"].float()) > 0.5).float()
            t = b["mask"]
            inter.append((pr * t).sum((2, 3)).cpu()); psum.append(pr.sum((2, 3)).cpu()); tsum.append(t.sum((2, 3)).cpu())
    y = torch.cat(ys).numpy(); p = torch.cat(preds).numpy()
    res = {"val_loss": float(np.mean(losses)),
           "qwk": cohen_kappa_score(y, p, weights="quadratic", labels=list(range(K))),
           "macro_f1": f1_score(y, p, average="macro", labels=list(range(K)), zero_division=0)}
    if v["use_seg"]:
        d, _ = dice_iou_from_stats(torch.cat(inter).numpy(), torch.cat(psum).numpy(), torch.cat(tsum).numpy())
        res["dice_mean"] = float(np.nanmean(d))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--variant", default="D", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", action="extend", default=[], help="config overrides, e.g. data.color_norm=graham")
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. _cn -> outputs/C_s42_cn")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    apply_overrides(cfg, args.set)
    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seed(seed)
    v = VARIANTS[args.variant]
    K = cfg["num_grades"]
    run = Path(cfg["paths"]["out_dir"]) / f"{args.variant}_s{seed}{args.tag}"
    run.mkdir(parents=True, exist_ok=True)
    cfg["run"] = {"variant": args.variant, "seed": seed, "tag": args.tag, "overrides": args.set}
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"), sort_keys=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = split_records(build_fgadr_records(cfg), cfg["paths"]["split_csv"])
    extra = cfg["data"].get("extra_train") or []
    for name in extra:
        rec = (build_ddr_grade_records(cfg, key="train_sets", source="DDR") if name == "ddr"
               else build_aptos_records(cfg) if name == "aptos" else None)
        if rec is None:
            raise SystemExit(f"unknown extra_train entry: {name}")
        if not rec:
            raise SystemExit(f"extra_train: no {name} images found - check paths.{name}_root in config.yaml")
        print(f"extra training data: {name} {len(rec)} images"); splits["train"] += rec
    print({k: len(r) for k, r in splits.items()})
    tl, vl = make_loader(splits["train"], cfg, True), make_loader(splits["val"], cfg, False)

    model = CLOEN(cfg, args.variant).to(device)
    tc = cfg["train"]
    is_enc = lambda n: n.startswith(("seg.encoder", "backbone."))   # pretrained encoder gets the lower LR
    enc = [p for n, p in model.named_parameters() if is_enc(n)]
    rest = [p for n, p in model.named_parameters() if not is_enc(n)]
    opt = torch.optim.AdamW([{"params": enc, "lr": tc["lr_encoder"]}, {"params": rest, "lr": tc["lr_head"]}],
                            weight_decay=tc["weight_decay"])
    accum = cfg["data"]["accum_steps"]
    steps_per_epoch = max(1, len(tl) // accum)
    total, warm = tc["epochs"] * steps_per_epoch, tc["warmup_epochs"] * steps_per_epoch

    def lr_lambda(s):
        if s < warm:
            return (s + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = tc["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start, best, bad, log = 0, -1e9, 0, []
    if args.resume and (run / "last.pth").exists():
        ck = torch.load(run / "last.pth", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, bad, log = ck["epoch"] + 1, ck["best"], ck["bad"], ck["log"]
        print(f"resumed from epoch {start}")
        if bad >= tc["early_stop_patience"]:
            start = tc["epochs"]                       # run had already early-stopped: nothing to train
            print("this run had already finished (early stopping)")

    for ep in range(start, tc["epochs"]):
        if model.adv_weight > 0:   # DANN ramp: 0 -> adv_weight over training
            model.adv_lambda = model.adv_weight * (2 / (1 + math.exp(-10 * ep / tc["epochs"])) - 1)
        model.train()
        t0, run_logs = time.time(), []
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(tl):
            b = {k: (t.to(device, non_blocking=True) if torch.is_tensor(t) else t) for k, t in b.items()}
            with torch.autocast(device.type, enabled=use_amp):
                out = model(b["image"])
            loss, logs = compute_loss(out, b, cfg, v, K)
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            run_logs.append(logs)
        tr = pd.DataFrame(run_logs).mean().to_dict()
        val = validate(model, vl, cfg, v, device)
        # model selection: QWK, with lesion Dice as a small tie-breaker for joint models
        score = val["qwk"] + 0.1 * val.get("dice_mean", 0.0)
        row = {"epoch": ep, **{f"train_{k}": x for k, x in tr.items()}, **val,
               "lr_enc": opt.param_groups[0]["lr"], "time_s": round(time.time() - t0)}
        log.append(row)
        improved = score > best
        if improved:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val": val}, run / "best.pth")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "bad": bad, "log": log},
                   run / "last.pth")
        pd.DataFrame(log).to_csv(run / "log.csv", index=False)
        print(f"ep {ep:3d} | " + " ".join(f"{k}={x:.4f}" for k, x in {**tr, **val}.items())
              + f" | {row['time_s']}s" + ("  *best*" if improved else ""))
        if bad >= tc["early_stop_patience"]:
            print("early stopping"); break
    (run / "done.txt").write_text(f"best checkpoint: best.pth, epochs run: {len(log)}\n")
    print(f"done. best checkpoint: {run / 'best.pth'}")


if __name__ == "__main__":
    main()
