"""Source probe: is the FGADR source gap explained by image style or by the lesions?

    python source_probe.py --runs outputs/C_s42 outputs/C_s7 outputs/C_s2026

Uses only severe images (true grade 3-4), where all three sources occur, and asks:
  1. How well can the source (_1 vs _2/_3) be predicted from
       a) simple colour statistics of the image            -> style information in the pixels
       b) the model's global image feature                  -> style information the grader can use
       c) the model's lesion evidence vector                -> what the lesion branch sees
       d) ground-truth lesion areas from the FGADR masks    -> do severe _1 images really have less disease?
     (5-fold cross-validated AUC, all 934 severe images)
  2. On held-out images (val + test), does the model call severe _1 images severe less often
     than _2/_3 images with the SAME ground-truth lesion areas?  Logistic regression
        predicted_severe ~ log ground-truth lesion areas + is_source_1
     with a likelihood-ratio test for the source term. A significant negative source effect
     means the grader uses the source beyond the annotated lesions.
Writes outputs/tables/source_probe.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import chi2, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from data import LESIONS, FundusDataset, build_fgadr_records, split_records
from model import CLOEN, VARIANTS, grade_probs

SEVERE = 3


def colour_stats(img):
    inside = img.max(axis=2) > 10
    px = img[inside].astype(np.float32)
    hsv_v = px.max(axis=1)
    return np.r_[px.mean(0), px.std(0), hsv_v.mean(), np.percentile(hsv_v, [10, 90])]


def cv_auc(X, y, seed=0):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    s = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
        clf.fit(X[tr], y[tr])
        s[te] = clf.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s)


def heldout_auc(X, y, split, fit_on=("train",), test_on=("test",)):
    """Probe fitted on training images only and scored on images the grader never saw."""
    tr, te = np.isin(split, fit_on), np.isin(split, test_on)
    if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
        return np.nan
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    clf.fit(X[tr], y[tr])
    return roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1])


def loglik(X, y):
    if X.shape[1] == 0:
        p = np.full(len(y), y.mean())
    else:
        m = LogisticRegression(penalty=None, max_iter=10000).fit(X, y)
        p = m.predict_proba(X)[:, 1]
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


@torch.no_grad()
def extract(run, device):
    cfg = yaml.safe_load(open(run / "config.yaml"))
    variant = cfg["run"]["variant"]
    model = CLOEN(cfg, variant).to(device).eval()
    model.load_state_dict(torch.load(run / "best.pth", map_location=device, weights_only=False)["model"])
    recs = build_fgadr_records(cfg)
    split = split_records(recs, cfg["paths"]["split_csv"])
    where = {r["id"]: k for k, rs in split.items() for r in rs}
    sev = [r for r in recs if r["grade"] >= SEVERE and r["id"] in where]
    ds = FundusDataset(sev, cfg["data"]["img_size"], train=False, cache_dir=cfg["paths"]["cache_dir"],
                       color_norm=cfg["data"].get("color_norm", "none"))
    dl = DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=False, num_workers=cfg["data"]["num_workers"])
    G, E, P, ids = [], [], [], []
    ordinal = VARIANTS[variant]["ordinal"]
    for b in dl:
        out = model(b["image"].to(device))
        G.append(out["global"].float().cpu())
        if "evidence" in out:
            E.append(out["evidence"].float().cpu())
        cls, _ = grade_probs(out["grade_logits"].float(), ordinal, 1.0)
        P.append(cls[:, SEVERE:].sum(1).cpu())
        ids += list(b["id"])
    rows = []
    for i, r in enumerate(sev):
        img, mask = ds._load(r)                         # cached, cropped (and colour-normalised) image + masks
        area = mask.reshape(-1, mask.shape[2]).mean(0)  # ground-truth lesion area fraction per lesion
        rows.append({"id": r["id"], "grade": r["grade"], "split": where[r["id"]],
                     "src1": int(r["id"].rsplit("_", 1)[-1] == "1"),
                     **{f"gt_{l}": a for l, a in zip(LESIONS, area)},
                     **{f"col{j}": v for j, v in enumerate(colour_stats(img))}})
    df = pd.DataFrame(rows)
    assert list(df["id"]) == ids
    df["p_severe"] = torch.cat(P).numpy()
    G = torch.cat(G).numpy()
    E = torch.cat(E).numpy() if E else None
    return cfg, df, G, E


def probe(run, device):
    cfg, df, G, E = extract(run, device)
    y = df["src1"].values
    if y.min() == y.max() or min(y.sum(), len(y) - y.sum()) < 5:
        raise SystemExit("need severe images from both _1 and _2/_3 (at least 5 each) - is this FGADR?")
    gt = np.log(df[[f"gt_{l}" for l in LESIONS]].values + 1e-5)
    col = df[[c for c in df if c.startswith("col")]].values
    r = {"run": run.name, "n_severe": len(df), "n_severe_src1": int(y.sum()),
         "color_norm": cfg["data"].get("color_norm", "none"),
         "auc_source_from_colour": cv_auc(col, y),
         "auc_source_from_global_feature": cv_auc(G, y),
         "auc_source_from_gt_lesion_areas": cv_auc(gt, y)}
    if E is not None:
        r["auc_source_from_lesion_evidence"] = cv_auc(E, y)
    # journal: same probes, fitted on training images and scored on unseen val+test images
    sp = df["split"].values
    feats = {"colour": col, "global_feature": G, "gt_lesion_areas": gt}
    if E is not None:
        feats["lesion_evidence"] = E
    for k, X in feats.items():
        r[f"heldout_auc_source_from_{k}"] = heldout_auc(X, y, sp, ("train",), ("val", "test"))
    r["heldout_probe_n_test"] = int(np.isin(sp, ["val", "test"]).sum())
    r["heldout_probe_n_test_src1"] = int(y[np.isin(sp, ["val", "test"])].sum())
    # do severe _1 images carry less annotated disease? (per grade, ground truth)
    for g in (3, 4):
        m = df["grade"].values == g
        tot = df.loc[m, [f"gt_{l}" for l in LESIONS]].sum(axis=1)
        a, b = tot[df.loc[m, "src1"] == 1], tot[df.loc[m, "src1"] == 0]
        r[f"grade{g}_gt_area_median_src1"] = float(np.median(a)) if len(a) else np.nan
        r[f"grade{g}_gt_area_median_src23"] = float(np.median(b)) if len(b) else np.nan
        r[f"grade{g}_gt_area_mannwhitney_p"] = float(mannwhitneyu(a, b).pvalue) if len(a) and len(b) else np.nan
    # held-out images: source effect on the model's severe call, controlling for annotated lesions
    h = df["split"].isin(["val", "test"]).values
    yh = (df.loc[h, "p_severe"].values > 0.5).astype(int)
    Xl, s1 = gt[h], y[h][:, None]
    r["heldout_n"], r["heldout_n_src1"] = int(h.sum()), int(y[h].sum())
    mean = lambda a: float(a.mean()) if len(a) else np.nan
    r["heldout_severe_called_src1"] = mean(yh[y[h] == 1])
    r["heldout_severe_called_src23"] = mean(yh[y[h] == 0])
    t = df["split"].values[h] == "test"                  # test images only (validation was used for model selection)
    r["test_severe_called_src1"] = mean(yh[t & (y[h] == 1)])
    r["test_severe_called_src23"] = mean(yh[t & (y[h] == 0)])
    if 0 < yh.sum() < len(yh) and 0 < s1.sum() < len(s1):
        lr_stat = 2 * (loglik(np.hstack([Xl, s1]), yh) - loglik(Xl, yh))
        coef = LogisticRegression(penalty=None, max_iter=10000).fit(np.hstack([Xl, s1]), yh).coef_[0][-1]
        r["source_coef_given_lesions"] = float(coef)
        r["source_lrt_p"] = float(chi2.sf(max(lr_stat, 0), 1))
    return r


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", module="sklearn")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/tables/source_probe.csv")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for rp in args.runs:
        run = Path(rp)
        print(f"== {run.name}")
        r = probe(run, device)
        rows.append(r)
        print(f"   source AUC from colour {r['auc_source_from_colour']:.3f} | global feature "
              f"{r['auc_source_from_global_feature']:.3f} | GT lesion areas {r['auc_source_from_gt_lesion_areas']:.3f}"
              + (f" | lesion evidence {r['auc_source_from_lesion_evidence']:.3f}" if "auc_source_from_lesion_evidence" in r else ""))
        print("   probe fitted on train, scored on unseen val+test (n=%d, _1=%d): " % (
              r["heldout_probe_n_test"], r["heldout_probe_n_test_src1"])
              + " | ".join(f"{k.replace('heldout_auc_source_from_', '')} {x:.3f}" for k, x in r.items()
                           if k.startswith("heldout_auc_source_from_")))
        print(f"   held-out severe called severe: _1 {r['heldout_severe_called_src1']:.2f} vs _2/_3 "
              f"{r['heldout_severe_called_src23']:.2f}; source effect given lesions: coef "
              f"{r.get('source_coef_given_lesions', float('nan')):.2f}, p = {r.get('source_lrt_p', float('nan')):.3g}")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
