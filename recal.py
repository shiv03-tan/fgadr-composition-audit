"""Threshold recalibration on the repeated, duplicate-grouped CV (journal revision).

For every fold the threshold is chosen on that fold's VALIDATION images only and applied to its test images.
  pooled      : Youden index on all validation images (as in the paper)
  balanced    : Youden index with group-balanced weights (severe _1 and severe _2/_3 count equally;
                non-severe images all come from _1)
  group       : separate threshold for _1 images, Youden on validation _1 images only; _2/_3 keep 0.5
                (needs the filename group at test time, so it is an upper bound, not a deployable rule)
  fixed 0.5   : the paper's default
Also reports the sensitivity gap (_2/_3 minus _1) with a Newcombe 95% CI.

    python recal.py      -> outputs/tables/recal.csv
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEEDS = {0: 42, 1: 7, 2: 2026}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    """CI for p2 - p1 (hybrid score, Newcombe 1998, method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    d = p2 - p1
    return d, d - np.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), d + np.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)


def load(v, r, split):
    parts = []
    for k in range(5):
        f = Path(f"outputs/{v}_s{SEEDS[r]}_gcv{r}{k}/predictions_{split}.csv")
        if not f.exists():
            return None
        parts.append(pd.read_csv(f, dtype={"id": str}).assign(fold=k))
    d = pd.concat(parts, ignore_index=True)
    d["p_sev"] = d[["p3", "p4"]].sum(axis=1)
    d["g1"] = d["id"].str.endswith("_1")
    d["sev"] = d["y"] >= 3
    return d


def youden(score, y, w=None):
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    y = np.asarray(y, bool); score = np.asarray(score)
    best, bt = -1, 0.5
    for t in np.unique(score):
        tpr = w[y & (score >= t)].sum() / max(w[y].sum(), 1e-12)
        fpr = w[~y & (score >= t)].sum() / max(w[~y].sum(), 1e-12)
        if tpr - fpr > best:
            best, bt = tpr - fpr, t
    return bt


def main():
    rows = []
    for r in SEEDS:
        for v in ("C", "A"):
            te, va = load(v, r, "test"), load(v, r, "val")
            if te is None or va is None:
                print(f"[missing] {v} repeat {r}")
                continue
            calls = {m: np.zeros(len(te), bool) for m in ("fixed 0.5", "pooled", "balanced", "group")}
            for k in range(5):
                a, b = va[va["fold"] == k], te["fold"] == k
                calls["fixed 0.5"][b.values] = te.loc[b, "p_sev"].values > 0.5
                t = youden(a["p_sev"], a["sev"])
                calls["pooled"][b.values] = te.loc[b, "p_sev"].values >= t
                w = np.where(a["sev"] & a["g1"], 1 / max((a["sev"] & a["g1"]).sum(), 1),
                    np.where(a["sev"] & ~a["g1"], 1 / max((a["sev"] & ~a["g1"]).sum(), 1), 1.0))
                t = youden(a["p_sev"], a["sev"], w)
                calls["balanced"][b.values] = te.loc[b, "p_sev"].values >= t
                a1 = a[a["g1"]]
                t1 = youden(a1["p_sev"], a1["sev"]) if a1["sev"].any() else 0.5
                tb = te.loc[b]
                calls["group"][b.values] = np.where(tb["g1"], tb["p_sev"] >= t1, tb["p_sev"] > 0.5)
            s1 = (te["sev"] & te["g1"]).values; s23 = (te["sev"] & ~te["g1"]).values
            ns1 = (~te["sev"] & te["g1"]).values
            for m, c in calls.items():
                k1, n1 = int(c[s1].sum()), int(s1.sum())
                k23, n23 = int(c[s23].sum()), int(s23.sum())
                fp, nn = int(c[ns1].sum()), int(ns1.sum())
                d, lo, hi = newcombe(k1, n1, k23, n23)
                rows.append({"variant": v, "repeat": r, "rule": m, "sev1": f"{k1}/{n1}", "sens1": k1 / n1,
                             "sev23": f"{k23}/{n23}", "sens23": k23 / n23, "nonsev1_called_severe": f"{fp}/{nn}",
                             "spec1": 1 - fp / nn, "gap": d, "gap_lo": lo, "gap_hi": hi})
                print(f"{v} rep {r} {m:10s}: severe _1 {k1}/{n1} ({k1/n1:.0%}) | _2/_3 {k23}/{n23} | "
                      f"non-severe _1 called severe {fp}/{nn} | gap {d:.2f} [{lo:.2f}, {hi:.2f}]")
    df = pd.DataFrame(rows)
    df.to_csv("outputs/tables/recal.csv", index=False)
    print("\nMean over repeats:")
    print(df.groupby(["variant", "rule"])[["sens1", "sens23", "spec1", "gap"]].mean().round(3).to_string())
    print("\nwrote outputs/tables/recal.csv")


if __name__ == "__main__":
    main()
