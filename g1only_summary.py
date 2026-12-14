"""Compare CLOEN trained on _1 images only (shortcut removed) with CLOEN trained on all images,
on the same grouped-CV test folds.

    python g1only_summary.py   -> outputs/tables/g1only.csv  (and the log printed by run_g1only.bat)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

SEEDS = {0: 42, 1: 7, 2: 2026}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def load(tag, r):
    fs = [Path(f"outputs/C_s{SEEDS[r]}_{tag}{r}{k}/predictions_test.csv") for k in range(5)]
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id").set_index("id")
    p = d[["p0", "p1", "p2", "p3", "p4"]].values
    d["sev_call"] = p[:, 3:].sum(1) > 0.5
    # CORN rule = number of cumulative probabilities above 0.5
    d["pred"] = (np.cumsum(p[:, ::-1], 1)[:, ::-1][:, 1:] > 0.5).sum(1)
    d["g1"] = d.index.str.endswith("_1"); d["sev"] = d["y"] >= 3
    return d


rows = []
for r in SEEDS:
    a, b, c = load("gcv", r), load("g1only", r), load("matched", r)
    if a is None or b is None:
        print(f"repeat {r}: not finished, skipped"); continue
    b = b.loc[a.index]
    runs = [("C, all images", a), ("C, _1 only", b)]
    if c is not None:
        runs.append(("C, matched size", c.loc[a.index]))
    for name, d in runs:
        s1 = d[d.g1 & d.sev]; s23 = d[~d.g1 & d.sev]; ns1 = d[d.g1 & ~d.sev]
        k1, n1 = int(s1.sev_call.sum()), len(s1); k2, n2 = int(s23.sev_call.sum()), len(s23)
        gap, lo, hi = newcombe(k2, n2, k1, n1)
        q1 = cohen_kappa_score(d[d.g1].y, d[d.g1].pred, weights="quadratic")
        row = dict(repeat=r, training=name, sev1=k1, n_sev1=n1, sev23=k2, n_sev23=n2,
                   nonsev1_called_severe=int(ns1.sev_call.sum()), n_nonsev1=len(ns1),
                   gap=gap, gap_lo=lo, gap_hi=hi, qwk_within_1=q1)
        rows.append(row)
        print(f"repeat {r} | {name:15s} | severe _1 {k1}/{n1} ({k1/n1:.0%}) | severe _2/_3 {k2}/{n2} ({k2/n2:.0%}) | "
              f"non-severe _1 called severe {row['nonsev1_called_severe']}/{len(ns1)} | "
              f"gap {gap*100:.0f} pts (CI {lo*100:.0f}-{hi*100:.0f}) | QWK within _1 {q1:.3f}")
    m = a.g1 & a.sev
    x, y = a.sev_call[m].values, b.sev_call[m].values
    b10, b01 = int((x & ~y).sum()), int((~x & y).sum())
    p = binomtest(b01, b10 + b01).pvalue if b10 + b01 else 1.0
    print(f"repeat {r} | severe _1 recognised only by _1-only model {b01}, only by full model {b10}, exact McNemar p={p:.3g}")
    if c is not None:
        z = c.loc[a.index].sev_call[m].values
        c10, c01 = int((z & ~y).sum()), int((~z & y).sum())
        pc = binomtest(c01, c10 + c01).pvalue if c10 + c01 else 1.0
        print(f"repeat {r} | PRIMARY CONTROL: severe _1 recognised only by _1-only model {c01}, only by matched-size model {c10}, exact McNemar p={pc:.3g}")
    print()
if rows:
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv("outputs/tables/g1only.csv", index=False)
    print("wrote outputs/tables/g1only.csv")
