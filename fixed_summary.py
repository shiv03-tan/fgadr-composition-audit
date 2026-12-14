"""Summary of the fixed-count control: severe _1 training images fixed (~32), severe _2/_3 training images 0, x1, x3."""
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

SEEDS = {0: 42, 1: 7, 2: 2026}
CONDS = [("severe _2/_3 x0", "_fix0"), ("severe _2/_3 x1 (= share 50%)", "_dose50"), ("severe _2/_3 x3", "_fix3")]


def load(tag, r):
    fs = [Path(f"outputs/C_s{SEEDS[r]}{tag}{r}{k}/predictions_test.csv") for k in range(5)]
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id").set_index("id")
    d["call"] = d[["p3", "p4"]].sum(axis=1) > 0.5
    return d


rows = []
for name, tag in CONDS:
    for r in SEEDS:
        d = load(tag, r)
        if d is None:
            print(f"{name:30s} repeat {r}: not finished"); continue
        one = d.index.str.endswith("_1"); sev = d.y >= 3
        row = dict(condition=name, repeat=r, sev1=int((d.call & one & sev).sum()), sev23=int((d.call & ~one & sev).sum()),
                   false1=int((d.call & one & ~sev).sum()))
        rows.append(row)
        print(f"{name:30s} repeat {r} | severe _1 {row['sev1']}/92 | severe _2/_3 {row['sev23']}/842 | "
              f"non-severe _1 called severe {row['false1']}/908")
for r in SEEDS:
    base = load("_dose50", r)
    for tag in ("_fix0", "_fix3"):
        d = load(tag, r)
        if base is None or d is None:
            continue
        m = d.index[d.index.str.endswith("_1") & (d.y >= 3)]
        a, b = base.loc[m, "call"], d.loc[m, "call"]
        only_b, only_a = int((b & ~a).sum()), int((a & ~b).sum())
        p = binomtest(only_b, only_b + only_a).pvalue if only_a + only_b else 1.0
        print(f"repeat {r}: severe _1 found only with {tag} {only_b}, only with x1 {only_a}, exact McNemar p={p:.3g}")
Path("outputs/tables").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv("outputs/tables/fixed.csv", index=False)
