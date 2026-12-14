"""Severe-DR recognition by share of severe training images from _1 (0, 25, 50, 100%), plus full training and the
earlier random matched control. Writes outputs/tables/dose.csv and prints a table.

    python dose_summary.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = {0: 42, 1: 7, 2: 2026}


def load(tag, r):
    fs = [Path(f"outputs/C_s{SEEDS[r]}_{tag}{r}{k}/predictions_test.csv") for k in range(5)]
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id")
    d["call"] = d[["p3", "p4"]].sum(axis=1) > 0.5
    d["g1"] = d["id"].str.endswith("_1"); d["sev"] = d["y"] >= 3
    return d


conds = [("full training", "gcv"), ("share 0%", "dose0"), ("share 25%", "dose25"), ("share 50%", "dose50"), ("share 75%", "dose75"),
         ("random matched (~11%)", "matched"), ("share 100% (_1 only)", "g1only")]
rows = []
for name, tag in conds:
    for r in SEEDS:
        d = load(tag, r)
        if d is None:
            continue
        s1, s23, ns1 = d[d.g1 & d.sev], d[~d.g1 & d.sev], d[d.g1 & ~d.sev]
        rows.append(dict(condition=name, repeat=r, sev1=int(s1.call.sum()), n_sev1=len(s1), sev23=int(s23.call.sum()),
                         n_sev23=len(s23), false_sev1=int(ns1.call.sum()), n_nonsev1=len(ns1)))
df = pd.DataFrame(rows)
Path("outputs/tables").mkdir(parents=True, exist_ok=True)
df.to_csv("outputs/tables/dose.csv", index=False)
for name, _ in conds:
    x = df[df.condition == name]
    if len(x) == 0:
        print(f"{name:24s} | not run yet"); continue
    print(f"{name:24s} | severe _1 {list(x.sev1)} of 92 | severe _2/_3 {list(x.sev23)} of 842 | "
          f"non-severe _1 called severe {list(x.false_sev1)} of 908")
print("wrote outputs/tables/dose.csv")
