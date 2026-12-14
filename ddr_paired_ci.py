"""Paired bootstrap for the DDR planted-cue experiment: change in the severe-DR gap (cue minus no cue).

    python ddr_paired_ci.py        # CPU, seconds; uses every seed whose no-cue and cue runs are both finished

Severe images are resampled within each group (A: 92, B: 842); each image keeps its no-cue and cue predictions
together, so the interval reflects test-image uncertainty for the trained models of that seed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

B, SEEDS = 10000, (42, 7, 2026)


def calls(seed, tag):
    fs = [Path(f"outputs/A_s{seed}{tag}{k}/predictions_test.csv") for k in range(5)]
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id").set_index("id")
    d = d[d.y >= 3]
    return (d[["p3", "p4"]].sum(1) > 0.5).astype(float)


rng = np.random.default_rng(0)
for seed in SEEDS:
    n, c = calls(seed, "_dsimN"), calls(seed, "_dsimC")
    if n is None or c is None:
        continue
    ids = n.index.intersection(c.index)
    A = ids[ids.str.endswith("_1")]; Bi = ids[~ids.str.endswith("_1")]
    an, ac, bn, bc = n[A].values, c[A].values, n[Bi].values, c[Bi].values
    gap = lambda a, b: 100 * (b.mean() - a.mean())
    obs = gap(ac, bc) - gap(an, bn)
    ia = rng.integers(0, len(A), (B, len(A))); ib = rng.integers(0, len(Bi), (B, len(Bi)))
    boot = (100 * (bc[ib].mean(1) - ac[ia].mean(1))) - (100 * (bn[ib].mean(1) - an[ia].mean(1)))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"seed {seed}: gap no cue {gap(an, bn):.1f}, cue {gap(ac, bc):.1f} points | change {obs:.1f} points, "
          f"95% paired bootstrap interval {lo:.1f} to {hi:.1f} (n_A={len(A)}, n_B={len(Bi)}, {B} resamples)")
