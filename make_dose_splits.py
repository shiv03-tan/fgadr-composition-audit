"""Dose-response for training composition.

For every grouped-CV fold, builds training and validation sets with exactly the same number of images per grade
as the _1-only split (splits/gcv_g1only), but with a fixed SHARE of the severe images (grades 3 and 4, per grade)
taken from _1 and the rest from _2/_3. Grades 0-2 exist only in _1 and are identical in every condition.
Share 100% is the _1-only split itself (already trained); this script writes 0, 25 and 50%.

    python make_dose_splits.py [shares...]   (default 0 25 50)  -> splits/gcv_dose{share}/r{0,1,2}_fold{0..4}.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import sys
SHARES = tuple(int(x) for x in sys.argv[1:]) or (0, 25, 50)
src, g1 = Path("splits/gcv"), Path("splits/gcv_g1only")
for share in SHARES:
    out = Path(f"splits/gcv_dose{share}"); out.mkdir(parents=True, exist_ok=True)
    for r in range(3):
        for k in range(5):
            full = pd.read_csv(src / f"r{r}_fold{k}.csv", dtype={"id": str})
            ref = pd.read_csv(g1 / f"r{r}_fold{k}.csv", dtype={"id": str})
            rng = np.random.default_rng(10000 * share + 100 * r + k)
            keep = [full[full.split == "test"]]
            n1_tr = 0
            for sp in ("train", "val"):
                pool, target = full[full.split == sp], ref[ref.split == sp]
                is1 = pool["id"].str.endswith("_1")
                for g, n in target.grade.value_counts().items():
                    if g <= 2:
                        keep.append(pool[pool.grade == g]); continue
                    n1 = int(round(n * share / 100))
                    c1, c23 = pool[(pool.grade == g) & is1], pool[(pool.grade == g) & ~is1]
                    n1 = min(n1, len(c1))
                    keep.append(c1.iloc[rng.choice(len(c1), n1, replace=False)])
                    keep.append(c23.iloc[rng.choice(len(c23), n - n1, replace=False)])
                    if sp == "train": n1_tr += n1
            d = pd.concat(keep); d.to_csv(out / f"r{r}_fold{k}.csv", index=False)
            t = d[d.split == "train"]
            print(f"share {share:3d}% | repeat {r} fold {k}: train {len(t)} (severe {int((t.grade >= 3).sum())}, of which _1: {n1_tr}), "
                  f"val {int((d.split == 'val').sum())}, test {int((d.split == 'test').sum())}")
print("written")
