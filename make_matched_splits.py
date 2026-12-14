"""Matched-size control for the shortcut-removal experiment.

For every grouped-CV fold, builds a training set and a validation set with exactly the same number of
images per grade as the _1-only split (splits/gcv_g1only), but drawing severe images (grades 3-4) at random
from ALL groups. Grades 0-2 exist only in _1, so they are identical to the _1-only split. Training size and
the number of severe images are therefore matched; the only difference is that here most severe training
images come from _2/_3, so filename group still predicts the severe label.

    python make_matched_splits.py    -> splits/gcv_matched/r{0,1,2}_fold{0..4}.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

src, g1, out = Path("splits/gcv"), Path("splits/gcv_g1only"), Path("splits/gcv_matched")
out.mkdir(parents=True, exist_ok=True)
for r in range(3):
    for k in range(5):
        full = pd.read_csv(src / f"r{r}_fold{k}.csv", dtype={"id": str})
        ref = pd.read_csv(g1 / f"r{r}_fold{k}.csv", dtype={"id": str})
        rng = np.random.default_rng(1000 * r + k)
        keep = [full[full.split == "test"]]
        for sp in ("train", "val"):
            pool, target = full[full.split == sp], ref[ref.split == sp]
            for g, n in target.grade.value_counts().items():
                cand = pool[pool.grade == g]
                if g <= 2:
                    keep.append(cand)                      # only _1 has grades 0-2: same images as _1-only
                else:
                    keep.append(cand.iloc[rng.choice(len(cand), size=n, replace=False)])
        d = pd.concat(keep)
        d.to_csv(out / f"r{r}_fold{k}.csv", index=False)
        t = d[d.split == "train"]; sev = t[t.grade >= 3]
        print(f"repeat {r} fold {k}: train {len(t)} (severe {len(sev)}, of which _1: {int(sev.id.str.endswith('_1').sum())}), "
              f"val {int((d.split == 'val').sum())}, test {int((d.split == 'test').sum())}")
print("written to splits/gcv_matched")
