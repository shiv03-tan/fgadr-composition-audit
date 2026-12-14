"""Fixed-count control for the training-composition experiment.

Starts from the 50% splits (splits/gcv_dose50: about 32 severe _1 + 32 severe _2/_3 training images per fold) and keeps
the severe _1 training images, all grade 0-2 images, the validation set and the test fold exactly as they are.
Only the number of severe _2/_3 TRAINING images changes:
    m = 0  -> none                     (splits/gcv_fix0)
    m = 1  -> as in the 50% split      (existing runs, tag _dose50)
    m = 3  -> three times as many      (splits/gcv_fix3; extra images drawn from the fold's full training pool)
Per grade, the count of severe _2/_3 training images is m x the count in the 50% split.

    python make_fixed_splits.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

for m in (0, 3):
    out = Path(f"splits/gcv_fix{m}"); out.mkdir(parents=True, exist_ok=True)
    for r in range(3):
        for k in range(5):
            half = pd.read_csv(f"splits/gcv_dose50/r{r}_fold{k}.csv", dtype={"id": str})
            full = pd.read_csv(f"splits/gcv/r{r}_fold{k}.csv", dtype={"id": str})
            is23 = ~half["id"].str.endswith("_1")
            sev23_tr = half[(half.split == "train") & (half.grade >= 3) & is23]
            keep = half.drop(sev23_tr.index)
            parts = [keep]
            if m > 0:
                rng = np.random.default_rng(1000 * m + 100 * r + k)
                pool = full[(full.split == "train") & (full.grade >= 3) & ~full["id"].str.endswith("_1")]
                for g in (3, 4):
                    cur = sev23_tr[sev23_tr.grade == g]
                    extra = pool[(pool.grade == g) & ~pool.id.isin(cur.id)]
                    n_extra = min(len(extra), (m - 1) * len(cur))
                    parts += [cur, extra.iloc[rng.permutation(len(extra))[:n_extra]]]
            d = pd.concat(parts)
            d.to_csv(out / f"r{r}_fold{k}.csv", index=False)
            t = d[d.split == "train"]; s = t.grade >= 3; one = t["id"].str.endswith("_1")
            print(f"m={m} repeat {r} fold {k}: train {len(t)} (severe _1 {int((s & one).sum())}, severe _2/_3 {int((s & ~one).sum())}), "
                  f"val {int((d.split == 'val').sum())}, test {int((d.split == 'test').sum())}")
print("written")
