"""Shortcut-removal experiment: the grouped-CV folds with every _2/_3 image removed from TRAINING and VALIDATION.

Filename group then no longer predicts the severe label during training. Test folds are unchanged
(all 1,842 images, each tested once), so results pair image by image with the existing C runs.

    python make_g1only_splits.py     -> splits/gcv_g1only/r{0,1,2}_fold{0..4}.csv
"""
from pathlib import Path

import pandas as pd

src, out = Path("splits/gcv"), Path("splits/gcv_g1only")
out.mkdir(parents=True, exist_ok=True)
for r in range(3):
    for k in range(5):
        d = pd.read_csv(src / f"r{r}_fold{k}.csv", dtype={"id": str})
        keep = (d["split"] == "test") | d["id"].str.endswith("_1")
        d[keep].to_csv(out / f"r{r}_fold{k}.csv", index=False)
        t = d[keep & (d.split == "train")]
        print(f"repeat {r} fold {k}: train {len(t)} (severe {int((t.grade >= 3).sum())}), "
              f"val {int((keep & (d.split == 'val')).sum())}, test {int((d.split == 'test').sum())}")
print("written to splits/gcv_g1only")
