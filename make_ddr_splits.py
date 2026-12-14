"""Cross-validation and training-composition splits for the DDR planted-cue experiment.

    python make_ddr_splits.py     -> splits/dsim/fold{k}.csv, splits/dsim_s{0,50,100}/fold{k}.csv

Same design as FGADR: 5 folds stratified by grade x group, 12.5% of each training fold for validation.
Composition splits keep each fold's test set and copy the per-grade counts of a group-A-only training
set; grades 0-2 are unchanged, and for grades 3-4 a share s is drawn from group A, the rest from group B.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

SHARES = (0, 50, 100)


def main():
    d = pd.read_csv("ddr_sim/ids.csv", dtype={"id": str})
    d["strat"] = d.grade.astype(str) + d.group
    out = Path("splits/dsim"); out.mkdir(parents=True, exist_ok=True)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(skf.split(d, d.strat)):
        trn, val = train_test_split(d.iloc[tr], test_size=0.125, stratify=d.iloc[tr].strat, random_state=42 + k)
        s = pd.Series("test", index=d.index); s[trn.index] = "train"; s[val.index] = "val"
        f = d.assign(split=s)[["id", "grade", "group", "split"]]
        f.to_csv(out / f"fold{k}.csv", index=False)
        for share in SHARES:
            rng = np.random.default_rng(10000 * share + k)
            keep = [f[f.split == "test"]]
            for part in ("train", "val"):
                p = f[f.split == part]
                A, B = p[p.group == "A"], p[p.group == "B"]
                keep.append(A[A.grade < 3])
                for g in (3, 4):
                    n = int((A.grade == g).sum()); na = round(n * share / 100)
                    a, b = A[A.grade == g], B[B.grade == g]
                    keep.append(a.iloc[rng.permutation(len(a))[:na]])
                    keep.append(b.iloc[rng.permutation(len(b))[:n - na]])
            o = Path(f"splits/dsim_s{share}"); o.mkdir(parents=True, exist_ok=True)
            g = pd.concat(keep); g.to_csv(o / f"fold{k}.csv", index=False)
            t = g[g.split == "train"]
            print(f"share {share:3d}% fold {k}: train {len(t)} (severe {int((t.grade >= 3).sum())}, of which group A: "
                  f"{int(((t.grade >= 3) & (t.group == 'A')).sum())}), val {int((g.split == 'val').sum())}, test {int((g.split == 'test').sum())}")
        print(f"fold {k}: full train {len(trn)}, val {len(val)}, test {len(te)}")


if __name__ == "__main__":
    main()
