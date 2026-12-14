"""Repeated, duplicate-grouped 5-fold cross-validation splits (journal revision).

Images that are pixel-identical or near-identical (pixel correlation >= 0.94 in
outputs/tables/duplicates_checked.csv) form one group, so both copies are always in the same
fold. Folds are stratified by grade x filename group. Within each fold, 12.5% of the training
images (also grouped and stratified by grade x group) are held out for model selection.

    python make_gcv_splits.py      -> splits/gcv/r{0,1,2}_fold{0..4}.csv, splits/gcv/groups.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from data import build_fgadr_records

REPEATS = 3


def groups_from_duplicates(ids):
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    f = Path("outputs/tables/duplicates_checked.csv")
    if f.exists():
        d = pd.read_csv(f, dtype={"a": str, "b": str})
        for _, r in d[d["pixel_corr"] >= 0.94].iterrows():
            if r["a"] in parent and r["b"] in parent:
                parent[find(r["a"])] = find(r["b"])
    else:
        print("[warn] duplicates_checked.csv not found: no grouping")
    return [find(i) for i in ids]


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    recs = build_fgadr_records(cfg)
    df = pd.DataFrame({"id": [r["id"] for r in recs], "grade": [r["grade"] for r in recs]})
    df["grp"] = np.where(df["id"].str.endswith("_1"), "1", "23")
    df["dup_group"] = groups_from_duplicates(df["id"].tolist())
    strat = (df["grade"].astype(str) + "_" + df["grp"]).values
    out = Path("splits/gcv"); out.mkdir(parents=True, exist_ok=True)
    df[["id", "grade", "dup_group"]].to_csv(out / "groups.csv", index=False)
    n_multi = int((df["dup_group"].value_counts() > 1).sum())
    print(f"{len(df)} images, {df['dup_group'].nunique()} groups, {n_multi} groups with more than one image")
    for r in range(REPEATS):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=100 + r)
        for k, (tr, te) in enumerate(outer.split(df, strat, df["dup_group"])):
            rest = df.iloc[tr]
            inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=200 + r)   # 1/8 = 12.5%
            _, va = next(inner.split(rest, strat[tr], rest["dup_group"]))
            d = df[["id", "grade"]].copy()
            d["split"] = "train"
            d.loc[rest.index[va], "split"] = "val"
            d.loc[df.index[te], "split"] = "test"
            d.to_csv(out / f"r{r}_fold{k}.csv", index=False)
            t = df.index[te]
            sev1 = int(((df.loc[t, "grade"] >= 3) & (df.loc[t, "grp"] == "1")).sum())
            print(f"repeat {r} fold {k}: test {len(te)}, val {len(va)}, severe _1 in test {sev1}")
        # every image tested exactly once, duplicate groups never split
        seen = pd.concat([pd.read_csv(out / f"r{r}_fold{k}.csv", dtype={"id": str}).query("split=='test'")
                          .assign(fold=k) for k in range(5)])
        assert seen["id"].is_unique and len(seen) == len(df)
        g = seen.merge(df[["id", "dup_group"]]).groupby("dup_group")["fold"].nunique()
        assert (g == 1).all(), "a duplicate group was split across folds"
    print("splits written to splits/gcv")


if __name__ == "__main__":
    main()
