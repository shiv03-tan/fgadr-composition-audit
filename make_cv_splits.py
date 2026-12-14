"""5-fold cross-validation over the whole FGADR Seg-set (journal).

Every image is in the test fold exactly once, so all 92 severe _1 images get one held-out prediction.
Folds are stratified by grade x filename group. Inside each fold, a validation set (same share as the
main split) is held out from the training images for model selection; the test fold is never used.
    python make_cv_splits.py            -> splits/cv/fold0.csv ... fold4.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split

from data import build_fgadr_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    recs = build_fgadr_records(cfg)
    df = pd.DataFrame({"id": [r["id"] for r in recs], "grade": [r["grade"] for r in recs]})
    df["grp"] = df["id"].str.endswith("_1").map({True: "1", False: "23"})
    strat = df["grade"].astype(str) + "_" + df["grp"]
    out = Path("splits/cv"); out.mkdir(parents=True, exist_ok=True)
    skf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=args.seed)
    for k, (tr_idx, te_idx) in enumerate(skf.split(df, strat)):
        rest = df.iloc[tr_idx]
        try:
            tr, va = train_test_split(rest, test_size=0.125, stratify=strat.iloc[tr_idx], random_state=args.seed)
        except ValueError:      # tiny data only: fall back to grade stratification, then none
            try:
                tr, va = train_test_split(rest, test_size=0.125, stratify=rest["grade"], random_state=args.seed)
            except ValueError:
                tr, va = train_test_split(rest, test_size=0.125, random_state=args.seed)
        d = df[["id", "grade"]].copy()
        d["split"] = "train"
        d.loc[va.index, "split"] = "val"
        d.loc[df.index[te_idx], "split"] = "test"
        d.to_csv(out / f"fold{k}.csv", index=False)
        sev1 = ((df.loc[df.index[te_idx], "grade"] >= 3) & (df.loc[df.index[te_idx], "grp"] == "1")).sum()
        print(f"fold{k}: train {len(tr)}, val {len(va)}, test {len(te_idx)} (severe _1 in test: {sev1})")


if __name__ == "__main__":
    main()
