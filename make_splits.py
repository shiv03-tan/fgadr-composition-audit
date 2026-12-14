"""Create a fixed, grade-stratified train/val/test split for FGADR and save the manifest.

Run once. Never change the split after the first experiment.
    python make_splits.py --config config.yaml
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from data import build_fgadr_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg["paths"]["split_csv"])
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists. Use --force only if no experiment has used it.")

    recs = build_fgadr_records(cfg)
    df = pd.DataFrame({"id": [r["id"] for r in recs], "grade": [r["grade"] for r in recs]})
    sc = cfg["split"]
    trval, test = train_test_split(df, test_size=sc["test_frac"], stratify=df["grade"], random_state=sc["seed"])
    val_rel = sc["val_frac"] / (1 - sc["test_frac"])
    train, val = train_test_split(trval, test_size=val_rel, stratify=trval["grade"], random_state=sc["seed"])
    df["split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["split", "grade"]).size().unstack(fill_value=0))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
