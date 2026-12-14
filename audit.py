"""FGADR data audit: grade distribution, lesion prevalence by grade, lesion area statistics.

The prevalence table is a paper table (it justifies the lesion-grade consistency rules) and
it shows how often each grade lacks the lesion that the rules expect.
    python audit.py --config config.yaml
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from data import LESIONS, FundusDataset, build_fgadr_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    recs = build_fgadr_records(cfg)
    ds = FundusDataset(recs, cfg["data"]["img_size"], train=False, cache_dir=cfg["paths"]["cache_dir"])

    rows = []
    for i in tqdm(range(len(ds)), desc="audit (also builds the cache)"):
        img, mask = ds._load(recs[i])
        area = mask.reshape(-1, mask.shape[2]).mean(0)
        rows.append({"id": recs[i]["id"], "grade": recs[i]["grade"],
                     **{f"{l}_area": a for l, a in zip(LESIONS, area)},
                     **{f"{l}_present": int(a > 0) for l, a in zip(LESIONS, area)},
                     **{f"{l}_maskfile": int(recs[i]["masks"][l] is not None) for l in LESIONS}})
    df = pd.DataFrame(rows)
    out = Path(cfg["paths"]["out_dir"]) / "audit"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)

    print("\nGrade distribution:\n", df["grade"].value_counts().sort_index())
    prev = df.groupby("grade")[[f"{l}_present" for l in LESIONS]].mean().round(3)
    prev.columns = LESIONS
    print("\nLesion prevalence by grade (fraction of images):\n", prev)
    prev.to_csv(out / "lesion_prevalence_by_grade.csv")

    he = df[df["HE_present"] == 1].groupby("grade")["HE_area"].median()
    print("\nMedian HE area fraction by grade (use to set loss.he_area_tau):\n", he)
    print("\nMissing mask files per lesion:\n", (1 - df[[f"{l}_maskfile" for l in LESIONS]].mean()).round(3))

    # cases that contradict the consistency rules (report these in the paper)
    checks = {
        "grade>=1 with no lesion": ((df.grade >= 1) & (df[[f"{l}_present" for l in LESIONS]].sum(axis=1) == 0)).sum(),
        "grade 4 without NV mask": ((df.grade == 4) & (df.NV_present == 0)).sum(),
        "grade 0 with any lesion": ((df.grade == 0) & (df[[f"{l}_present" for l in LESIONS]].sum(axis=1) > 0)).sum(),
    }
    print("\nRule conflicts:", checks)
    nonma = df[[f"{l}_present" for l in LESIONS if l != "MA"]].sum(axis=1) > 0
    tau = cfg["loss"]["he_area_tau"]
    severe_ev = (df.IRMA_present == 1) | (df.NV_present == 1) | (df.HE_area > tau)
    agree = pd.DataFrame([
        ("grade>=1 needs any lesion", (df.grade >= 1).sum(), ((df.grade >= 1) & (df[[f"{l}_present" for l in LESIONS]].sum(axis=1) > 0)).sum()),
        ("grade>=2 needs non-MA lesion", (df.grade >= 2).sum(), ((df.grade >= 2) & nonma).sum()),
        ("grade>=3 needs IRMA/NV/extensive HE", (df.grade >= 3).sum(), ((df.grade >= 3) & severe_ev).sum()),
        ("grade 4 needs NV", (df.grade == 4).sum(), ((df.grade == 4) & (df.NV_present == 1)).sum()),
    ], columns=["rule", "n_images", "n_satisfied"])
    agree["agreement"] = (agree.n_satisfied / agree.n_images).round(3)
    print("\nICDR rule agreement with FGADR annotations (Table 1):\n", agree.to_string(index=False))
    agree.to_csv(out / "rule_agreement.csv", index=False)
    pd.Series(checks).to_csv(out / "rule_conflicts.csv")


if __name__ == "__main__":
    main()
