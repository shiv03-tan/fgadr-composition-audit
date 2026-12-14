"""Clinical endpoints on the fixed FGADR test split (journal, reviewer 3 point 4).

For every severe test image (grade 3-4), counts how often the predicted grade is
  3-4 (severe recognised), 2 (undergraded but still referred), 0-1 (referral missed),
per filename group (_1 vs _2/_3), summed over seeds, for every variant.
    python undergrade.py            -> outputs/tables/undergrading.csv
"""
import re
from pathlib import Path

import pandas as pd


def main():
    rows = []
    for d in sorted(Path("outputs").glob("*_s*")):
        m = re.fullmatch(r"([A-F])_s(\d+)(_[A-Za-z0-9]+)?", d.name)
        f = d / "predictions_test.csv"
        if not m or not f.exists() or re.search(r"cv\d+$", m[3] or ""):
            continue
        p = pd.read_csv(f, dtype={"id": str})
        g1 = p["id"].str.endswith("_1")
        for grp, mask in (("_1", g1), ("_2/_3", ~g1)):
            sev = p[mask & (p["y"] >= 3)]
            ref = p[mask & (p["y"] >= 2)]
            rows.append({"variant": m[1] + (m[3] or ""), "seed": int(m[2]), "group": grp, "severe_n": len(sev),
                         "pred_3_4": int((sev["pred"] >= 3).sum()), "pred_2": int((sev["pred"] == 2).sum()),
                         "pred_0_1": int((sev["pred"] <= 1).sum()),
                         "referable_n": len(ref), "referable_missed": int((ref["pred"] <= 1).sum())})
    if not rows:
        raise SystemExit("no predictions_test.csv found under outputs/")
    df = pd.DataFrame(rows)
    agg = df.groupby(["variant", "group"])[["severe_n", "pred_3_4", "pred_2", "pred_0_1",
                                            "referable_n", "referable_missed"]].sum().reset_index()
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)
    agg.to_csv("outputs/tables/undergrading.csv", index=False)
    print("Severe test images by predicted grade, summed over seeds "
          "(3-4 recognised | 2 undergraded but referred | 0-1 referral missed):")
    print(agg.to_string(index=False))
    print("\nwrote outputs/tables/undergrading.csv")


if __name__ == "__main__":
    main()
