"""Collect results.json from all runs into paper tables (mean ± SD across seeds).

    python summarize.py --out_dir outputs
Writes tables/ablation.csv, tables/segmentation.csv, tables/deferral.csv, tables/external.csv
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    return f"{np.mean(vals):.3f}" if len(vals) == 1 else f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()
    by_var = {}
    for d in sorted(Path(args.out_dir).glob("*_s*")):
        m = re.fullmatch(r"([A-D])_s(\d+)(_[A-Za-z0-9]+)?", d.name)   # only proper run folders (no copies)
        if not m or not (d / "results.json").exists():
            continue
        r = json.load(open(d / "results.json"))
        if (d / "results_external.json").exists():                      # IDRiD results from --external_only
            ext = json.load(open(d / "results_external.json"))
            r.update({k: v for k, v in ext.items() if k.startswith("idrid")})
        by_var.setdefault(m[1] + (m[3] or ""), []).append(r)
    if not by_var:
        raise SystemExit("no results.json found")
    tab = Path(args.out_dir) / "tables"
    tab.mkdir(exist_ok=True)

    metrics = ["acc", "macro_f1", "qwk", "ref_auc", "ref_sens@spec90", "ece", "brier"]
    for split, fname in (("test", "ablation.csv"), ("idrid_grade", "external.csv")):
        rows = []
        for var, rs in sorted(by_var.items()):
            rs = [r for r in rs if split in r and "grading" in r[split]]
            if rs:
                rows.append({"variant": var, "n_seeds": len(rs),
                             **{m: fmt([r[split]["grading"].get(m, {}).get("value") for r in rs]) for m in metrics}})
        if rows:
            pd.DataFrame(rows).to_csv(tab / fname, index=False)
            print(f"\n{split}\n", pd.DataFrame(rows).to_string(index=False))

    for split in ("test", "idrid_seg"):
        rows = []
        for var, rs in sorted(by_var.items()):
            rs = [r for r in rs if split in r and "segmentation" in r[split]]
            if rs:
                les = rs[0][split]["segmentation"].keys()
                rows.append({"variant": var, **{l: fmt([r[split]["segmentation"][l]["dice"] for r in rs]) for l in les}})
        if rows:
            pd.DataFrame(rows).to_csv(tab / f"segmentation_{split}.csv", index=False)
            print(f"\nDice {split}\n", pd.DataFrame(rows).to_string(index=False))

    rows = []
    for var, rs in sorted(by_var.items()):
        for split in ("test", "idrid_grade"):
            rs2 = [r for r in rs if split in r and "selective" in r[split]]
            if rs2:
                scores = sorted({s for r in rs2 for s in r[split]["selective"]})   # older runs lack some scores
                for s in scores:
                    have = [r[split]["selective"][s] for r in rs2 if s in r[split]["selective"]]
                    rows.append({"variant": var, "split": split, "score": s, "n_seeds": len(have),
                                 "AURC": fmt([h["aurc_referral"] for h in have]),
                                 "risk@80%": fmt([h["risk@cov0.8"] for h in have])})
    if rows:
        pd.DataFrame(rows).to_csv(tab / "deferral.csv", index=False)
        print("\nDeferral\n", pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
