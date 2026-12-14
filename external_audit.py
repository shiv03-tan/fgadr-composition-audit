"""Audit of the external evaluation (journal, reviewer 3 point 5).

1. For each run with external predictions: grade distribution, confusion matrix (rows = true grade,
   columns = predicted grade), QWK, and how many severe images are recognised / referred.
2. Colour statistics of the external images, compared with the FGADR filename groups, to see whether
   IDRiD or DDR images look like FGADR _1 or _2/_3 images.
    python external_audit.py --runs outputs\\C_s42 outputs\\A_s42
    -> outputs/tables/external_audit.txt, external_colour.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from audit_suffix import props
from data import build_ddr_grade_records, build_idrid_grade_records

COLOUR = ["mean_r", "mean_g", "mean_b", "rg_ratio"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n_colour", type=int, default=200, help="images per external set for colour statistics")
    args = ap.parse_args()
    out = []
    for run in map(Path, args.runs):
        files = sorted(run.glob("predictions_idrid*grade*.csv")) + sorted(run.glob("predictions_ddr*grade*.csv"))
        if not files:
            out.append(f"== {run}: no external grading predictions found")
        for f in files:
            p = pd.read_csv(f, dtype={"id": str})
            y, pr = p["y"].values, p["pred"].values
            cm = confusion_matrix(y, pr, labels=range(5))
            sev, refb = y >= 3, y >= 2
            out += [f"== {run.name} / {f.stem}  (n={len(p)})",
                    "true grade counts     : " + " ".join(str(int((y == k).sum())) for k in range(5)),
                    "predicted grade counts: " + " ".join(str(int((pr == k).sum())) for k in range(5)),
                    f"QWK {cohen_kappa_score(y, pr, weights='quadratic'):.3f} | exact {np.mean(y == pr):.3f} | "
                    f"severe predicted 3-4: {int((pr[sev] >= 3).sum())}/{int(sev.sum())} | "
                    f"referable predicted >=2: {int((pr[refb] >= 2).sum())}/{int(refb.sum())} | "
                    f"non-referable predicted >=2: {int((pr[~refb] >= 2).sum())}/{int((~refb).sum())}",
                    "confusion matrix (rows true 0-4, columns predicted 0-4):"]
            out += ["   " + " ".join(f"{v:4d}" for v in row) for row in cm]
            out.append("")
    # colour statistics of external images vs FGADR groups
    cfg = yaml.safe_load(open(args.config))
    rows = []
    fg = Path("outputs/tables/suffix_audit_images.csv")
    if fg.exists():
        a = pd.read_csv(fg)
        for grp, m in (("FGADR _1 (severe)", (a["group"] == "_1") & (a["grade"] >= 3)),
                       ("FGADR _1 (all)", a["group"] == "_1"), ("FGADR _2/_3", a["group"] != "_1")):
            rows.append({"set": grp, "n": int(m.sum()), **a.loc[m, COLOUR].median().to_dict()})
    rng = np.random.default_rng(0)
    for name, builder, key in (("IDRiD", build_idrid_grade_records, "idrid_root"),
                               ("DDR", build_ddr_grade_records, "ddr_root")):
        if not cfg["paths"].get(key) or not Path(cfg["paths"][key]).exists():
            continue
        recs = builder(cfg)
        if not recs:
            continue
        pick = rng.choice(len(recs), min(args.n_colour, len(recs)), replace=False)
        st = pd.DataFrame([props(recs[i]["image"]) for i in pick])
        rows.append({"set": name, "n": len(pick), **st[COLOUR].median().to_dict()})
    if rows:
        col = pd.DataFrame(rows)
        out += ["Colour statistics (medians over the fundus area):", col.round(3).to_string(index=False)]
        Path("outputs/tables").mkdir(parents=True, exist_ok=True)
        col.to_csv("outputs/tables/external_colour.csv", index=False)
    text = "\n".join(out)
    print(text)
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)
    Path("outputs/tables/external_audit.txt").write_text(text)
    print("\nwrote outputs/tables/external_audit.txt")


if __name__ == "__main__":
    main()
