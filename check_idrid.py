"""Re-check the IDRiD external numbers reported in the paper (Section 5.11).
Reads results.json / results_external.json and predictions_idrid_grade.csv of the fixed-split runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {"CLOEN (FGADR only)": ["C_s42", "C_s7", "C_s2026"],
          "CLOEN + DDR, APTOS, style (multi)": ["C_s42_multi", "C_s7_multi", "C_s2026_multi"],
          "CLOEN + DDR, APTOS (mdata)": ["C_s42_mdata", "C_s7_mdata", "C_s2026_mdata"]}
MET = ["qwk", "acc", "ece", "ref_auc", "ref_sens@spec90"]


def load(run):
    for name in ("results.json", "results_external.json"):
        f = Path("outputs") / run / name
        if f.exists():
            r = json.load(open(f))
            if "idrid_grade" in r:
                return r
    return None


for label, runs in GROUPS.items():
    print(f"\n== {label} ==")
    vals = {m: [] for m in MET}; dice = {}
    for run in runs:
        r = load(run)
        if r is None:
            print(f"  {run}: no IDRiD results found"); continue
        g = r["idrid_grade"].get("grading", {})
        line = [f"{m}={g[m]['value']:.3f}" for m in MET if m in g]
        for m in MET:
            if m in g:
                vals[m].append(g[m]["value"])
        seg = r.get("idrid_seg", {}).get("segmentation", {})
        for l, x in seg.items():
            if x.get("dice") is not None:
                dice.setdefault(l, []).append(x["dice"])
        p = Path("outputs") / run / "predictions_idrid_grade.csv"
        if p.exists():
            d = pd.read_csv(p)
            sev = d["y"] >= 3
            line.append(f"severe called 3-4: {int((d.loc[sev, 'pred'] >= 3).sum())}/{int(sev.sum())}")
        print(f"  {run}: " + "  ".join(line))
    for m, v in vals.items():
        if v:
            print(f"  mean+-SD {m}: {np.mean(v):.3f} +- {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}  (n={len(v)})")
    for l, v in dice.items():
        print(f"  IDRiD Dice {l}: {np.mean(v):.3f} +- {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}")
