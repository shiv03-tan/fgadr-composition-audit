"""Severe images with an IRMA or NV mask, split by group (_1 vs _2/_3) and grade (3 vs 4).
CPU only, about 1-2 minutes. Run from the CLOEN folder:   python severe_by_grade.py
Writes outputs/mlj/severe_by_grade.csv and prints a table. Sanity check: the totals
should match the paper (IRMA or NV in 66 of 92 severe _1 and 63 of 842 severe _2/_3).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.stats import fisher_exact

EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def find(folder, stem):
    for e in EXTS:
        for x in (e, e.upper()):
            p = Path(folder) / f"{stem}{x}"
            if p.exists():
                return p
    return None


def has_pixels(p):
    if p is None:
        return False
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        m = np.array(Image.open(p).convert("L"))
    return bool((m > 0).any())


def main():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    root = Path(cfg["paths"]["fgadr_root"]); fc = cfg["fgadr"]
    df = pd.read_csv(root / fc["grade_csv"], header=None)
    if not str(df.iloc[0, 1]).strip().lstrip("-").isdigit():
        df = df.iloc[1:]
    rows = []
    for name, g in zip(df.iloc[:, 0].astype(str).str.strip(), df.iloc[:, 1].astype(int)):
        if g < 3:
            continue
        stem = Path(name).stem
        irma = has_pixels(find(root / fc["mask_dirs"]["IRMA"], stem))
        nv = has_pixels(find(root / fc["mask_dirs"]["NV"], stem))
        rows.append(dict(id=stem, grade=g, group="_1" if stem.endswith("_1") else "_2/_3",
                         irma=irma, nv=nv, either=irma or nv))
    d = pd.DataFrame(rows)
    out = d.groupby(["group", "grade"]).agg(n=("id", "size"), irma=("irma", "sum"), nv=("nv", "sum"),
                                            either=("either", "sum")).reset_index()
    tot = d.groupby("group").agg(n=("id", "size"), irma=("irma", "sum"), nv=("nv", "sum"),
                                 either=("either", "sum")).reset_index()
    tot["grade"] = "3+4"
    out = pd.concat([out, tot], ignore_index=True)
    print(out.to_string(index=False))
    for g in (3, 4):
        a = out[(out.group == "_1") & (out.grade == g)].iloc[0]
        b = out[(out.group == "_2/_3") & (out.grade == g)].iloc[0]
        p = fisher_exact([[a.either, a.n - a.either], [b.either, b.n - b.either]])[1]
        print(f"grade {g}: IRMA or NV in {a.either}/{a.n} (_1) vs {b.either}/{b.n} (_2/_3), Fisher p = {p:.2g}")
    Path("outputs/mlj").mkdir(parents=True, exist_ok=True)
    out.to_csv("outputs/mlj/severe_by_grade.csv", index=False)
    print("saved outputs/mlj/severe_by_grade.csv")


if __name__ == "__main__":
    main()
