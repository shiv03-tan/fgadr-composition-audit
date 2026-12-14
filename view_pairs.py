"""Save side-by-side views of flagged duplicate pairs for a visual check on this computer (images stay local).

    python view_pairs.py --ddr "C:/Datasets/DDR/DDR-dataset"      -> outputs/audit/pairs/*.jpg

Saves every pair with r >= 0.98 that has different grades or crosses an official split (train/valid/test),
plus up to 10 other pairs per dataset as a sample.
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

import audit_datasets as A

ap = argparse.ArgumentParser(); ap.add_argument("--ddr"); ap.add_argument("--aptos"); ap.add_argument("--idrid")
args = ap.parse_args()
where = {}
for name, rows in A.collect(args).items():
    for r, subset in rows:
        where[(name, subset, Path(r["image"]).stem)] = Path(r["image"])
d = pd.read_csv("outputs/audit/duplicates.csv")
d = d[d.r >= 0.98]
key = (d.grade_a != d.grade_b) | (d.subset_a != d.subset_b)
pick = pd.concat([d[key], d[~key].groupby("dataset").head(10)])
out = Path("outputs/audit/pairs"); out.mkdir(parents=True, exist_ok=True)
for i, r in enumerate(pick.itertuples()):
    pa, pb = where.get((r.dataset, r.subset_a, r.id_a)), where.get((r.dataset, r.subset_b, r.id_b))
    if pa is None or pb is None:
        print("not found:", r.id_a, r.id_b); continue
    ims = [Image.open(p).convert("RGB") for p in (pa, pb)]
    ims = [im.resize((600, round(600 * im.height / im.width))) for im in ims]
    h = max(im.height for im in ims)
    canvas = Image.new("RGB", (1220, h + 40), "white")
    canvas.paste(ims[0], (0, 40)); canvas.paste(ims[1], (620, 40))
    dr = ImageDraw.Draw(canvas)
    dr.text((5, 5), f"{r.id_a} ({r.subset_a}) grade {r.grade_a}", fill="black")
    dr.text((625, 5), f"{r.id_b} ({r.subset_b}) grade {r.grade_b}   r={r.r}", fill="black")
    tag = "CONFLICT_" if r.grade_a != r.grade_b else ("CROSS_" if r.subset_a != r.subset_b else "")
    canvas.save(out / f"{tag}{r.dataset}_{i:03d}.jpg", quality=85)
print(f"saved {len(pick)} pairs to {out}")
