"""Image-level audit of FGADR filename groups (journal).

For every original image: file type, original size, file size, field-of-view (FOV) fraction, colour,
vignetting, sharpness, JPEG quality traces and metadata. Prints per-group summaries and, among severe
images only, how well each property separates _1 from _2/_3 (AUC).
    python audit_suffix.py      -> outputs/tables/suffix_audit_images.csv, suffix_audit_summary.csv
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.metrics import roc_auc_score

from data import build_fgadr_records


def props(path):
    p = Path(path)
    r = {"ext": p.suffix.lower(), "file_kb": p.stat().st_size / 1024}
    with Image.open(p) as im:
        r["width"], r["height"] = im.size
        r["mode"] = im.mode
        r["n_exif_tags"] = len(im.getexif() or {})
        q = getattr(im, "quantization", None)
        r["jpeg_q0_mean"] = float(np.mean(q[0])) if q else np.nan     # luminance quantisation table
        r["has_icc"] = int(bool(im.info.get("icc_profile")))
        r["dpi"] = float(im.info.get("dpi", (np.nan,))[0])
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fov = gray > 15
    r["fov_frac"] = fov.mean()
    ys, xs = np.nonzero(fov)
    r["fov_diam_frac"] = (xs.max() - xs.min() + 1) / w if len(xs) else np.nan
    b, g, rr = [img[..., c][fov].astype(float) for c in range(3)]
    r.update(mean_r=rr.mean(), mean_g=g.mean(), mean_b=b.mean(), std_g=g.std(),
             rg_ratio=rr.mean() / max(g.mean(), 1e-6))
    yy, xx = np.mgrid[:h, :w]
    cy, cx = (ys.mean(), xs.mean()) if len(xs) else (h / 2, w / 2)
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (r["fov_diam_frac"] * w / 2 + 1e-6)
    centre = gray[(rad < 0.3) & fov].mean(); ring = gray[(rad > 0.7) & (rad < 0.9) & fov].mean()
    r["vignetting"] = ring / max(centre, 1e-6)
    c0 = gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    r["sharpness_lapvar"] = cv2.Laplacian(c0, cv2.CV_64F).var()
    r["noise_hf"] = np.abs(c0.astype(float) - cv2.GaussianBlur(c0, (5, 5), 0).astype(float)).mean()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    recs = build_fgadr_records(cfg)
    rows = []
    for i, rec in enumerate(recs):
        r = {"id": rec["id"], "grade": rec["grade"], "group": "_" + str(rec["id"]).split("_")[-1]}
        r.update(props(rec["image"]))
        rows.append(r)
        if i % 200 == 0:
            print(f"  {i}/{len(recs)}")
    d = pd.DataFrame(rows)
    out = Path("outputs/tables"); out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "suffix_audit_images.csv", index=False)
    print("\nfile type / size / mode per group:")
    print(d.groupby("group")[["ext", "mode"]].agg(lambda s: s.value_counts().to_dict()))
    print(d.groupby("group")[["width", "height"]].agg(lambda s: s.value_counts().head(3).to_dict()))
    num = [c for c in d.columns if d[c].dtype.kind in "fi" and c not in ("grade",)]
    sev = d[d["grade"] >= 3].copy()
    y = (sev["group"] == "_1").astype(int)
    summ = []
    for c in num:
        x = sev[c]
        ok = x.notna()
        auc = roc_auc_score(y[ok], x[ok]) if ok.sum() > 10 and x[ok].nunique() > 1 and y[ok].nunique() > 1 else np.nan
        summ.append({"property": c, "auc_severe_1_vs_23": max(auc, 1 - auc) if auc == auc else np.nan,
                     **{f"mean{g}": d.loc[d.group == g, c].mean() for g in ("_1", "_2", "_3")},
                     **{f"sev_mean{g}": sev.loc[sev.group == g, c].mean() for g in ("_1", "_2", "_3")}})
    s = pd.DataFrame(summ).sort_values("auc_severe_1_vs_23", ascending=False)
    s.to_csv(out / "suffix_audit_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nproperties ranked by how well they separate severe _1 from severe _2/_3 (AUC, 0.5 = none):")
    print(s.round(3).to_string(index=False))
    print(f"\nwrote {out / 'suffix_audit_images.csv'} and {out / 'suffix_audit_summary.csv'}")


if __name__ == "__main__":
    main()
