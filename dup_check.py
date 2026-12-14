"""Verify the near-duplicate pairs found by cv_scores.py (journal revision).

    python dup_check.py
Reads  outputs/tables/duplicates.csv, cache/640/FGADR_*.npz, the FGADR grade file
Writes outputs/tables/duplicates_checked.csv  (numbers only: safe to send)
       outputs/figures/duplicates_sheet.png   (FGADR images: for YOUR eyes only, do not send or share)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data import build_fgadr_records

TAB, FIG = Path("outputs/tables"), Path("outputs/figures")


def main():
    d = pd.read_csv(TAB / "duplicates.csv", dtype={"a": str, "b": str})
    cfg = yaml.safe_load(open("config.yaml"))
    grade = {r["id"]: r["grade"] for r in build_fgadr_records(cfg)}
    rows, thumbs = [], []
    for _, r in d.iterrows():
        A = np.load(f"cache/640/FGADR_{r['a']}.npz")
        B = np.load(f"cache/640/FGADR_{r['b']}.npz")
        ia, ib = A["img"].astype(np.float32), B["img"].astype(np.float32)
        ma, mb = A["mask"] > 0, B["mask"] > 0
        fov = (ia.mean(2) > 15) | (ib.mean(2) > 15)           # ignore the black border
        mad = float(np.abs(ia - ib)[fov].mean())
        corr = float(np.corrcoef(ia[fov].ravel(), ib[fov].ravel())[0, 1])
        inter, union = (ma & mb).sum(), (ma | mb).sum()
        rows.append({**r.to_dict(), "grade_a": grade.get(r["a"]), "grade_b": grade.get(r["b"]),
                     "same_grade": grade.get(r["a"]) == grade.get(r["b"]),
                     "mean_abs_pixel_diff": round(mad, 2), "pixel_corr": round(corr, 4),
                     "mask_iou_all_lesions": round(float(inter / union), 3) if union else None})
        thumbs.append((r["a"], r["b"], A["img"][::8, ::8], B["img"][::8, ::8]))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "duplicates_checked.csv", index=False)
    same = out["mean_abs_pixel_diff"] < 3
    print(f"{len(out)} pairs; pixel-identical (mean abs diff < 3): {int(same.sum())}")
    print(f"  same group: {int(out['same_group'].sum())}; same grade: {int(out['same_grade'].sum())}; "
          f"different grade: {int((~out['same_grade']).sum())}")
    print(f"  in different CV test folds: {int((out['cv_fold_a'] != out['cv_fold_b']).sum())}; "
          f"split across fixed train/test: {int(((out['fixed_a'] == 'test') ^ (out['fixed_b'] == 'test')).sum())}")
    print(out[["a", "b", "hamming", "grade_a", "grade_b", "mean_abs_pixel_diff", "pixel_corr",
               "mask_iou_all_lesions", "cv_fold_a", "cv_fold_b", "fixed_a", "fixed_b"]].to_string(index=False))
    # contact sheet for visual checking on this PC only
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(thumbs)
    fig, axes = plt.subplots(n, 2, figsize=(4, 2 * n))
    axes = np.atleast_2d(axes)
    for k, (a, b, ta, tb) in enumerate(thumbs):
        for j, (name, t) in enumerate(((a, ta), (b, tb))):
            axes[k, j].imshow(t); axes[k, j].axis("off")
            axes[k, j].set_title(f"{name} g{grade.get(name)}", fontsize=6)
    plt.tight_layout(); FIG.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG / "duplicates_sheet.png", dpi=120); plt.close()
    print(f"\nwrote {TAB / 'duplicates_checked.csv'} (send this) and {FIG / 'duplicates_sheet.png'} (look, do not send)")


if __name__ == "__main__":
    main()
