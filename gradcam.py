"""Grad-CAM for the severe-DR probability P(y>=3) on severe test images (journal).

Shows what the encoder looks at for missed severe _1 images and detected severe _2/_3 images.
    python gradcam.py --run outputs/C_s42 --n 6
Writes <run>/gradcam_severe.png (rows: missed _1, detected _1, detected _2/_3) and gradcam_severe.csv.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from data import FundusDataset, build_fgadr_records, split_records
from model import CLOEN, VARIANTS, grade_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/C_s42")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    variant = cfg["run"]["variant"]; v = VARIANTS[variant]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLOEN(cfg, variant).to(dev)
    model.load_state_dict(torch.load(run / "best.pth", map_location=dev, weights_only=False)["model"])
    model.eval()
    test = [r for r in split_records(build_fgadr_records(cfg), cfg["paths"]["split_csv"])["test"] if r["grade"] >= 3]
    ds = FundusDataset(test, cfg["data"]["img_size"], train=False, cache_dir=cfg["paths"]["cache_dir"],
                       color_norm=cfg["data"].get("color_norm", "none"))
    rows, cams, imgs = [], {}, {}
    for i in range(len(ds)):
        b = ds[i]
        x = b["image"][None].to(dev)
        model.zero_grad(set_to_none=True)
        out = model(x)
        feat = model._last_feat
        feat.retain_grad()
        _, cum = grade_probs(out["grade_logits"], v["ordinal"])
        score = cum[0, 2]                                    # P(y >= 3)
        score.backward()
        w = feat.grad.float().mean((2, 3), keepdim=True)
        cam = F.relu((w * feat.float()).sum(1))[0]
        cam = (cam / cam.max().clamp_min(1e-8)).detach().cpu().numpy()
        rid = b["id"]
        g1 = str(rid).endswith("_1")
        rows.append({"id": rid, "grade": int(b["grade"]), "group": "_1" if g1 else "_2/_3",
                     "p_severe": float(score.detach()), "detected": bool(score.item() > 0.5)})
        cams[rid] = cam
        im = b["image"].permute(1, 2, 0).numpy()
        imgs[rid] = (im - im.min()) / (im.max() - im.min() + 1e-8)
    df = pd.DataFrame(rows)
    df.to_csv(run / "gradcam_severe.csv", index=False)
    sets = [("missed severe _1", df[(df.group == "_1") & ~df.detected]),
            ("detected severe _1", df[(df.group == "_1") & df.detected]),
            ("detected severe _2/_3", df[(df.group == "_2/_3") & df.detected])]
    n = args.n
    fig, axes = plt.subplots(len(sets), n, figsize=(2.0 * n, 2.2 * len(sets)))
    for r, (title, sub) in enumerate(sets):
        sub = sub.sort_values("p_severe").head(n)
        for c in range(n):
            ax = axes[r, c]; ax.axis("off")
            if c < len(sub):
                rid = sub.iloc[c]["id"]
                im = imgs[rid]
                cam = cv2.resize(cams[rid], im.shape[:2][::-1])
                ax.imshow(im); ax.imshow(cam, cmap="jet", alpha=0.4)
                ax.set_title(f"{rid}  g{sub.iloc[c]['grade']}  p={sub.iloc[c]['p_severe']:.2f}", fontsize=7)
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, rotation=90, va="center",
                        ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(run / "gradcam_severe.png", dpi=150)
    print(df.groupby(["group", "detected"]).size())
    print(f"wrote {run / 'gradcam_severe.png'}")


if __name__ == "__main__":
    main()
