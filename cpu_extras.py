"""CPU-only extras for the IJCAI paper (no training; safe to run while the GPU trains).

    python cpu_extras.py sweep     # seconds: threshold sweep + per-grade counts, grouped CV repeats
    python cpu_extras.py embed     # ~15-40 min on CPU: encoder features of every test image (repeat 1), 2-D map

Reads  outputs/C_s{seed}_gcv{r}{k}/predictions_test.csv, config.yaml, best.pth
Writes outputs/cpu_extras/thr_sweep.csv, per_grade.csv, embedding.csv, features_r0.npz, *.png
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/cpu_extras"); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = {0: 42, 1: 7, 2: 2026}


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_preds(r, model="C"):
    fs = [Path(f"outputs/{model}_s{SEEDS[r]}_gcv{r}{k}/predictions_test.csv") for k in range(5)]
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id")
    d["psev"] = d[["p3", "p4"]].sum(axis=1)
    d["g1"] = d["id"].str.endswith("_1"); d["sev"] = d["y"] >= 3
    return d


def sweep():
    rows, grade_rows = [], []
    for model in ("C", "A"):
        for r in SEEDS:
            d = load_preds(r, model)
            if d is None:
                print(f"skip {model} repeat {r}: predictions not found"); continue
            s1, s23, ns1 = d[d.g1 & d.sev], d[~d.g1 & d.sev], d[d.g1 & ~d.sev]
            for t in np.round(np.r_[np.arange(0.02, 0.99, 0.02), 0.5], 2):
                rows.append(dict(model=model, repeat=r, thr=t, sev1=int((s1.psev > t).sum()), n_sev1=len(s1),
                                 sev23=int((s23.psev > t).sum()), n_sev23=len(s23),
                                 false_sev1=int((ns1.psev > t).sum()), n_nonsev1=len(ns1)))
            for g in (3, 4):
                for grp, sub in (("_1", d[d.g1 & (d.y == g)]), ("_2/_3", d[~d.g1 & (d.y == g)])):
                    k, n = int((sub.psev > 0.5).sum()), len(sub)
                    lo, hi = wilson(k, n)
                    grade_rows.append(dict(model=model, repeat=r, grade=g, group=grp, found=k, n=n,
                                           sens=k / n if n else np.nan, ci_lo=lo, ci_hi=hi,
                                           pred_grade2=int((sub[["p0","p1","p2","p3","p4"]].values.argmax(1) == 2).sum())))
    pd.DataFrame(rows).drop_duplicates().sort_values(["model", "repeat", "thr"]).to_csv(OUT / "thr_sweep.csv", index=False)
    pg = pd.DataFrame(grade_rows); pg.to_csv(OUT / "per_grade.csv", index=False)
    print(pg.to_string(index=False))
    print("wrote", OUT / "thr_sweep.csv", "and", OUT / "per_grade.csv")


def embed(r=0):
    import torch, yaml
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(Path(__file__).parent))
    from data import FundusDataset, build_fgadr_records, split_records
    from model import CLOEN, VARIANTS, grade_probs
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    dev = torch.device("cpu")
    feats, rows = [], []
    for k in range(5):
        run = Path(f"outputs/C_s{SEEDS[r]}_gcv{r}{k}")
        cfg = yaml.safe_load(open(run / "config.yaml"))
        cfg["model"]["pretrained"] = False; cfg["model"]["backbone_ckpt"] = ""
        cfg["paths"]["split_csv"] = f"splits/gcv/r{r}_fold{k}.csv"   # the grouped-CV fold this run was tested on
        variant = cfg["run"]["variant"]
        model = CLOEN(cfg, variant).to(dev).eval()
        model.load_state_dict(torch.load(run / "best.pth", map_location=dev, weights_only=False)["model"])
        recs = build_fgadr_records(cfg)
        test = split_records(recs, cfg["paths"]["split_csv"])["test"]
        print(f"fold {k}: {len(test)} test images")
        ds = FundusDataset(test, cfg["data"]["img_size"], train=False, cache_dir=cfg["paths"]["cache_dir"],
                           color_norm=cfg["data"].get("color_norm", "none"))
        dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
        ordinal = VARIANTS[variant]["ordinal"]
        with torch.no_grad():
            for i, b in enumerate(dl):
                out = model(b["image"].to(dev))
                feats.append(out["global"].float().numpy())
                cls, _ = grade_probs(out["grade_logits"].float(), ordinal, 1.0)
                ps = cls[:, 3:].sum(1).numpy()
                for j, iid in enumerate(b["id"]):
                    rows.append(dict(id=iid, fold=k, psev_raw=float(ps[j])))
                if i % 20 == 0:
                    print(f"fold {k}: {min((i + 1) * 4, len(ds))}/{len(ds)} images", flush=True)
    grade = {x["id"]: x["grade"] for x in recs}
    df = pd.DataFrame(rows); df["grade"] = df["id"].map(grade)
    df["group"] = np.where(df["id"].str.endswith("_1"), "_1", "_2/_3")
    X = np.concatenate(feats)
    np.savez_compressed(OUT / f"features_r{r}.npz", X=X, ids=df["id"].values)
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    Z = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    E = TSNE(2, init="pca", perplexity=30, random_state=0).fit_transform(Z)
    df["x"], df["y"] = E[:, 0], E[:, 1]
    df.to_csv(OUT / "embedding.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    for lab, m, c in (("grade 0-2, _1", (df.grade < 3), "#bbbbbb"), ("severe, _2/_3", (df.grade >= 3) & (df.group != "_1"), "#d9822b"),
                      ("severe, _1", (df.grade >= 3) & (df.group == "_1"), "#2a6fbb")):
        ax.scatter(df.x[m], df.y[m], s=4, c=c, label=lab)
    ax.legend(markerscale=3); ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(OUT / "embedding_preview.png", dpi=150, bbox_inches="tight")
    print("wrote", OUT / "embedding.csv")


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    sweep() if part == "sweep" else embed()
