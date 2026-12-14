"""Build an FGADR-like dataset from DDR with a planted group cue (IJCAI planted-cue experiment).

    python make_ddr_sim.py "C:/path/to/DDR"              # DDR folder (or set paths.ddr_root in config.yaml)
    python make_ddr_sim.py "C:/path/to/DDR" --cue-only   # rewrite only ddr_sim/cue (same images and ids)

Copies the FGADR structure with DDR images whose grades are consistent by construction:
  group A (file suffix _1): 101/212/595 images of grades 0/1/2 + 92 severe (grade 3-4) images
  group B (file suffix _2): 842 severe images
Two copies are written, identical except for the cue:
  ddr_sim/nocue/  every image processed the same way (resize, JPEG q95)
  ddr_sim/cue/    group B images also get a colour shift (red x1.15, blue x0.90) and mild noise (SD 3) inside the fundus
Each copy has Original_Images/ and DR_Seg_Grading_Label.csv, so train.py and evaluate.py read it with
--set paths.fgadr_root=ddr_sim/cue (no lesion masks: use the grading-only variant A).
Writes ddr_sim/ids.csv and prints how well the cue alone separates the groups (AUC of red/green ratio).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from data import build_ddr_grade_records, read_image  # noqa: E402

TARGET_NONSEV = {0: 101, 1: 212, 2: 595}
N_SEV, N_SEV_A, FGADR_G3 = 934, 92, 647
R_GAIN, B_GAIN, NOISE_SD, LONG_SIDE, JPEG_Q = 1.15, 0.90, 3.0, 1024, 95
OUT = Path("ddr_sim")


def cue(img, seed):
    """Colour shift plus mild sensor-like noise inside the fundus (FGADR groups differ in colour and noise)."""
    inside = img.max(axis=2) > 10
    x = img.astype(np.float32)
    x[..., 0][inside] *= R_GAIN
    x[..., 2][inside] *= B_GAIN
    noise = np.random.default_rng(seed).normal(0, NOISE_SD, x.shape).astype(np.float32)
    x[inside] += noise[inside]
    return np.clip(x, 0, 255).astype(np.uint8)


def stats(img):
    """Ten simple statistics, as in the FGADR audit: channel means and SDs, red/green ratio, noise, field of view."""
    inside = img.max(axis=2) > 10
    px = img[inside].astype(np.float32)
    g = img[..., 1].astype(np.float32)
    hf = (g - cv2.GaussianBlur(g, (5, 5), 0))[inside]
    return np.r_[px.mean(0), px.std(0), px[:, 0].mean() / max(1.0, px[:, 1].mean()), hf.std(),
                 np.abs(hf).mean(), inside.mean()]


def cv_auc(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def rg_ratio(img):
    inside = img.max(axis=2) > 10
    return float(img[..., 0][inside].mean() / max(1.0, img[..., 1][inside].mean()))


CUE_ONLY = "--cue-only" in sys.argv


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        cfg["paths"]["ddr_root"] = args[0]
    if not cfg["paths"].get("ddr_root") or not Path(cfg["paths"]["ddr_root"]).exists():
        raise SystemExit('Give the DDR folder: python make_ddr_sim.py "C:/path/to/DDR" (the folder that contains DR_grading)')
    print("DDR folder:", cfg["paths"]["ddr_root"])
    recs = build_ddr_grade_records(cfg, key="train_sets") + build_ddr_grade_records(cfg, key="grade_sets")
    seen, pool = set(), []
    for r in recs:
        if r["id"] not in seen:
            seen.add(r["id"]); pool.append(r)
    df = pd.DataFrame({"stem": [r["id"] for r in pool], "grade": [r["grade"] for r in pool],
                       "path": [str(r["image"]) for r in pool]})
    print("DDR gradable images by grade:", df.grade.value_counts().sort_index().to_dict())
    rng = np.random.default_rng(42)
    pick = lambda d, n: d.iloc[rng.permutation(len(d))[:n]]
    parts = []
    for g, n in TARGET_NONSEV.items():
        d = df[df.grade == g]
        if len(d) < n:
            raise SystemExit(f"DDR has only {len(d)} grade-{g} images, need {n}")
        parts.append(pick(d, n).assign(group="A"))
    n3 = min(FGADR_G3, int((df.grade == 3).sum())); n4 = N_SEV - n3
    if (df.grade == 4).sum() < n4:
        raise SystemExit("not enough severe DDR images")
    sev = pd.concat([pick(df[df.grade == 3], n3), pick(df[df.grade == 4], n4)])
    sev = sev.iloc[rng.permutation(len(sev))]
    # severe images for group A: proportional to grade
    a3 = round(N_SEV_A * n3 / N_SEV); a4 = N_SEV_A - a3
    sevA = pd.concat([sev[sev.grade == 3].iloc[:a3], sev[sev.grade == 4].iloc[:a4]])
    sevB = sev.drop(sevA.index)
    parts += [sevA.assign(group="A"), sevB.assign(group="B")]
    sim = pd.concat(parts).reset_index(drop=True)
    sim["id"] = [f"{i:04d}_{1 if g == 'A' else 2}" for i, g in zip(rng.permutation(len(sim)), sim.group)]
    print("simulated set:", sim.groupby(["group", "grade"]).size().to_dict())
    copies = ("cue",) if CUE_ONLY else ("nocue", "cue")
    if CUE_ONLY:
        old = pd.read_csv(OUT / "ids.csv", dtype={"id": str})
        assert list(old.id) == list(sim.id), "selection changed - run without --cue-only"
        print("rewriting the cue copy only (same images and ids)")
    rg = []
    for copy in copies:
        (OUT / copy / "Original_Images").mkdir(parents=True, exist_ok=True)
        sim[["id", "grade"]].assign(id=sim.id + ".jpg").to_csv(OUT / copy / "DR_Seg_Grading_Label.csv", index=False)
    for i, r in sim.iterrows():
        img = read_image(r.path)
        h, w = img.shape[:2]; s = LONG_SIDE / max(h, w)
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        out = {"nocue": img, "cue": cue(img, i) if r.group == "B" else img}
        for copy in copies:
            im = out[copy]
            cv2.imwrite(str(OUT / copy / "Original_Images" / f"{r.id}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        if r.grade >= 3:
            ri = cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(out["cue"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1], 1)[..., ::-1]
            rg.append((r.group == "A", stats(img), stats(ri)))
        if i % 200 == 0:
            print(f"{i}/{len(sim)} images written", flush=True)
    if not CUE_ONLY:
        sim.drop(columns="path").to_csv(OUT / "ids.csv", index=False)
    y = np.array([t[0] for t in rg]).astype(int)
    X0, X1 = np.array([t[1] for t in rg]), np.array([t[2] for t in rg])
    print(f"severe images, group A vs B, cross-validated AUC of 10 simple statistics: without cue {cv_auc(X0, y):.3f}, "
          f"with cue {cv_auc(X1, y):.3f}  (FGADR _1 vs _2/_3: 0.994)")
    print(f"red/green ratio alone: without cue {roc_auc_score(y, -X0[:, 6]):.3f}, with cue {roc_auc_score(y, -X1[:, 6]):.3f}"
          f"  (FGADR: 0.906)")
    print("done: ddr_sim/nocue, ddr_sim/cue, ddr_sim/ids.csv")


if __name__ == "__main__":
    main()
