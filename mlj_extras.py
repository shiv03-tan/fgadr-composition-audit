"""Two extra analyses for the Machine Learning journal version.

    python mlj_extras.py qwk          # seconds, CPU: how much pooled QWK would rise if the missed
                                      #   severe _1 images had been graded correctly
    python mlj_extras.py features     # GPU, ~20-40 min: head-input features of all 1,842 images
                                      #   for every grouped-CV fold model (C and A, 3 repeats x 5 folds)
    python mlj_extras.py dfr          # CPU, ~2 min: last-layer refitting on frozen features (DFR-style),
                                      #   group-balanced vs grade-balanced, out-of-fold

Run on the training PC from C:\\Users\\d1121\\cloen while NO other training is running.
Reads  outputs/{C,A}_s{seed}_gcv{r}{k}/predictions_test.csv, config.yaml, best.pth; splits/gcv/r{r}_fold{k}.csv
Writes outputs/mlj/qwk_fix.csv, outputs/mlj/feat_{M}_r{r}_k{k}.npz, outputs/mlj/dfr_oof.csv,
       outputs/mlj/dfr_summary.csv and prints a summary (copy it into outputs/mlj/mlj_log.txt).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/mlj"); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = {0: 42, 1: 7, 2: 2026}
MODELS = ("C", "A")


# ----------------------------------------------------------------------------- helpers
def qwk(y, p, k=5):
    O = np.zeros((k, k))
    for a, b in zip(y, p):
        O[a, b] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (w * O).sum() / (w * E).sum()


def pred_grade(P, ordinal):
    """Same rule as model.predict_grade: CORN -> number of cumulative P(y>k) above 0.5; softmax -> argmax."""
    if ordinal:
        cum = np.stack([P[:, k + 1:].sum(1) for k in range(4)], 1)
        return (cum > 0.5).sum(1)
    return P.argmax(1)


def load_oof(model, r):
    fs = [Path(f"outputs/{model}_s{SEEDS[r]}_gcv{r}{k}/predictions_test.csv") for k in range(5)]
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id").reset_index(drop=True)
    d["psev"] = d[["p3", "p4"]].sum(axis=1)
    d["g1"] = d["id"].str.endswith("_1")
    d["sev"] = d["y"] >= 3
    return d


def mcnemar_exact(b, c):
    from scipy.stats import binomtest
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue


# ----------------------------------------------------------------------------- 1. QWK correction
def qwk_fix():
    rows = []
    for model in MODELS:
        for r in SEEDS:
            d = load_oof(model, r)
            if d is None:
                print(f"skip {model} repeat {r}: predictions not found"); continue
            P = d[["p0", "p1", "p2", "p3", "p4"]].values
            g = pred_grade(P, ordinal=(model == "C"))
            y = d["y"].values.astype(int)
            base = qwk(y, g)
            s1 = (d.g1 & d.sev).values
            missed = s1 & (g < 3)
            g_fix = g.copy(); g_fix[missed] = y[missed]          # every missed severe _1 image graded correctly
            g_all = g.copy(); g_all[s1] = y[s1]                   # every severe _1 image graded correctly
            rows.append(dict(model=model, repeat=r + 1, qwk=round(base, 4), missed_sev1=int(missed.sum()),
                             qwk_if_missed_fixed=round(qwk(y, g_fix), 4),
                             gain=round(qwk(y, g_fix) - base, 4),
                             qwk_if_all_sev1_exact=round(qwk(y, g_all), 4)))
    t = pd.DataFrame(rows); t.to_csv(OUT / "qwk_fix.csv", index=False)
    print("\n== Pooled QWK if the missed severe _1 images had been graded correctly ==")
    print(t.to_string(index=False))
    print("(check: the qwk column should match Table 2 of the paper: C 0.836/0.825/0.819, A 0.806/0.802/0.807)")


# ----------------------------------------------------------------------------- 2. features
def features():
    import torch
    import yaml
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(Path(__file__).parent))
    from data import FundusDataset, build_fgadr_records, split_records
    from model import CLOEN
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        print("WARNING: no GPU found; this will be slow (several hours).")
    for model_name in MODELS:
        for r in SEEDS:
            for k in range(5):
                f = OUT / f"feat_{model_name}_r{r}_k{k}.npz"
                if f.exists():
                    print("[skip]", f); continue
                run = Path(f"outputs/{model_name}_s{SEEDS[r]}_gcv{r}{k}")
                if not (run / "best.pth").exists():
                    print("[missing]", run); continue
                cfg = yaml.safe_load(open(run / "config.yaml"))
                cfg["model"]["pretrained"] = False; cfg["model"]["backbone_ckpt"] = ""
                split_csv = f"splits/gcv/r{r}_fold{k}.csv"
                variant = cfg["run"]["variant"]
                net = CLOEN(cfg, variant).to(dev).eval()
                net.load_state_dict(torch.load(run / "best.pth", map_location=dev, weights_only=False)["model"])
                recs = build_fgadr_records(cfg)
                parts = split_records(recs, split_csv)
                X, ids, split, grade = [], [], [], []
                for sp in ("train", "val", "test"):
                    ds = FundusDataset(parts[sp], cfg["data"]["img_size"], train=False,
                                       cache_dir=cfg["paths"]["cache_dir"],
                                       color_norm=cfg["data"].get("color_norm", "none"))
                    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
                    gmap = {x["id"]: x["grade"] for x in parts[sp]}
                    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
                        for b in dl:
                            out = net.features(b["image"].to(dev))
                            X.append(out["head_input"].float().cpu().numpy())
                            ids += list(b["id"]); split += [sp] * len(b["id"])
                            grade += [gmap[i] for i in b["id"]]
                X = np.concatenate(X)
                np.savez_compressed(f, X=X, ids=np.array(ids), split=np.array(split), grade=np.array(grade),
                                    n_img=X.shape[1] if model_name == "A" else X.shape[1] - 36)
                print(f"{model_name} repeat {r + 1} fold {k}: {X.shape[0]} images, {X.shape[1]} features -> {f}",
                      flush=True)
                del net
                if dev.type == "cuda":
                    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- 3. last-layer refitting
def weights(g1, sev, grade, scheme):
    """Sample weights. 'grade': each severity class gets equal total weight (ordinary class balance).
    'group': in addition, severe _1 and severe _2/_3 get equal total weight (group-by-label balance)."""
    w = np.ones(len(sev), float)
    if scheme == "grade":
        for s in (True, False):
            m = sev == s
            w[m] = 1.0 / m.sum()
    else:
        cells = [(~sev), (sev & g1), (sev & ~g1)]
        share = [0.5, 0.25, 0.25]
        for m, sh in zip(cells, share):
            w[m] = sh / m.sum()
    return w * len(w) / w.sum()


def fit_head(Xtr, ytr, wtr, Xva, yva, wva):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xtr), ytr, sample_weight=wtr)
        loss = log_loss(yva, m.predict_proba(sc.transform(Xva))[:, 1], sample_weight=wva, labels=[0, 1])
        if best is None or loss < best[0]:
            best = (loss, C, m)
    return sc, best[2], best[1]


def dfr():
    rows = []
    for model_name in MODELS:
        for r in SEEDS:
            orig = load_oof(model_name, r)
            if orig is None:
                continue
            for k in range(5):
                f = OUT / f"feat_{model_name}_r{r}_k{k}.npz"
                if not f.exists():
                    print("[missing]", f, "- run: python mlj_extras.py features"); continue
                z = np.load(f, allow_pickle=True)
                X, ids, split, grade = z["X"], z["ids"].astype(str), z["split"].astype(str), z["grade"].astype(int)
                n_img = int(z["n_img"])
                g1 = np.char.endswith(ids, "_1"); sev = grade >= 3
                tr, va, te = split == "train", split == "val", split == "test"
                feats = {"image+lesion": slice(None), "image only": slice(0, n_img)}
                if model_name == "A":
                    feats = {"image only": slice(None)}
                for fname, sl in feats.items():
                    for scheme in ("grade", "group"):
                        wtr = weights(g1[tr], sev[tr], grade[tr], scheme)
                        wva = weights(g1[va], sev[va], grade[va], scheme)
                        sc, m, C = fit_head(X[tr][:, sl], sev[tr].astype(int), wtr,
                                            X[va][:, sl], sev[va].astype(int), wva)
                        p = m.predict_proba(sc.transform(X[te][:, sl]))[:, 1]
                        for i, pp in zip(ids[te], p):
                            rows.append(dict(model=model_name, repeat=r + 1, fold=k, features=fname,
                                             scheme=scheme, C=C, id=i, p_refit=pp))
            print(f"{model_name} repeat {r + 1}: refits done", flush=True)
    oof = pd.DataFrame(rows)
    if oof.empty:
        print("no features found"); return
    oof.to_csv(OUT / "dfr_oof.csv", index=False)

    summ = []
    for (model_name, r1, fname, scheme), sub in oof.groupby(["model", "repeat", "features", "scheme"]):
        orig = load_oof(model_name, r1 - 1).set_index("id")
        sub = sub.set_index("id").join(orig[["y", "g1", "sev", "psev"]], how="inner")
        s1, s23, ns1 = sub.g1 & sub.sev, ~sub.g1 & sub.sev, sub.g1 & ~sub.sev
        fp_orig = int((sub.psev[ns1] > 0.5).sum())
        # threshold that gives the same number of false severe calls among non-severe _1 as the original model
        sc_ns1 = np.sort(sub.p_refit[ns1].values)[::-1]
        thr_m = sc_ns1[fp_orig] if fp_orig < len(sc_ns1) else 0.0
        for label, thr in (("0.5", 0.5), ("matched FP", thr_m)):
            hit = sub.p_refit > thr
            b = int((~(sub.psev[s1] > 0.5) & hit[s1]).sum())   # found only after refitting
            c = int(((sub.psev[s1] > 0.5) & ~hit[s1]).sum())   # found only before
            summ.append(dict(model=model_name, repeat=r1, features=fname, scheme=scheme, threshold=label,
                             thr=round(float(thr), 3),
                             sev1_orig=int((sub.psev[s1] > 0.5).sum()), sev1_refit=int(hit[s1].sum()), n_sev1=int(s1.sum()),
                             sev23_orig=int((sub.psev[s23] > 0.5).sum()), sev23_refit=int(hit[s23].sum()),
                             fp_orig=fp_orig, fp_refit=int(hit[ns1].sum()),
                             only_refit=b, only_orig=c, mcnemar_p=round(mcnemar_exact(b, c), 4)))
    s = pd.DataFrame(summ); s.to_csv(OUT / "dfr_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n== Last-layer refitting on frozen features (out-of-fold) ==")
    print("grade = severity classes balanced; group = severe _1 and severe _2/_3 balanced as well")
    print(s.to_string(index=False))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "qwk"
    {"qwk": qwk_fix, "features": features, "dfr": dfr}[part]()
