"""Summary of the repeated, duplicate-grouped cross-validation (journal revision).

    python gcv_summary.py
Reads outputs/{C,A}_s{seed}_gcv{r}{k}/predictions_test.csv, splits/gcv/groups.csv, cache/640 masks.
Writes outputs/tables/gcv_summary.csv, gcv_mcnemar.csv, gcv_lrt.csv and prints everything.

Primary analyses (pre-specified for the paper): severe-DR sensitivity in _1 versus _2/_3, and the
paired CLOEN versus grading-only comparison on severe _1 images. Everything else is exploratory.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

warnings.filterwarnings("ignore")
VARIANTS = ["C", "A"]
SEEDS = {0: 42, 1: 7, 2: 2026}
TAB = Path("outputs/tables")
LESIONS = ["MA", "HE", "EX", "SE", "IRMA", "NV"]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(v, r):
    parts = []
    for k in range(5):
        f = Path(f"outputs/{v}_s{SEEDS[r]}_gcv{r}{k}/predictions_test.csv")
        if not f.exists():
            return None
        parts.append(pd.read_csv(f, dtype={"id": str}).assign(fold=k))
    d = pd.concat(parts, ignore_index=True)
    P = d[[f"p{i}" for i in range(5)]].values
    d["p_sev"] = P[:, 3:].sum(1)
    d["g1"] = d["id"].str.endswith("_1")
    return d


def dedup_ids():
    g = pd.read_csv("splits/gcv/groups.csv", dtype={"id": str, "dup_group": str})
    drop = set()
    for _, grp in g.groupby("dup_group"):
        if len(grp) < 2:
            continue
        drop |= set(grp["id"])                     # evaluation sensitivity analysis: exclude every copy
    return drop


def gt_areas(ids):
    rows = []
    for i in ids:
        m = np.load(f"cache/640/FGADR_{i}.npz")["mask"].astype(np.float32)
        rows.append(m.reshape(-1, m.shape[2]).mean(0))
    return np.log(np.array(rows) + 1e-5)


def loglik(X, y):
    p = LogisticRegression(penalty=None, max_iter=10000).fit(X, y).predict_proba(X)[:, 1]
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def metrics(d, tag):
    sev = d["y"] >= 3
    s1, s23 = sev & d["g1"], sev & ~d["g1"]
    k1, n1 = int((d.loc[s1, "p_sev"] > 0.5).sum()), int(s1.sum())
    k23, n23 = int((d.loc[s23, "p_sev"] > 0.5).sum()), int(s23.sum())
    pr = d.loc[s1, "pred"]
    g1 = d[d["g1"]]
    lo, hi = wilson(k1, n1)
    return {f"{tag}n_images": len(d), f"{tag}qwk": cohen_kappa_score(d["y"], d["pred"], weights="quadratic"),
            f"{tag}qwk_1": cohen_kappa_score(g1["y"], g1["pred"], weights="quadratic"),
            f"{tag}sev1_found": k1, f"{tag}sev1_n": n1, f"{tag}sens_1": k1 / n1, f"{tag}sens_1_lo": lo, f"{tag}sens_1_hi": hi,
            f"{tag}sev23_found": k23, f"{tag}sev23_n": n23,
            f"{tag}fisher_p": fisher_exact([[k1, n1 - k1], [k23, n23 - k23]])[1],
            f"{tag}sev1_pred34": int((pr >= 3).sum()), f"{tag}sev1_pred2": int((pr == 2).sum()),
            f"{tag}sev1_pred01": int((pr <= 1).sum()),
            f"{tag}auroc_sev_vs_nonsev_1": roc_auc_score(g1["y"] >= 3, g1["p_sev"]),
            f"{tag}ap_sev_vs_nonsev_1": average_precision_score(g1["y"] >= 3, g1["p_sev"]),
            f"{tag}median_psev_sev1": float(d.loc[s1, "p_sev"].median()),
            f"{tag}median_psev_sev23": float(d.loc[s23, "p_sev"].median())}


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    drop = dedup_ids()
    print(f"De-duplicated analysis drops {len(drop)} images")
    rows, mc, lrt, data = [], [], [], {}
    areas = None
    for r in SEEDS:
        for v in VARIANTS:
            d = load(v, r)
            if d is None:
                print(f"[missing] {v} repeat {r}")
                continue
            data[(v, r)] = d
            row = {"variant": v, "repeat": r, "seed": SEEDS[r], **metrics(d, ""), **metrics(d[~d["id"].isin(drop)], "dedup_")}
            rows.append(row)
            print(f"{v} repeat {r}: QWK {row['qwk']:.3f} | severe _1 {row['sev1_found']}/{row['sev1_n']} "
                  f"({row['sens_1']:.0%}, {row['sens_1_lo']:.0%}-{row['sens_1_hi']:.0%}) | _2/_3 "
                  f"{row['sev23_found']}/{row['sev23_n']} | pred 3-4/2/0-1 {row['sev1_pred34']}/{row['sev1_pred2']}/"
                  f"{row['sev1_pred01']} | AUROC _1 {row['auroc_sev_vs_nonsev_1']:.3f} | de-dup: QWK "
                  f"{row['dedup_qwk']:.3f}, severe _1 {row['dedup_sev1_found']}/{row['dedup_sev1_n']}")
            # out-of-fold adjusted association: severe call ~ log expert areas (+ group), all severe images
            s = d[d["y"] >= 3].reset_index(drop=True)
            if areas is None or len(areas) != len(s):
                areas = gt_areas(s["id"]); area_ids = list(s["id"])
            X = areas[[area_ids.index(i) for i in s["id"]]]
            y = (s["p_sev"] > 0.5).astype(int).values
            g = s["g1"].astype(int).values[:, None]
            stat = 2 * (loglik(np.hstack([X, g]), y) - loglik(X, y))
            coef = LogisticRegression(penalty=None, max_iter=10000).fit(np.hstack([X, g]), y).coef_[0][-1]
            lrt.append({"variant": v, "repeat": r, "n_severe": len(s), "group_coef": coef,
                        "odds_ratio_1_vs_23": float(np.exp(coef)), "lrt_p": float(chi2.sf(max(stat, 0), 1))})
            print(f"   out-of-fold LRT (group | 6 expert areas): OR {np.exp(coef):.3g}, p = {lrt[-1]['lrt_p']:.2g}")
        if ("C", r) in data and ("A", r) in data:
            a = data[("C", r)].set_index("id"); b = data[("A", r)].set_index("id")
            ids = a.index[(a["y"] >= 3) & a.index.str.endswith("_1")]
            ca, cb = a.loc[ids, "p_sev"] > 0.5, b.loc[ids, "p_sev"] > 0.5
            n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
            p = binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0
            mc.append({"repeat": r, "C_found": int(ca.sum()), "A_found": int(cb.sum()), "only_C": n10, "only_A": n01,
                       "mcnemar_p": p})
            print(f"   McNemar repeat {r}: C {int(ca.sum())} vs A {int(cb.sum())} of {len(ids)}, discordant "
                  f"{n10}/{n01}, p = {p:.3f}")
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "gcv_summary.csv", index=False)
    pd.DataFrame(mc).to_csv(TAB / "gcv_mcnemar.csv", index=False)
    pd.DataFrame(lrt).to_csv(TAB / "gcv_lrt.csv", index=False)
    print("\nMean (SD) over repeats:")
    for v, g in df.groupby("variant"):
        print(f"  {v}: QWK {g['qwk'].mean():.3f} ({g['qwk'].std():.3f}); sensitivity _1 {g['sens_1'].mean():.3f} "
              f"({g['sens_1'].std():.3f}); found {g['sev1_found'].tolist()} of 92; AUROC _1 "
              f"{g['auroc_sev_vs_nonsev_1'].mean():.3f}; de-dup sensitivity _1 {g['dedup_sens_1'].mean():.3f}")
    print("\nwrote gcv_summary.csv, gcv_mcnemar.csv, gcv_lrt.csv")


if __name__ == "__main__":
    main()
