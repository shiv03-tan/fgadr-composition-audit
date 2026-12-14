"""Pool the held-out test predictions of the 5 CV folds and report per-group results (journal).

    python cv_summary.py --variants C A C_gg      (C_gg = variant C, run folders outputs/C_s42_ggcv{k})
Writes outputs/tables/cv_summary.csv and prints severe-DR sensitivity per filename group with
95% Wilson intervals (each severe image counted once), Fisher's exact test, QWK overall and in _1.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from sklearn.metrics import cohen_kappa_score, roc_auc_score


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["C", "A"])
    ap.add_argument("--seed", default="42")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    rows, called = [], {}
    for v in args.variants:
        base, _, tag = v.partition("_")
        parts = []
        for k in range(args.k):
            f = Path(f"outputs/{base}_s{args.seed}_{tag}cv{k}/predictions_test.csv")
            if not f.exists():
                print(f"[missing] {f}")
                continue
            d = pd.read_csv(f, dtype={"id": str}); d["fold"] = k
            parts.append(d)
        if len(parts) < args.k:
            print(f"{v}: only {len(parts)} folds available, skipped")
            continue
        d = pd.concat(parts, ignore_index=True)
        assert d["id"].is_unique, "an image appears in two test folds"
        d["g1"] = d["id"].str.endswith("_1")
        pcols = [c for c in d.columns if c.startswith("p") and c[1:].isdigit()]
        P = d[pcols].values
        p_sev = P[:, 3:].sum(1); p_ref = P[:, 2:].sum(1)
        sev = d["y"] >= 3
        r = {"variant": v, "n_images": len(d)}
        for name, m in (("1", d["g1"]), ("23", ~d["g1"])):
            n = int((sev & m).sum()); k_ = int(((p_sev > 0.5) & sev & m).sum())
            lo, hi = wilson(k_, n)
            r.update({f"severe_n_{name}": n, f"severe_found_{name}": k_, f"sens_{name}": k_ / n,
                      f"sens_{name}_lo": lo, f"sens_{name}_hi": hi})
            for gr in (3, 4):
                mm = m & (d["y"] == gr)
                r[f"found_g{gr}_{name}"] = f"{int(((p_sev > 0.5) & mm).sum())}/{int(mm.sum())}"
        a, b = r["severe_found_1"], r["severe_n_1"] - r["severe_found_1"]
        c, e = r["severe_found_23"], r["severe_n_23"] - r["severe_found_23"]
        r["fisher_p"] = fisher_exact([[a, b], [c, e]])[1]
        r["qwk"] = cohen_kappa_score(d["y"], d["pred"], weights="quadratic")
        g1 = d[d["g1"]]
        r["qwk_1"] = cohen_kappa_score(g1["y"], g1["pred"], weights="quadratic")
        r["ref_auc"] = roc_auc_score(d["y"] >= 2, p_ref)
        r["ref_auc_1"] = roc_auc_score(g1["y"] >= 2, p_ref[d["g1"].values])
        nonsev1 = d["g1"] & ~sev
        r["overgraded_nonsevere_1"] = f"{int(((p_sev > 0.5) & nonsev1).sum())}/{int(nonsev1.sum())}"
        per_fold = d[sev & d["g1"]].groupby("fold").apply(lambda x: (x[pcols[3:]].sum(1) > 0.5).mean())
        r["sens_1_per_fold"] = " ".join(f"{x:.2f}" for x in per_fold)
        # clinical endpoint: severe images predicted severe (3-4), undergraded but still referred (2), not referred (0-1)
        for name, m in (("1", d["g1"]), ("23", ~d["g1"])):
            pr = d.loc[sev & m, "pred"]
            r[f"severe_pred34_{name}"], r[f"severe_pred2_{name}"], r[f"severe_pred01_{name}"] = \
                int((pr >= 3).sum()), int((pr == 2).sum()), int((pr <= 1).sum())
        called[v] = d.set_index("id").loc[lambda x: (x["y"] >= 3) & x.index.str.endswith("_1")].sort_index()
        called[v] = (called[v][pcols[3:]].sum(1) > 0.5)
        rows.append(r)
        print(f"\n== {v} (5-fold CV, {len(d)} held-out images)")
        print(f"   severe found in _1   : {r['severe_found_1']}/{r['severe_n_1']} = {r['sens_1']:.1%} "
              f"[{r['sens_1_lo']:.1%}, {r['sens_1_hi']:.1%}]   (grade3 {r['found_g3_1']}, grade4 {r['found_g4_1']})")
        print(f"   severe found in _2/_3: {r['severe_found_23']}/{r['severe_n_23']} = {r['sens_23']:.1%} "
              f"[{r['sens_23_lo']:.1%}, {r['sens_23_hi']:.1%}]   (grade3 {r['found_g3_23']}, grade4 {r['found_g4_23']})")
        print(f"   Fisher p = {r['fisher_p']:.2e} | QWK {r['qwk']:.3f} | QWK _1 {r['qwk_1']:.3f} | "
              f"referral AUC {r['ref_auc']:.3f} (_1 {r['ref_auc_1']:.3f}) | _1 sensitivity per fold: {r['sens_1_per_fold']}")
        print(f"   severe images by predicted grade (3-4 / 2 = undergraded but referred / 0-1 = not referred): "
              f"_1 {r['severe_pred34_1']}/{r['severe_pred2_1']}/{r['severe_pred01_1']}, "
              f"_2/_3 {r['severe_pred34_23']}/{r['severe_pred2_23']}/{r['severe_pred01_23']}")
    # exact McNemar test on the same 92 severe _1 images, for every pair of variants
    pairs = []
    names = list(called)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = called[names[i]], called[names[j]]
            a, b = a.align(b, join="inner")
            n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
            p = binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0
            pairs.append({"a": names[i], "b": names[j], "n": len(a), "found_a": int(a.sum()), "found_b": int(b.sum()),
                          "only_a": n10, "only_b": n01, "mcnemar_p": p})
            print(f"   McNemar on severe _1 ({len(a)} images): {names[i]} {int(a.sum())} vs {names[j]} {int(b.sum())}, "
                  f"discordant {n10}/{n01}, exact p = {p:.3f}")
    if pairs:
        Path("outputs/tables").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pairs).to_csv("outputs/tables/cv_mcnemar.csv", index=False)
    if rows:
        Path("outputs/tables").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv("outputs/tables/cv_summary.csv", index=False)
        print("\nwrote outputs/tables/cv_summary.csv")


if __name__ == "__main__":
    main()
