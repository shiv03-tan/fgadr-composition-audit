"""Evaluation sensitivity analysis: exclude BOTH copies of every pixel-identical pair (journal revision).

    python dedup_eval.py
Uses the existing seed-42 cross-validation predictions (C, A, C_gg) and
outputs/tables/duplicates_checked.csv. Writes outputs/tables/dedup_eval.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

CV = {"C": "C_s42_cv{k}", "A": "A_s42_cv{k}", "C_gg": "C_s42_ggcv{k}"}


def load(pat):
    d = pd.concat([pd.read_csv(Path("outputs") / pat.format(k=k) / "predictions_test.csv", dtype={"id": str})
                   for k in range(5)], ignore_index=True)
    d["p_sev"] = d[["p3", "p4"]].sum(1)
    d["g1"] = d["id"].str.endswith("_1")
    return d


def summ(d):
    sev = d["y"] >= 3
    g1 = d[d["g1"]]
    s1 = sev & d["g1"]; s23 = sev & ~d["g1"]
    return {"n": len(d), "qwk": cohen_kappa_score(d["y"], d["pred"], weights="quadratic"),
            "qwk_1": cohen_kappa_score(g1["y"], g1["pred"], weights="quadratic"),
            "sev1": f"{int((d.loc[s1, 'p_sev'] > 0.5).sum())}/{int(s1.sum())}",
            "sev23": f"{int((d.loc[s23, 'p_sev'] > 0.5).sum())}/{int(s23.sum())}"}


def main():
    dup = pd.read_csv("outputs/tables/duplicates_checked.csv", dtype={"a": str, "b": str})
    ident = dup[dup["mean_abs_pixel_diff"] < 3]
    drop = set(ident["a"]) | set(ident["b"])
    print(f"{len(ident)} identical pairs -> excluding {len(drop)} images from evaluation")
    rows, data = [], {}
    for v, pat in CV.items():
        d = load(pat); data[v] = d
        a, b = summ(d), summ(d[~d["id"].isin(drop)])
        rows.append({"variant": v, **{f"all_{k}": x for k, x in a.items()}, **{f"dedup_{k}": x for k, x in b.items()}})
        print(f"{v}: all {a['n']} images QWK {a['qwk']:.3f} (_1 {a['qwk_1']:.3f}), severe _1 {a['sev1']}, _2/_3 {a['sev23']}"
              f"  |  without duplicates {b['n']} images QWK {b['qwk']:.3f} (_1 {b['qwk_1']:.3f}), severe _1 {b['sev1']}, "
              f"_2/_3 {b['sev23']}")
    # paired C vs A on de-duplicated severe _1 images
    c, a = data["C"].set_index("id"), data["A"].set_index("id")
    ids = [i for i in c.index if i.endswith("_1") and c.loc[i, "y"] >= 3 and i not in drop]
    cc, aa = c.loc[ids, "p_sev"] > 0.5, a.loc[ids, "p_sev"] > 0.5
    n10, n01 = int((cc & ~aa).sum()), int((~cc & aa).sum())
    print(f"McNemar C vs A without duplicates ({len(ids)} severe _1): {int(cc.sum())} vs {int(aa.sum())}, "
          f"p = {binomtest(n01, n01 + n10).pvalue:.3f}")
    pd.DataFrame(rows).to_csv("outputs/tables/dedup_eval.csv", index=False)


if __name__ == "__main__":
    main()
