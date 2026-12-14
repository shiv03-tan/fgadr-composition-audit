"""Score-level analysis of the 5-fold CV predictions (journal revision).

Answers: do severe _1 images get systematically lower severe-DR scores, or are they hard to
separate from non-severe _1 images? Also checks the decision rules, per-seed fixed-split
counts and near-duplicate images across folds.

    python cv_scores.py
Reads  outputs/<run>/predictions_test.csv and predictions_val.csv, splits/cv/fold*.csv,
       splits/fgadr_split.csv, cache/640/FGADR_*.npz
Writes outputs/tables/cv_scores.csv, cv_threshold.csv, rule_agreement.csv,
       fixed_split_per_seed.csv, duplicates.csv and outputs/figures/fig_psev.pdf/.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

OUT, TAB, FIG = Path("outputs"), Path("outputs/tables"), Path("outputs/figures")
CV = {"C": "C_s42_cv{k}", "A": "A_s42_cv{k}", "C_gg": "C_s42_ggcv{k}"}
FIXED = ["A", "B", "C", "D", "E", "F"]
FIXED_TAGS = ["_r50", "_vit", "_rf", "_rfsty", "_cn", "_bal", "_adv", "_gg", "_dro", "_dro2", "_sty",
              "_mdata", "_multi"]
SEEDS = [42, 7, 2026]
RNG = np.random.default_rng(0)


def pcols(d):
    return [c for c in d.columns if c.startswith("p") and c[1:].isdigit()]


def add_scores(d):
    P = d[pcols(d)].values
    d["p_sev"], d["p_ref"] = P[:, 3:].sum(1), P[:, 2:].sum(1)
    d["argmax"] = P.argmax(1)
    d["g1"] = d["id"].astype(str).str.endswith("_1")
    return d


def boot_ci(y, s, fn, B=2000):
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(B):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def load_cv(pattern, split):
    parts = []
    for k in range(5):
        f = OUT / pattern.format(k=k) / f"predictions_{split}.csv"
        if not f.exists():
            return None
        d = pd.read_csv(f, dtype={"id": str}); d["fold"] = k
        parts.append(d)
    return add_scores(pd.concat(parts, ignore_index=True))


def cv_analysis():
    rows, thr_rows, agree_rows, plot = [], [], [], {}
    for v, pat in CV.items():
        d = load_cv(pat, "test")
        if d is None:
            print(f"[skip] {v}: CV predictions missing")
            continue
        sev = d["y"] >= 3
        g1 = d[d["g1"]]
        y1, s1 = (g1["y"] >= 3).astype(int), g1["p_sev"]
        auc, ap = roc_auc_score(y1, s1), average_precision_score(y1, s1)
        auc_ci, ap_ci = boot_ci(y1, s1, roc_auc_score), boot_ci(y1, s1, average_precision_score)
        r = {"variant": v, "auroc_sev_vs_nonsev_1": auc, "auroc_lo": auc_ci[0], "auroc_hi": auc_ci[1],
             "ap_sev_vs_nonsev_1": ap, "ap_lo": ap_ci[0], "ap_hi": ap_ci[1], "prevalence_sev_1": y1.mean()}
        for name, m in (("1", d["g1"]), ("23", ~d["g1"])):
            for gr in range(5):
                x = d.loc[m & (d["y"] == gr), "p_sev"]
                if len(x):
                    r[f"median_psev_g{gr}_{name}"] = x.median()
                    r[f"iqr_psev_g{gr}_{name}"] = f"{x.quantile(.25):.3f}-{x.quantile(.75):.3f}"
        a, b = d.loc[sev & d["g1"], "p_sev"], d.loc[sev & ~d["g1"], "p_sev"]
        r["mwu_p_severe_1_vs_23"] = mannwhitneyu(a, b).pvalue
        # severe _1 vs grade-2 _1: are severe _1 images scored like grade-2 images?
        c = d.loc[d["g1"] & (d["y"] == 2), "p_sev"]
        r["auroc_sev1_vs_grade2_1"] = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(c))], np.r_[a, c])
        rows.append(r)
        plot[v] = d
        print(f"\n== {v}: within _1 severe vs non-severe AUROC {auc:.3f} [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}], "
              f"AP {ap:.3f} [{ap_ci[0]:.3f}, {ap_ci[1]:.3f}] (prevalence {y1.mean():.3f})")
        print(f"   median P(Y>=3): severe _1 {a.median():.3f}, severe _2/_3 {b.median():.3f}, grade-2 _1 "
              f"{c.median():.3f}; severe _1 vs grade-2 _1 AUROC {r['auroc_sev1_vs_grade2_1']:.3f}")

        # decision-rule agreement
        for name, m in (("severe_1", sev & d["g1"]), ("all", pd.Series(True, index=d.index))):
            x = d[m]
            agree_rows.append({"variant": v, "subset": name, "n": len(x),
                               "psev_gt_05": int((x["p_sev"] > 0.5).sum()),
                               "pred_ge3": int((x["pred"] >= 3).sum()),
                               "argmax_ge3": int((x["argmax"] >= 3).sum()),
                               "disagree_psev_vs_pred": int(((x["p_sev"] > 0.5) != (x["pred"] >= 3)).sum()),
                               "pref_gt_05": int((x["p_ref"] > 0.5).sum()),
                               "pred_ge2": int((x["pred"] >= 2).sum()),
                               "disagree_pref_vs_pred": int(((x["p_ref"] > 0.5) != (x["pred"] >= 2)).sum())})

        # threshold chosen on each fold's validation images (Youden J, all groups), applied to its test fold
        dv = load_cv(pat, "val")
        if dv is not None:
            found1 = n1 = found23 = n23 = fp1 = nn1 = 0
            ths = []
            for k in range(5):
                va, te = dv[dv["fold"] == k], d[d["fold"] == k]
                fpr, tpr, th = roc_curve(va["y"] >= 3, va["p_sev"])
                t = float(th[np.argmax(tpr - fpr)]); ths.append(t)
                s1 = te["g1"] & (te["y"] >= 3); s23 = ~te["g1"] & (te["y"] >= 3); ns1 = te["g1"] & (te["y"] < 3)
                found1 += int((te.loc[s1, "p_sev"] >= t).sum()); n1 += int(s1.sum())
                found23 += int((te.loc[s23, "p_sev"] >= t).sum()); n23 += int(s23.sum())
                fp1 += int((te.loc[ns1, "p_sev"] >= t).sum()); nn1 += int(ns1.sum())
            thr_rows.append({"variant": v, "thresholds": " ".join(f"{t:.3f}" for t in ths),
                             "severe_found_1": f"{found1}/{n1}", "severe_found_23": f"{found23}/{n23}",
                             "nonsevere_1_called_severe": f"{fp1}/{nn1}"})
            print(f"   validation-chosen thresholds {thr_rows[-1]['thresholds']}: severe _1 {found1}/{n1}, "
                  f"_2/_3 {found23}/{n23}, non-severe _1 called severe {fp1}/{nn1}")
    if rows:
        pd.DataFrame(rows).to_csv(TAB / "cv_scores.csv", index=False)
        pd.DataFrame(agree_rows).to_csv(TAB / "rule_agreement.csv", index=False)
        print(pd.DataFrame(agree_rows).to_string(index=False))
    if thr_rows:
        pd.DataFrame(thr_rows).to_csv(TAB / "cv_threshold.csv", index=False)
    return plot


def figure(plot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vs = [v for v in ("C", "A") if v in plot]
    if not vs:
        return
    names = {"C": "CLOEN", "A": "Grading only"}
    col = {"1": "#2a6fbb", "23": "#d9822b"}
    fig, axes = plt.subplots(1, len(vs), figsize=(3.6 * len(vs), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, v in zip(axes, vs):
        d = plot[v]
        pos = []
        for gr in range(5):
            for name, m, off in (("1", d["g1"], -0.18), ("23", ~d["g1"], 0.18)):
                x = d.loc[m & (d["y"] == gr), "p_sev"].values
                if not len(x):
                    continue
                p = gr + off
                ax.boxplot(x, positions=[p], widths=0.3, showfliers=False,
                           medianprops=dict(color="black", lw=1), boxprops=dict(color=col[name]),
                           whiskerprops=dict(color=col[name]), capprops=dict(color=col[name]))
                jit = RNG.uniform(-0.1, 0.1, len(x))
                ax.scatter(p + jit, x, s=4, color=col[name], alpha=0.5, lw=0)
                pos.append(p)
        ax.axhline(0.5, color="grey", lw=0.6, ls="--")
        ax.set_xticks(range(5)); ax.set_xticklabels([str(g) for g in range(5)]); ax.set_xlim(-0.6, 4.6); ax.set_xlabel("True grade"); ax.set_title(names[v], fontsize=9)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel(r"$P(Y\geq3)$ (out-of-fold)")
    from matplotlib.lines import Line2D
    axes[-1].legend([Line2D([], [], color=col["1"], marker="o", ls=""), Line2D([], [], color=col["23"], marker="o", ls="")],
                    ["_1", "_2/_3"], fontsize=7, loc="upper left", frameon=False)
    plt.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG / "fig_psev.pdf"); plt.savefig(FIG / "fig_psev.png", dpi=300); plt.close()
    print(f"saved {FIG / 'fig_psev.pdf'}")


def fixed_split_per_seed():
    rows = []
    for v in FIXED:
        for tag in [""] + FIXED_TAGS:
            for s in SEEDS:
                f = OUT / f"{v}_s{s}{tag}" / "predictions_test.csv"
                if not f.exists():
                    continue
                d = add_scores(pd.read_csv(f, dtype={"id": str}))
                s1 = d["g1"] & (d["y"] >= 3); s23 = ~d["g1"] & (d["y"] >= 3)
                rows.append({"config": f"{v}{tag}", "seed": s,
                             "severe_found_1": int((d.loc[s1, "p_sev"] > 0.5).sum()), "severe_n_1": int(s1.sum()),
                             "severe_found_23": int((d.loc[s23, "p_sev"] > 0.5).sum()), "severe_n_23": int(s23.sum())})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(TAB / "fixed_split_per_seed.csv", index=False)
        wide = df.pivot_table(index="config", columns="seed", values="severe_found_1", aggfunc="first")
        print("\nFixed split, severe _1 found (of 15) per seed:\n" + wide.to_string())


def duplicates(max_dist=6):
    files = sorted(Path("cache/640").glob("FGADR_*.npz"))
    if not files:
        print("[skip] duplicates: cache/640 not found")
        return
    from PIL import Image
    ids, hashes = [], []
    for f in files:
        img = np.load(f)["img"]
        g = np.asarray(Image.fromarray(img).convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
        hashes.append((g[:, 1:] > g[:, :-1]).flatten())     # 256-bit difference hash
        ids.append(f.stem.replace("FGADR_", ""))
    H = np.array(hashes)
    i, j, dd, closest = [], [], {}, []
    for a in range(len(H) - 1):
        d = (H[a + 1:] != H[a]).sum(1)
        closest.append(int(d.min()))
        for b in np.where(d <= max_dist)[0]:
            i.append(a); j.append(a + 1 + b); dd[(a, a + 1 + b)] = int(d[b])
    fold = {}
    for k in range(5):
        f = Path(f"splits/cv/fold{k}.csv")
        if f.exists():
            t = pd.read_csv(f, dtype={"id": str})
            fold.update({x: k for x in t.loc[t["split"] == "test", "id"]})
    fixed = {}
    if Path("splits/fgadr_split.csv").exists():
        t = pd.read_csv("splits/fgadr_split.csv", dtype={"id": str})
        fixed = dict(zip(t["id"], t["split"]))
    rows = [{"a": ids[a], "b": ids[b], "hamming": dd[(a, b)],
             "same_group": ids[a].endswith("_1") == ids[b].endswith("_1"),
             "cv_fold_a": fold.get(ids[a]), "cv_fold_b": fold.get(ids[b]),
             "fixed_a": fixed.get(ids[a]), "fixed_b": fixed.get(ids[b])} for a, b in zip(i, j)]
    df = pd.DataFrame(rows, columns=["a", "b", "hamming", "same_group", "cv_fold_a", "cv_fold_b", "fixed_a", "fixed_b"])
    df.to_csv(TAB / "duplicates.csv", index=False)
    cross = int((df["cv_fold_a"] != df["cv_fold_b"]).sum()) if len(df) else 0
    print(f"\nNear-duplicate pairs (dHash distance <= {max_dist} of 256): {len(df)}; in different CV test folds: {cross}")
    print("Ten smallest nearest-neighbour distances:", sorted(closest)[:10])


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True)
    figure(cv_analysis())
    fixed_split_per_seed()
    duplicates()
    print("\nDone. Send me the outputs\\tables folder files listed at the top of this script and fig_psev.png")
