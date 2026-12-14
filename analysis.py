"""Paper analysis across all evaluated runs (source audit, deferral, paired ablation, mean +/- SD).

    python analysis.py                  # reads outputs/*_s*/predictions_{val,test}.csv
    python analysis.py --boot 500       # faster, fewer bootstrap resamples

Run evaluate.py on every run first. Writes into outputs/tables/:
    per_run.csv        one row per run (variant, seed): grading, source-stratified, deferral, lesion-only
    by_variant.csv     mean +/- SD over seeds per variant
    paired.csv         paired bootstrap differences between variants on the same seed
    latex_tables.tex   Table 6 (ablation) and Table 5 (deferral) as LaTeX, ready to paste
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

LESIONS = ["MA", "HE", "EX", "SE", "IRMA", "NV"]
RF = 2           # referable DR = grade >= 2
SEVERE = 3       # severe DR = grade >= 3
ORDER = ["A", "B", "C", "D"]


def ordered(keys):
    """A, B, C, D first, then tagged experiments (C_cn, C_bal, ...) alphabetically."""
    keys = set(keys)
    return [k for k in ORDER if k in keys] + sorted(keys - set(ORDER))


# ----------------------------------------------------------------------------- helpers
def load(path):
    d = pd.read_csv(path, dtype={"id": str})
    d["src"] = d["id"].str.rsplit("_", n=1).str[-1]
    pcols = [c for c in d.columns if re.fullmatch(r"p\d", c)]
    d["p_ref"] = d[[c for c in pcols if int(c[1:]) >= RF]].sum(axis=1)
    d["u_ref"] = 1 - (2 * d["p_ref"] - 1).abs()          # recomputed so older CSVs work too
    d["ref_err"] = ((d["pred"] >= RF) != (d["y"] >= RF)).astype(float)
    return d


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic") if len(np.unique(y)) > 1 else np.nan


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan


def aurc(score, err):
    o = np.argsort(np.asarray(score), kind="stable")
    e = np.asarray(err)[o]
    return float((np.cumsum(e) / np.arange(1, len(e) + 1)).mean())


def risk_at(score, err, cov):
    o = np.argsort(np.asarray(score), kind="stable")
    k = max(1, int(round(cov * len(o))))
    return float(np.asarray(err)[o][:k].mean())


def ci(vals):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def boot(fn, n, B, rng):
    return [fn(rng.integers(0, n, n)) for _ in range(B)]


# ----------------------------------------------------------------------------- one run
def analyse_run(val, test, B, rng):
    r = {}
    y, p = test["y"].values, test["pred"].values
    r["n_test"] = len(test)
    r["qwk"] = qwk(y, p)
    r["qwk_lo"], r["qwk_hi"] = ci(boot(lambda i: qwk(y[i], p[i]), len(y), B, rng))
    r["acc"] = float((y == p).mean())
    r["off1"] = float((np.abs(y - p) <= 1).mean())
    r["macro_f1"] = f1_score(y, p, average="macro")
    r["ref_auc"] = auc(y >= RF, test["p_ref"])
    r["exact"] = int((y == p).sum())
    r["err_off1"] = int((np.abs(y - p) == 1).sum())
    r["err_off2plus"] = int((np.abs(y - p) >= 2).sum())
    r["under_graded"] = int((p < y).sum())
    r["over_graded"] = int((p > y).sum())
    g0 = y == 0
    r["grade0_correct"] = int((p[g0] == 0).sum()); r["grade0_n"] = int(g0.sum())

    # source-stratified
    one = test[test["src"] == "1"]
    y1, p1 = one["y"].values, one["pred"].values
    r["n_src1"] = len(one)
    r["qwk_src1"] = qwk(y1, p1)
    r["qwk_src1_lo"], r["qwk_src1_hi"] = ci(boot(lambda i: qwk(y1[i], p1[i]), len(y1), B, rng))
    r["acc_src1"] = float((y1 == p1).mean()) if len(one) else np.nan
    r["ref_auc_src1"] = auc(y1 >= RF, one["p_ref"])
    for name, d in (("val", val), ("test", test)):
        sev = d[d["y"] >= SEVERE]
        a, b = sev[sev["src"] != "1"], sev[sev["src"] == "1"]
        ka, kb = int((a["pred"] >= SEVERE).sum()), int((b["pred"] >= SEVERE).sum())
        r[f"{name}_severe_found_src23"], r[f"{name}_severe_n_src23"] = ka, len(a)
        r[f"{name}_severe_found_src1"], r[f"{name}_severe_n_src1"] = kb, len(b)
        if len(a) and len(b):
            r[f"{name}_severe_fisher_p"] = fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]
    nonsev1 = one[one["y"] < SEVERE]
    r["src1_nonsevere_overgraded"] = int((nonsev1["pred"] >= SEVERE).sum())

    # deferral of referral errors
    err = test["ref_err"].values
    r["ref_errors"] = int(err.sum())
    scores = {"msp": "u_msp", "entropy": "u_entropy", "mi": "u_mi", "refb": "u_ref"}
    if "u_incons" in test:
        scores["incons"] = "u_incons"
    for k, c in scores.items():
        r[f"aurc_{k}"] = aurc(test[c], err)
        r[f"risk80_{k}"] = risk_at(test[c], err, 0.8)
        r[f"risk90_{k}"] = risk_at(test[c], err, 0.9)
    ent, refb = test["u_entropy"].values, test["u_ref"].values
    dd = boot(lambda i: aurc(refb[i], err[i]) - aurc(ent[i], err[i]), len(err), B, rng)
    r["d_aurc_refb_vs_entropy"] = r["aurc_refb"] - r["aurc_entropy"]
    r["d_aurc_lo"], r["d_aurc_hi"] = ci(dd)

    # lesion-only referral model (variants with segmentation)
    acols = [f"area_{l}" for l in LESIONS]
    if all(c in test for c in acols):
        X = lambda d: np.log(d[acols].values + 1e-5)
        lr = LogisticRegression(C=0.5, max_iter=2000).fit(X(val), (val["y"] >= RF).astype(int))
        s = lr.predict_proba(X(test))[:, 1]
        r["lesion_lr_ref_auc"] = auc(y >= RF, s)
        m1 = (test["src"] == "1").values
        r["lesion_lr_ref_auc_src1"] = auc(y[m1] >= RF, s[m1])
        for l, w in zip(LESIONS, lr.coef_[0]):
            r[f"lesion_lr_coef_{l}"] = float(w)
    return r


def from_results_json(path):
    if not path.exists():
        return {}
    j = json.load(open(path))
    t = j.get("test", {})
    out = {"temperature": j.get("temperature")}
    g = t.get("grading", {})
    for k in ("ece", "brier", "ref_sens@spec90"):
        if k in g:
            out[k] = g[k]["value"]
    seg = t.get("segmentation")
    if seg:
        for l, v in seg.items():
            out[f"dice_{l}"] = v["dice"]
        vals = [v["dice"] for v in seg.values() if v["dice"] is not None]
        out["dice_mean"] = float(np.mean(vals)) if vals else np.nan
    return out


# ----------------------------------------------------------------------------- paired comparison
def paired(ta, tb, B, rng):
    a = ta.set_index("id"); b = tb.set_index("id").loc[a.index]
    assert (a["y"].values == b["y"].values).all(), "runs use different test sets"
    y, pa, pb = a["y"].values, a["pred"].values, b["pred"].values
    one = np.where(a["src"].values == "1")[0]
    out = {"d_qwk": qwk(y, pb) - qwk(y, pa),
           "d_qwk_src1": qwk(y[one], pb[one]) - qwk(y[one], pa[one]),
           "d_ref_auc": auc(y >= RF, b["p_ref"]) - auc(y >= RF, a["p_ref"])}
    n = len(y)
    dq = boot(lambda i: qwk(y[i], pb[i]) - qwk(y[i], pa[i]), n, B, rng)
    dq1 = [qwk(y[j], pb[j]) - qwk(y[j], pa[j]) for j in (rng.choice(one, len(one)) for _ in range(B))]
    pra, prb = a["p_ref"].values, b["p_ref"].values
    da = boot(lambda i: auc(y[i] >= RF, prb[i]) - auc(y[i] >= RF, pra[i]), n, B, rng)
    for k, v in (("d_qwk", dq), ("d_qwk_src1", dq1), ("d_ref_auc", da)):
        out[k + "_lo"], out[k + "_hi"] = ci(v)
        out[k + "_p_gt0"] = float(np.nanmean(np.asarray(v) > 0))
    return out


# ----------------------------------------------------------------------------- LaTeX
def ms(series, nd=3):
    v = pd.to_numeric(series, errors="coerce").dropna()
    if v.empty:
        return "--"
    return f"{v.mean():.{nd}f}" if len(v) == 1 else f"{v.mean():.{nd}f} $\\pm$ {v.std(ddof=1):.{nd}f}"


def latex(per_run):
    names = {"A": "A: grading only", "B": "B: + segmentation", "C": "C: + evidence, CORN (CLOEN)",
             "D": "D: C + consistency loss", "C_cn": "CLOEN, colour-normalised", "C_bal": "CLOEN, balanced sampling"}
    seeds = sorted(per_run["seed"].unique())
    L = [f"% generated by analysis.py from {len(per_run)} runs; seeds: {', '.join(map(str, seeds))}",
         "\\begin{table*}[t]\\centering",
         "\\caption{Ablation on the FGADR test set, mean $\\pm$ SD over seeds. Severe DR found in \\texttt{\\_1} "
         "is pooled over seeds. Temperature is fitted on validation.}",
         "\\label{tab:ablation}", "\\resizebox{\\linewidth}{!}{%",
         "\\begin{tabular}{lcccccccc}\\toprule",
         "Variant & Seeds & Test QWK & QWK in \\texttt{\\_1} & Severe found in \\texttt{\\_1} & Grade 0 correct "
         "& Temperature $T$ & Brier & Ref.\\ AUC \\\\\\midrule"]
    for v in ordered(per_run["variant"]):
        g = per_run[per_run["variant"] == v]
        sev = f"{int(g['test_severe_found_src1'].sum())}/{int(g['test_severe_n_src1'].sum())}"
        g0 = f"{int(g['grade0_correct'].sum())}/{int(g['grade0_n'].sum())}"
        L.append(f"{names.get(v, v).replace('_', ' ')} & {len(g)} & {ms(g['qwk'])} & {ms(g['qwk_src1'])} & {sev} & {g0} & "
                 f"{ms(g.get('temperature', pd.Series(dtype=float)), 2)} & {ms(g.get('brier', pd.Series(dtype=float)))} & "
                 f"{ms(g['ref_auc'])} \\\\")
    L += ["\\bottomrule\\end{tabular}}", "\\end{table*}", "",
          "\\begin{table}[t]\\centering",
          "\\caption{Deferral of referral errors (AURC, lower is better), mean $\\pm$ SD over seeds.}",
          "\\label{tab:deferral}", "\\resizebox{\\linewidth}{!}{%",
          "\\begin{tabular}{lcccc}\\toprule",
          "Variant & MSP & Entropy & Referral boundary & $\\Delta$ (boundary $-$ entropy) \\\\\\midrule"]
    for v in ordered(per_run["variant"]):
        g = per_run[per_run["variant"] == v]
        L.append(f"{names.get(v, v).replace('_', ' ')} & {ms(g['aurc_msp'], 4)} & {ms(g['aurc_entropy'], 4)} & {ms(g['aurc_refb'], 4)} & "
                 f"{ms(g['d_aurc_refb_vs_entropy'], 4)} \\\\")
    L += ["\\bottomrule\\end{tabular}}", "\\end{table}"]
    return "\n".join(L)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out_dir)
    tab = out / "tables"; tab.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    runs = {}
    for d in sorted(out.glob("*_s*")):
        m = re.fullmatch(r"([A-F])_s(\d+)(_[A-Za-z0-9]+)?", d.name)
        if m and re.search(r"cv\d+$", m[3] or ""):
            continue                                         # CV folds are pooled by cv_summary.py
        if m and (d / "predictions_test.csv").exists() and (d / "predictions_val.csv").exists():
            runs[(m[1] + (m[3] or ""), int(m[2]))] = d      # e.g. ("C_cn", 42) for outputs/C_s42_cn
    if not runs:
        raise SystemExit(f"no evaluated runs in {out} (run evaluate.py first)")
    print(f"found {len(runs)} evaluated runs: " + ", ".join(f"{v}_s{s}" for v, s in runs))

    tests, rows = {}, []
    for (v, s), d in runs.items():
        val, test = load(d / "predictions_val.csv"), load(d / "predictions_test.csv")
        tests[(v, s)] = test
        r = {"variant": v, "seed": s, **analyse_run(val, test, args.boot, rng), **from_results_json(d / "results.json")}
        rows.append(r)
        print(f"  {v}_s{s}: QWK {r['qwk']:.3f} | QWK _1 {r['qwk_src1']:.3f} | severe _1 "
              f"{r['test_severe_found_src1']}/{r['test_severe_n_src1']} | AURC entropy {r['aurc_entropy']:.4f} "
              f"-> boundary {r['aurc_refb']:.4f}")
    per_run = pd.DataFrame(rows).sort_values(["variant", "seed"])
    per_run.to_csv(tab / "per_run.csv", index=False)

    num = per_run.drop(columns=["seed"]).groupby("variant")
    agg = num.mean(numeric_only=True).add_suffix("_mean").join(num.std(numeric_only=True, ddof=1).add_suffix("_sd"))
    agg.insert(0, "n_seeds", per_run.groupby("variant").size())
    agg.to_csv(tab / "by_variant.csv")

    prs = []
    for s in sorted({s for _, s in runs}):
        have = [v for v in ordered(v for v, _ in tests) if (v, s) in tests]
        for a, b in itertools.combinations(have, 2):
            prs.append({"seed": s, "comparison": f"{b} - {a}", **paired(tests[(a, s)], tests[(b, s)], args.boot, rng)})
    if prs:
        pr = pd.DataFrame(prs)
        pr.to_csv(tab / "paired.csv", index=False)
        print("\nPaired differences (mean over seeds):")
        print(pr.groupby("comparison")[["d_qwk", "d_qwk_src1", "d_ref_auc"]].agg(["mean", "count"]).round(3).to_string())

    (tab / "latex_tables.tex").write_text(latex(per_run))
    show = ["n_seeds", "qwk_mean", "qwk_sd", "qwk_src1_mean", "ref_auc_mean", "aurc_entropy_mean", "aurc_refb_mean"]
    print("\nBy variant:\n" + agg[[c for c in show if c in agg]].round(4).to_string())
    print(f"\nwrote {tab / 'per_run.csv'}, by_variant.csv, paired.csv, latex_tables.tex")


if __name__ == "__main__":
    main()
