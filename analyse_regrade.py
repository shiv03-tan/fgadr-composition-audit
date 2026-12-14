"""Analyse the expert re-grading, the clinician lesion check and the duplicate verdicts (Sections 3.3-3.5),
and re-evaluate severe-DR sensitivity against expert grades (Section 6.1).

    python analyse_regrade.py

Reads   regrade/PRIVATE_key.csv, regrade/grading_form_{grader1,grader2,adjudicator}.xlsx,
        regrade/lesion_check_form.xlsx, outputs/tables/per_image.csv,
        outputs/{C,A}_s{seed}_gcv{r}{k}/predictions_test.csv   (grouped cross-validation, out-of-fold)
Writes  regrade/results/*.csv and regrade/results/regrade_log.txt   (numbers only: safe to send)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import cohen_kappa_score

R = Path("regrade"); OUT = R / "results"; OUT.mkdir(exist_ok=True)
SEEDS = {0: 42, 1: 7, 2: 2026}
EXT_HE = 0.006            # extensive haemorrhage in the masks: HE area above 0.6% of the image (as in Table 3)
PRESPEC_GAP = 0.20        # pre-registered: label noise "explains" the gap if, against expert grades, it falls below 20 points
B = 2000; rng = np.random.default_rng(0)
log = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)


def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    """Difference p1 - p2 with hybrid-score 95% CI (Newcombe 1998, method 10)."""
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def qwk(a, b):
    return cohen_kappa_score(a, b, weights="quadratic", labels=[0, 1, 2, 3, 4])


def qwk_ci(a, b):
    a, b = np.asarray(a), np.asarray(b); n = len(a)
    bs = [qwk(a[i], b[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    return qwk(a, b), *np.nanpercentile(bs, [2.5, 97.5])


def read_form(name, codecol="Code"):
    f = R / name
    if not f.exists(): return None
    d = pd.read_excel(f, sheet_name="form")
    return d.rename(columns={codecol: "code"})


key = pd.read_csv(R / "PRIVATE_key.csv", dtype={"id": str})

# ------------------------------------------------------------------ grades and consensus
forms = {}
for r in ("grader1", "grader2", "adjudicator"):
    f = read_form(f"grading_form_{r}.xlsx")
    if f is None:
        if r != "adjudicator": sys.exit(f"missing grading_form_{r}.xlsx")
        continue
    f["g"] = pd.to_numeric(f["ICDR grade (0-4)"], errors="coerce")
    f.loc[f["Gradable (Y/N)"].astype(str).str.upper().str.startswith("N"), "g"] = np.nan
    forms[r] = f.set_index("code")["g"]
key["g1"] = key.code.map(forms["grader1"]); key["g2"] = key.code.map(forms["grader2"])
key["adj"] = key.code.map(forms["adjudicator"]) if "adjudicator" in forms else np.nan
both = key.g1.notna() & key.g2.notna()
key["consensus"] = np.where(both & (key.g1 == key.g2), key.g1, key.adj)
need_adj = both & (key.g1 != key.g2) & key.adj.isna()
say(f"images {len(key)}; ungradable by grader1 {key.g1.isna().sum()}, grader2 {key.g2.isna().sum()}")
say(f"graders disagree on {int((both & (key.g1 != key.g2)).sum())} images; awaiting adjudication: {int(need_adj.sum())}")

say("\n== 1. Inter-rater agreement (grader1 vs grader2, quadratic weighted kappa, 95% bootstrap CI)")
rows = []
for name, m in [("all images", both), ("severe _1", both & (key.role == "severe_1")),
                ("severe _2/_3", both & (key.role == "severe_23"))]:
    k, lo, hi = qwk_ci(key.g1[m].astype(int), key.g2[m].astype(int))
    ex = (key.g1[m] == key.g2[m]).mean()
    say(f"{name:14s} n={m.sum():3d}  QWK {k:.2f} ({lo:.2f}-{hi:.2f})  exact agreement {ex:.0%}")
    rows.append(dict(subset=name, n=int(m.sum()), qwk=k, lo=lo, hi=hi, exact=ex))
for r in ("g1", "g2"):
    m = key[r].notna()
    say(f"{r} vs original FGADR grade (all images): QWK {qwk(key.orig_grade[m], key[r][m].astype(int)):.2f}")
pd.DataFrame(rows).to_csv(OUT / "interrater.csv", index=False)

say("\n== 2. Primary outcome: severe images graded below 3 by the experts (consensus)")
prim = []
for ref in ("consensus", "g1", "g2"):
    c = {}
    for role in ("severe_1", "severe_23"):
        s = key[(key.role == role) & key[ref].notna()]
        c[role] = (int((s[ref] < 3).sum()), len(s))
    (k1, n1), (k2, n2) = c["severe_1"], c["severe_23"]
    if min(n1, n2) == 0: continue
    p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
    d, lo, hi = newcombe(k1, n1, k2, n2)
    tag = "PRIMARY" if ref == "consensus" else "sensitivity analysis"
    say(f"[{tag}] {ref:9s}: severe _1 {k1}/{n1} ({k1/n1:.0%}, CI {wilson(k1,n1)[0]:.0%}-{wilson(k1,n1)[1]:.0%}); "
        f"severe _2/_3 {k2}/{n2} ({k2/n2:.0%}, CI {wilson(k2,n2)[0]:.0%}-{wilson(k2,n2)[1]:.0%}); "
        f"difference {d*100:.0f} points (95% CI {lo*100:.0f} to {hi*100:.0f}); Fisher p={p:.2g}")
    prim.append(dict(reference=ref, k_sev1=k1, n_sev1=n1, k_sev23=k2, n_sev23=n2, diff=d, lo=lo, hi=hi, fisher_p=p))
pd.DataFrame(prim).to_csv(OUT / "primary.csv", index=False)

say("\n== 3. Original vs expert (consensus) grade, by group")
for role in ("severe_1", "severe_23", "filler", "duplicate"):
    s = key[(key.role == role) & key.consensus.notna()]
    if len(s) == 0: continue
    changed = (s.consensus != s.orig_grade).mean()
    ct = pd.crosstab(s.orig_grade.rename("original"), s.consensus.astype(int).rename("expert"))
    say(f"{role}: n={len(s)}, grade changed in {changed:.0%}\n{ct.to_string()}")
    ct.to_csv(OUT / f"confusion_{role}.csv")

say("\n== 4. Duplicate pairs: expert verdicts and intra-image consistency")
dup = pd.read_csv("outputs/tables/duplicates_checked.csv", dtype={"a": str, "b": str})
dup = dup[dup.pixel_corr >= 0.94].copy()
k = key.set_index("id")
for c in ("g1", "g2", "consensus"):
    dup[f"{c}_a"] = dup.a.map(k[c]); dup[f"{c}_b"] = dup.b.map(k[c])
dup.to_csv(OUT / "duplicate_verdicts.csv", index=False)
for c in ("g1", "g2"):
    m = dup[f"{c}_a"].notna() & dup[f"{c}_b"].notna()
    same = (dup[f"{c}_a"][m] == dup[f"{c}_b"][m]).sum()
    say(f"{c}: same grade for both copies in {same}/{m.sum()} pairs; "
        f"QWK between copies {qwk(dup[f'{c}_a'][m].astype(int), dup[f'{c}_b'][m].astype(int)):.2f}")
for _, r in dup[dup.grade_a != dup.grade_b].iterrows():
    say(f"conflicting pair {r.a} (FGADR {r.grade_a}) / {r.b} (FGADR {r.grade_b}): "
        f"grader1 {r.g1_a}/{r.g1_b}, grader2 {r.g2_a}/{r.g2_b}, consensus {r.consensus_a}/{r.consensus_b}")

say("\n== 5. Clinician lesion check vs FGADR masks")
lf = read_form("lesion_check_form.xlsx")
if lf is not None:
    lf = lf.rename(columns={"code": "lesion_code"}).merge(key[["lesion_code", "id", "group", "orig_grade"]], on="lesion_code")
    pi = pd.read_csv("outputs/tables/per_image.csv", dtype={"id": str}).set_index("id")
    mask = {"IRMA visible": pi.IRMA_present, "NV visible (NVD or NVE)": pi.NV_present,
            "Extensive haemorrhage": (pi.HE_area > EXT_HE).astype(int)}
    rows = []
    for col, mk in mask.items():
        for grp in ("_1", "_2/_3"):
            s = lf[(lf.group == grp) & lf[col].astype(str).str.upper().isin(["Y", "N"])]
            cl = (s[col].astype(str).str.upper() == "Y").astype(int).values
            ms = s.id.map(mk).fillna(0).astype(int).values
            kap = cohen_kappa_score(cl, ms) if len(set(cl)) > 1 or len(set(ms)) > 1 else np.nan
            row = dict(finding=col, group=grp, n=len(s), clinician_yes=int(cl.sum()), mask_yes=int(ms.sum()),
                       both=int((cl & ms).sum()), clin_only=int((cl & (1 - ms)).sum()),
                       mask_only=int(((1 - cl) & ms).sum()), agreement=(cl == ms).mean(), kappa=kap)
            rows.append(row)
            say(f"{col:26s} {grp:6s} n={row['n']:2d}  clinician yes {row['clinician_yes']:2d}, mask yes {row['mask_yes']:2d}, "
                f"both {row['both']:2d}, clinician only {row['clin_only']:2d}, mask only {row['mask_only']:2d}; "
                f"agreement {row['agreement']:.0%}, kappa {kap:.2f}")
    pd.DataFrame(rows).to_csv(OUT / "lesion_check.csv", index=False)
    say("Reading: if clinicians see IRMA/NV in severe _2/_3 images whose masks lack them ('clinician only'),")
    say("the coverage difference in Table 3 reflects annotation practice; if not, it reflects disease presentation.")
else:
    say("lesion_check_form.xlsx not found: skipped")

say("\n== 6. Re-evaluation of severe-DR sensitivity against expert grades (Section 6.1)")
conf = key[key.consensus.notna() & key.role.isin(["severe_1", "severe_23"])].set_index("id")
rows = []
for r, seed in SEEDS.items():
    for v in ("C", "A"):
        fs = [Path(f"outputs/{v}_s{seed}_gcv{r}{k}/predictions_test.csv") for k in range(5)]
        if not all(f.exists() for f in fs):
            say(f"repeat {r} model {v}: predictions not found, skipped"); continue
        d = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id").set_index("id")
        d["called_sev"] = d[["p3", "p4"]].sum(axis=1) > 0.5
        out = dict(repeat=r, model=v)
        for lab, role in (("1", "severe_1"), ("23", "severe_23")):
            s = conf[conf.role == role]
            orig = d.loc[s.index, "called_sev"]
            exp = d.loc[s.index[s.consensus >= 3], "called_sev"]
            out[f"orig_k{lab}"], out[f"orig_n{lab}"] = int(orig.sum()), len(orig)
            out[f"exp_k{lab}"], out[f"exp_n{lab}"] = int(exp.sum()), len(exp)
        g0, lo0, hi0 = newcombe(out["orig_k23"], out["orig_n23"], out["orig_k1"], out["orig_n1"])
        g1, lo1, hi1 = newcombe(out["exp_k23"], out["exp_n23"], out["exp_k1"], out["exp_n1"])
        out.update(gap_orig=g0, gap_orig_lo=lo0, gap_orig_hi=hi0, gap_expert=g1, gap_expert_lo=lo1, gap_expert_hi=hi1)
        rows.append(out)
        say(f"repeat {r} {v}: original labels {out['orig_k1']}/{out['orig_n1']} vs {out['orig_k23']}/{out['orig_n23']} "
            f"(gap {g0*100:.0f}, CI {lo0*100:.0f}-{hi0*100:.0f}); expert-confirmed severe {out['exp_k1']}/{out['exp_n1']} vs "
            f"{out['exp_k23']}/{out['exp_n23']} (gap {g1*100:.0f}, CI {lo1*100:.0f}-{hi1*100:.0f})")
if rows:
    rr = pd.DataFrame(rows); rr.to_csv(OUT / "reeval.csv", index=False)
    verdict = ("gap below the pre-registered 20 points in every run: label noise explains most of the gap"
               if (rr.gap_expert < PRESPEC_GAP).all() else
               "gap at or above 20 points in every run: the models fail on severe _1 beyond label noise"
               if (rr.gap_expert >= PRESPEC_GAP).all() else "mixed across runs: report each run")
    say("Pre-registered decision:", verdict)

(OUT / "regrade_log.txt").write_text("\n".join(log))
print(f"\nwrote {OUT}/ (numbers only: safe to send regrade_log.txt and the csv files)")
