"""Summary of the DDR planted-cue experiment (all seeds found). Writes outputs/tables/ddr_sim.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

CONDS = [("no cue, all images", "_dsimN"), ("cue, all images", "_dsimC"),
         ("cue, share 0% (short training)", "_dsimS0_"), ("cue, share 0%", "_dsimL0_"), ("cue, share 50%", "_dsimL50_"),
         ("cue, share 100% (A only)", "_dsimL100_")]
SEEDS = (42, 7, 2026)


def load(seed, tag):
    fs = [Path(f"outputs/A_s{seed}{tag}{k}/predictions_test.csv") for k in range(5)]
    if not all(f.exists() for f in fs):
        return None
    return pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id").set_index("id")


rows = []
for name, tag in CONDS:
    for seed in SEEDS:
        d = load(seed, tag)
        if d is None:
            continue
        P = d[[f"p{i}" for i in range(5)]].values
        call = P[:, 3:].sum(1) > 0.5; A = d.index.str.endswith("_1"); sev = (d.y >= 3).values
        r = dict(condition=name, seed=seed, sevA=int((call & A & sev).sum()), n_sevA=int((A & sev).sum()),
                 sevB=int((call & ~A & sev).sum()), n_sevB=int((~A & sev).sum()),
                 falseA=int((call & A & ~sev).sum()), n_nonsevA=int((A & ~sev).sum()),
                 qwk=cohen_kappa_score(d.y, P.argmax(1), weights="quadratic"))
        r["gap_pts"] = 100 * r["sevB"] / r["n_sevB"] - 100 * r["sevA"] / r["n_sevA"]
        rows.append(r)
        print(f"{name:30s} seed {seed:4d} | severe A {r['sevA']}/{r['n_sevA']} | severe B {r['sevB']}/{r['n_sevB']} | "
              f"non-severe A called severe {r['falseA']}/{r['n_nonsevA']} | gap {r['gap_pts']:.0f} pts | QWK {r['qwk']:.3f}")
# paired test, same seed: severe group A images recognised without vs with cue
for seed in SEEDS:
    n, c = load(seed, "_dsimN"), load(seed, "_dsimC")
    if n is None or c is None:
        continue
    m = n.index[(n.index.str.endswith("_1")) & (n.y >= 3)]
    a = n.loc[m, ["p3", "p4"]].sum(1) > 0.5; b = c.loc[m, ["p3", "p4"]].sum(1) > 0.5
    only_n, only_c = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_n, only_n + only_c).pvalue if only_n + only_c else 1.0
    print(f"seed {seed}: severe A recognised only without cue {only_n}, only with cue {only_c}, exact McNemar p={p:.3g}")
Path("outputs/tables").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv("outputs/tables/ddr_sim.csv", index=False)
