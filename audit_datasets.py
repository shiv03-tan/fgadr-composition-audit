"""Model-free audit of public DR grading datasets: label versus metadata, and duplicate images (CPU only).

    python audit_datasets.py --ddr "C:/Datasets/DDR/DDR-dataset" [--aptos PATH] [--idrid PATH]   (missing paths are read from config.yaml)

FGADR is read from config.yaml (paths.fgadr_root) and serves as a positive control: the audit should flag its suffix.
For each dataset and each field (filename suffix and prefix, official subset, image size, file type) it reports
the association with grade (Cramer's V, chi-square p) and with the severe label (grade 3-4), and every field level
of at least 20 images that contains only severe or only non-severe images while the dataset as a whole is mixed.
Duplicates: correlation of high-pass 64x64 thumbnails of the central fundus; r >= 0.98 (near-identical) and 0.90-0.98 (candidates),
with the number of pairs whose grades differ.
Writes outputs/audit/audit_log.txt, fields.csv, levels.csv, duplicates.csv.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).parent))
from data import build_aptos_records, build_ddr_grade_records, build_fgadr_records, build_idrid_grade_records  # noqa

OUT = Path("outputs/audit"); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "audit_log.txt", "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n")


def collect(args):
    cfg = yaml.safe_load(open("config.yaml"))
    sets = {}
    if cfg["paths"].get("fgadr_root"):
        sets["FGADR"] = [(r, "Seg-set") for r in build_fgadr_records(cfg)]
    args.aptos = args.aptos or cfg["paths"].get("aptos_root")
    args.idrid = args.idrid or cfg["paths"].get("idrid_root")
    args.ddr = args.ddr or cfg["paths"].get("ddr_root")
    if args.ddr:
        cfg["paths"]["ddr_root"] = args.ddr
        rows = []
        std = {"train_sets": [{"image_dir": "DR_grading/train", "labels": "DR_grading/train.txt"},
                              {"image_dir": "DR_grading/valid", "labels": "DR_grading/valid.txt"}],
               "grade_sets": [{"image_dir": "DR_grading/test", "labels": "DR_grading/test.txt"}]}
        for key in ("train_sets", "grade_sets"):
            for s in cfg.get("ddr", {}).get(key) or std[key]:
                c = dict(cfg); c["ddr"] = dict(cfg.get("ddr", {})); c["ddr"]["x"] = [s]
                rows += [(r, Path(s["image_dir"]).name) for r in build_ddr_grade_records(c, key="x")]
        sets["DDR"] = rows
    if args.aptos:
        cfg["paths"]["aptos_root"] = args.aptos
        sets["APTOS"] = [(r, "train") for r in build_aptos_records(cfg)]
    if args.idrid:
        cfg["paths"]["idrid_root"] = args.idrid
        rows = []
        for s in cfg["idrid"]["grade_sets"]:
            c = dict(cfg); c["idrid"] = dict(cfg["idrid"]); c["idrid"]["grade_sets"] = [s]
            rows += [(r, "train" if "Training" in s["image_dir"] else "test") for r in build_idrid_grade_records(c)]
        sets["IDRiD"] = rows
    return sets


def fingerprint(path):
    """High-pass 64x64 grey thumbnail of the central fundus (vessel pattern), zero-mean, unit-norm.
    The circular border and overall brightness are removed, so different eyes correlate weakly."""
    from PIL import ImageFilter
    im = Image.open(path)
    im.draft("L", (512, 512))
    g = im.convert("L")
    a = np.asarray(g, dtype=np.float32)
    ys, xs = np.where(a > 15)
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        cy, cx, r = (y0 + y1) / 2, (x0 + x1) / 2, 0.35 * min(y1 - y0, x1 - x0)
        g = g.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r)))
    t = g.resize((64, 64), Image.BILINEAR)
    hp = np.asarray(t, dtype=np.float32) - np.asarray(t.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32)
    v = hp.ravel(); v -= v.mean(); n = np.linalg.norm(v)
    return (v / n if n > 0 else v).astype(np.float32)


def describe(name, rows):
    recs = []
    for i, (r, subset) in enumerate(rows):
        p = Path(r["image"]); stem = p.stem
        try:
            with Image.open(p) as im:
                w, h = im.size
            fp = fingerprint(p)
        except Exception as e:  # unreadable image
            log(f"  [warn] {p.name}: {e}"); continue
        m = re.search(r"[_\-]([A-Za-z0-9]+)$", stem)
        recs.append(dict(dataset=name, id=stem, grade=int(r["grade"]), subset=subset,
                         suffix=m.group(1) if m and len(m.group(1)) <= 4 else "(none)",
                         prefix=re.match(r"[A-Za-z]*", stem).group(0) or "(digits)",
                         size=f"{w}x{h}", filetype=p.suffix.lower(), fp=fp))
        if i % 1000 == 0:
            print(f"  {name}: {i}/{len(rows)} images read", flush=True)
    return pd.DataFrame(recs)


def cramers_v(tab):
    chi2, p, _, _ = chi2_contingency(tab)
    n = tab.values.sum(); k = min(tab.shape) - 1
    return (np.sqrt(chi2 / (n * k)) if k > 0 else 0.0), p


def audit_fields(d, name, fields_out, levels_out):
    d["severe"] = d.grade >= 3
    for f in ("subset", "suffix", "prefix", "size", "filetype"):
        levels = d[f].value_counts()
        if len(levels) < 2 or len(levels) > max(50, 0.05 * len(d)):
            log(f"  {f:9s}: {len(levels):4d} levels - skipped (single level or identifier-like)")
            continue
        top = levels.index[:30]  # rare levels pooled
        col = d[f].where(d[f].isin(top), "(other)")
        v_g, p_g = cramers_v(pd.crosstab(col, d.grade))
        v_s, p_s = cramers_v(pd.crosstab(col, d.severe))
        fields_out.append(dict(dataset=name, field=f, n_levels=len(levels), cramers_v_grade=round(v_g, 3), p_grade=p_g,
                               cramers_v_severe=round(v_s, 3), p_severe=p_s))
        flag = "  <-- check" if v_s >= 0.3 else ""
        log(f"  {f:9s}: {len(levels):4d} levels | Cramer's V with grade {v_g:.2f} (p={p_g:.1e}), with severe {v_s:.2f} (p={p_s:.1e}){flag}")
        if flag:
            tab = pd.crosstab(col, d.grade)
            tab["n"] = tab.sum(axis=1); tab["severe %"] = (100 * d.groupby(col).severe.mean()).round(0)
            for line in tab.sort_values("n", ascending=False).head(15).to_string().splitlines():
                log("      " + line)
        for lev, n in levels.items():
            sub = d[d[f] == lev]
            frac = sub.severe.mean()
            if n >= 20 and frac in (0.0, 1.0) and 0 < d.severe.mean() < 1:
                levels_out.append(dict(dataset=name, field=f, level=lev, n=int(n), severe_fraction=frac,
                                       grades=sub.grade.value_counts().sort_index().to_dict()))
                log(f"      level '{lev}' (n={n}) contains only {'severe' if frac == 1 else 'non-severe'} images; "
                    f"grades {sub.grade.value_counts().sort_index().to_dict()}")


def audit_duplicates(d, name, dup_out):
    """Pairs whose high-pass fundus thumbnails correlate >= 0.90: r >= 0.98 near-identical, 0.90-0.98 candidates."""
    X = np.stack(d.fp.values); n = len(X)
    pairs = []
    for i in range(0, n, 1000):
        c = X[i:i + 1000] @ X.T
        ii, jj = np.where(c >= 0.90)
        for a, b in zip(ii + i, jj):
            if a < b:
                pairs.append((a, b, float(c[a - i, b])))
    exact = [p for p in pairs if p[2] >= 0.98]; near = [p for p in pairs if p[2] < 0.98]
    conf = lambda ps: sum(d.grade.iat[a] != d.grade.iat[b] for a, b, _ in ps)
    log(f"  duplicates: {len(exact)} pairs with near-identical thumbnails (r >= 0.98; {conf(exact)} with different grades); "
        f"{len(near)} more pairs with r 0.90-0.98 ({conf(near)} with different grades) - check visually")
    for a, b, r in pairs:
        dup_out.append(dict(dataset=name, id_a=d.id.iat[a], id_b=d.id.iat[b], r=round(r, 5),
                            grade_a=int(d.grade.iat[a]), grade_b=int(d.grade.iat[b]),
                            subset_a=d.subset.iat[a], subset_b=d.subset.iat[b]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddr"); ap.add_argument("--aptos"); ap.add_argument("--idrid")
    args = ap.parse_args()
    fields, levels, dups = [], [], []
    for name, rows in collect(args).items():
        if not rows:
            log(f"{name}: no images found, skipped"); continue
        log(f"\n=== {name}: {len(rows)} graded images ===")
        d = describe(name, rows)
        log(f"  grades: {d.grade.value_counts().sort_index().to_dict()}")
        audit_fields(d, name, fields, levels)
        audit_duplicates(d, name, dups)
    pd.DataFrame(fields).to_csv(OUT / "fields.csv", index=False)
    pd.DataFrame(levels).to_csv(OUT / "levels.csv", index=False)
    pd.DataFrame(dups).to_csv(OUT / "duplicates.csv", index=False)
    log(f"\nwrote {OUT}/fields.csv, levels.csv, duplicates.csv, audit_log.txt")


if __name__ == "__main__":
    main()
