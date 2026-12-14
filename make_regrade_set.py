"""Build the blinded image set and forms for the expert re-grading (Section 3.3-3.5).

Run once, BEFORE grading, after the protocol is pre-registered. Fixed seed, so the selection is reproducible.

    python make_regrade_set.py

Reads   config.yaml (FGADR paths), outputs/tables/duplicates_checked.csv, outputs/tables/per_image.csv
Writes  regrade/images/R001.png ...        FGADR images under neutral codes. Licence: show these ONLY in a
                                           supervised screen-sharing session or a secure link; never email them.
        regrade/lesion_images/L01.png ...  the 60 images for the clinician lesion check, under separate codes
        regrade/PRIVATE_key.csv            code -> original file, group, grade. Keep private; do NOT give to graders.
        regrade/grading_form_<rater>.xlsx  one form per rater (grader1, grader2, adjudicator)
        regrade/lesion_check_form.xlsx     form for the lesion check
        regrade/selection_summary.txt      counts only: safe to send
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 20261210
N_FILLER_PER_GRADE = 10          # grade 0, 1 and 2 images from _1, so graders cannot assume every image is severe
N_LESION_PER_CELL = 15           # 15 grade-3 + 15 grade-4 per group = 30 per group
DUP_MIN_CORR = 0.94              # same rule as the paper: 14 identical + 2 near-identical pairs

cfg = yaml.safe_load(open("config.yaml"))
root = Path(cfg["paths"]["fgadr_root"])
img_dir = root / cfg["fgadr"]["image_dir"]
grades = pd.read_csv(root / cfg["fgadr"]["grade_csv"], header=None)
if not str(grades.iloc[0, 1]).strip().isdigit():          # drop a header row if present
    grades = grades.iloc[1:]
grades = pd.DataFrame({"id": grades.iloc[:, 0].astype(str).str.strip().str.replace(r"\.(png|jpg|tif)$", "", regex=True),
                       "grade": grades.iloc[:, 1].astype(int).values})
grades["group"] = np.where(grades["id"].str.endswith("_1"), "_1", "_2/_3")
grades = grades.set_index("id")
rng = np.random.default_rng(SEED)
out = Path("regrade"); (out / "images").mkdir(parents=True, exist_ok=True); (out / "lesion_images").mkdir(exist_ok=True)

# --- 1. all 92 severe _1 images
sev1 = grades[(grades.group == "_1") & (grades.grade >= 3)]
# --- 2. 92 severe _2/_3 images, grade mix matched to severe _1 (same number of grade-3 and grade-4 images)
pool = grades[(grades.group == "_2/_3") & (grades.grade >= 3)]
sev23 = pd.concat([pool[pool.grade == g].sample(n=int((sev1.grade == g).sum()), random_state=SEED + g)
                   for g in (3, 4)])
# --- 3. all images of the 16 duplicate pairs
dup = pd.read_csv("outputs/tables/duplicates_checked.csv", dtype={"a": str, "b": str})
dup = dup[dup.pixel_corr >= DUP_MIN_CORR].reset_index(drop=True)
dup_ids = sorted(set(dup.a) | set(dup.b))
# --- 4. fillers: grade 0-2 _1 images not already selected
taken = set(sev1.index) | set(sev23.index) | set(dup_ids)
fill = grades[(grades.group == "_1") & (grades.grade <= 2) & ~grades.index.isin(taken)]
fill = pd.concat([fill[fill.grade == g].sample(n=N_FILLER_PER_GRADE, random_state=SEED + 10 + g) for g in (0, 1, 2)])

role = {}
for i in sev1.index: role[i] = "severe_1"
for i in sev23.index: role[i] = "severe_23"
for i in fill.index: role[i] = "filler"
for i in dup_ids: role.setdefault(i, "duplicate")      # 0526_1 stays 'severe_1' but is also flagged below
ids = list(role)
rng.shuffle(ids)
key = pd.DataFrame({"code": [f"R{k + 1:03d}" for k in range(len(ids))], "id": ids})
key["role"] = key.id.map(role)
key["in_duplicate_pair"] = key.id.isin(dup_ids)
key["group"] = key.id.map(grades.group)
key["orig_grade"] = key.id.map(grades.grade)

# --- lesion check: 15 grade-3 + 15 grade-4 per group, drawn from the re-grading severe images
les = []
for grp, src in (("_1", sev1), ("_2/_3", sev23)):
    for g in (3, 4):
        c = src[src.grade == g]
        les.append(c.sample(n=min(N_LESION_PER_CELL, len(c)), random_state=SEED + 20 + g))
les = pd.concat(les).index.tolist()
rng.shuffle(les)
lkey = pd.DataFrame({"lesion_code": [f"L{k + 1:02d}" for k in range(len(les))], "id": les})
key = key.merge(lkey, on="id", how="left")

for _, r in key.iterrows():
    shutil.copy(img_dir / f"{r.id}.png", out / "images" / f"{r.code}.png")
for _, r in lkey.iterrows():
    shutil.copy(img_dir / f"{r.id}.png", out / "lesion_images" / f"{r.lesion_code}.png")
key.to_csv(out / "PRIVATE_key.csv", index=False)


def form(path, codes, cols, rules, note):
    wb = Workbook(); ws = wb.active; ws.title = "form"
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDEBF7")
    for code in codes:
        ws.append([code] + [None] * (len(cols) - 1))
    for col, allowed in rules.items():
        dv = DataValidation(type="list", formula1=f'"{allowed}"', allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"{col}2:{col}{len(codes) + 1}")
    ws.column_dimensions["A"].width = 10
    for col in "BCDEFG":
        ws.column_dimensions[col].width = 18
    ws2 = wb.create_sheet("instructions")
    for line in note:
        ws2.append([line])
    ws2.column_dimensions["A"].width = 120
    wb.save(path)


grade_note = [
    "Grade each image with the International Clinical Diabetic Retinopathy scale (0 none, 1 mild NPDR, 2 moderate NPDR,",
    "3 severe NPDR, 4 PDR). Use only what is visible in the image. Grade every image independently; images are in random order.",
    "Gradable: N if image quality does not allow a grade (then leave the grade empty).",
    "Confidence: 1 low, 2 medium, 3 high. Please do not discuss images with the other grader.",
]
for rater in ("grader1", "grader2", "adjudicator"):
    form(out / f"grading_form_{rater}.xlsx", key.code.tolist(),
         ["Code", "Gradable (Y/N)", "ICDR grade (0-4)", "Confidence (1-3)", "Comments"],
         {"B": "Y,N", "C": "0,1,2,3,4", "D": "1,2,3"}, grade_note)
form(out / "lesion_check_form.xlsx", lkey.lesion_code.tolist(),
     ["Code", "IRMA visible", "NV visible (NVD or NVE)", "Extensive haemorrhage", "Comments"],
     {"B": "Y,N,Cannot tell", "C": "Y,N,Cannot tell", "D": "Y,N,Cannot tell"},
     ["For each image, mark whether each finding is visible. Extensive haemorrhage: haemorrhages in all four quadrants",
      "or more than 20 intraretinal haemorrhages in at least one quadrant (4-2-1 rule).",
      "Use 'Cannot tell' only when image quality prevents a judgement."])

s = [f"re-grading set: {len(key)} images",
     f"  severe _1: {len(sev1)} (grade 3: {(sev1.grade == 3).sum()}, grade 4: {(sev1.grade == 4).sum()})",
     f"  severe _2/_3 (grade-matched): {len(sev23)}",
     f"  duplicate-pair images: {len(dup_ids)} in {len(dup)} pairs ({len(set(dup_ids) & set(sev1.index))} also severe _1)",
     f"  fillers (grade 0-2 _1): {len(fill)}",
     f"lesion-check set: {len(lkey)} images ({key.dropna(subset=['lesion_code']).groupby('group').size().to_dict()})",
     f"seed {SEED}"]
(out / "selection_summary.txt").write_text("\n".join(s))
print("\n".join(s))
print("\nGive graders ONLY the images folder and their own form. Keep PRIVATE_key.csv to yourself.")
