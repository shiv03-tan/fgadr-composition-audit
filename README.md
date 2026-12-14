# Training composition and a hidden subgroup gap in severe diabetic retinopathy detection

Code for the paper *"Training composition reverses a subgroup gap in severe diabetic retinopathy detection that pooled agreement hides"* (S. Kumari and G.-H. Hwang, submitted to *Machine Learning*).

The repository contains:
- the model-free benchmark audit;
- the probe models (CLOEN and the grading-only baseline);
- the grouped cross-validation;
- the training-composition and fixed-count experiments;
- the DDR planted-cue experiment;
- the analysis and figure scripts.

**No images are included.** All datasets must be obtained from their providers under their own licences.

## 1. Data

| Dataset | How to obtain | Used for |
|---|---|---|
| FGADR Seg-set (Zhou et al., 2021) | Request from the dataset authors | Main experiments |
| DDR (Li et al., 2019) | Public download | Audit; planted-cue experiment; extra training data |
| IDRiD (Porwal et al., 2018) | Public download | Audit; external evaluation |
| APTOS 2019 | Kaggle competition page | Extra training data |

Set the dataset paths in `config.yaml` (`paths.fgadr_root`, `paths.idrid_root`, `paths.ddr_root`, `paths.aptos_root`).

## 2. Environment

```
conda create -n cloen python=3.10
conda activate cloen
pip install -r requirements.txt
```
The tested software versions are listed in `versions.txt`. All experiments ran on one NVIDIA GeForce RTX 5070 (12 GB).

## 3. Released files (no images, no reference grades)

| File | Content |
|---|---|
| `release/splits.csv.gz` | Every split used in the paper in one table: split file, repeat, fold, image ID, subset (train/val/test). Covers the fixed split, grouped cross-validation (three repeats, duplicate pairs kept in one fold), training-composition splits and fixed-count control splits |
| `release/duplicates.csv` | Near-identical image pairs found by the audit (FGADR, DDR, IDRiD), with correlation, pixel difference and whether the two grades agree |
| `release/predictions.csv.gz` | Per-image test-set outputs (out-of-fold) for every run, labelled by run name |
| `versions.txt` | Software versions used for the experiments |

Reference grades are not redistributed. They come with each dataset and can be joined to these tables by image ID.

## 4. Reproducing the paper

| Paper section | Command | Script(s) |
|---|---|---|
| §3 Audit (Algorithm 1, Table 1) | `python audit_datasets.py` then `python view_pairs.py` | `audit_datasets.py`, `view_pairs.py` |
| §5.1–5.4 Grouped CV (Tables 2–3, Figs. 3–4) | `run_v11.bat` | `make_gcv_splits.py`, `train.py`, `evaluate.py`, `gcv_summary.py`, `plot_psev.py` |
| §5.5 Training composition (Table 4, Fig. 5) | `run_dose.bat 0 1 2` | `make_dose_splits.py`, `dose_summary.py` |
| §5.6 Fixed-count control | `run_fixed.bat 0 1 2` | `make_fixed_splits.py`, `fixed_summary.py` |
| §5.7 Configurations on the fixed split (Table 5) | `run_all.bat`, `run_extra.bat`, `run_journal.bat`, `run_v6.bat`, `run_v7.bat`, `run_v7b.bat` | `train.py`, `evaluate.py`, `analysis.py` |
| §5.8 Recalibration and threshold sweep (Fig. 6); last-layer refitting | `run_recal.bat`; `python cpu_extras.py sweep`; `run_today.bat` (steps 3–4) | `recal.py`, `cpu_extras.py`, `mlj_extras.py` |
| §5.9 Representation (Fig. 7) | `python cpu_extras.py embed`; `python source_probe.py` | `cpu_extras.py`, `source_probe.py` |
| §5.10 Planted cue on DDR (Table 6) | `run_ddr.bat`, `run_ddr_seeds.bat` | `make_ddr_sim.py`, `make_ddr_splits.py`, `ddr_summary.py`, `ddr_paired_ci.py` |
| §5.11 External evaluation on IDRiD | `python evaluate.py --run <run> --external_only` | `evaluate.py`, `external_audit.py`, `check_idrid.py` |
| Appendix A Evaluation without duplicates | `run_dedup.bat` | `dedup_eval.py` |
| Appendix G Computational cost | `python profile_compute.py` | `profile_compute.py` |

All `.bat` scripts are safe to stop and restart: finished runs are skipped. Seeds are 42, 7 and 2026 throughout.

## 5. Licence and citation

Code: MIT licence (see `LICENSE`). The datasets keep their own licences.

If you use this code or the released annotations, please cite the paper (citation to be added on acceptance).
