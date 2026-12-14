@echo off
REM ======================================================================
REM  CLOEN journal revision (code v6): answers the two reviews.
REM  Run ONLY this on the PC. Total about 25 h of GPU -> leave it running over 2-3 nights.
REM  Finished steps are skipped; an interrupted training resumes: just start the file again.
REM    0. Suffix audit (image properties per filename group) + Grad-CAM            ~15 min
REM    1. 5-fold cross-validation of CLOEN (C) and grading-only (A): all 92 severe _1 images tested  ~10 h
REM    2. Other model families, grading only: ResNet-50, ViT-B/16, RETFound (3 seeds each)          ~9 h
REM    3. Stronger mitigation: group x grade balanced sampling, group DRO (3 seeds each)            ~6 h
REM    4. Group probes for the new runs, then all tables
REM  Usage:  conda activate cloen   then   cd C:\Users\d1121\cloen   then   run_v6.bat
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1
REM ---- RETFound checkpoint (CFP weights, .pth). Leave as is to skip RETFound.
if not defined RETFOUND_CKPT set RETFOUND_CKPT=C:\Models\RETFound\RETFound_mae_natureCFP.pth

echo ===== 0. Suffix audit and Grad-CAM =====
if exist outputs\tables\suffix_audit_summary.csv (echo [skip] suffix audit done) else (
    python audit_suffix.py
    if errorlevel 1 goto :failed
)
if exist outputs\C_s42\gradcam_severe.png (echo [skip] Grad-CAM done) else (
    python gradcam.py --run outputs\C_s42 --n 6
    if errorlevel 1 goto :failed
)

echo.
echo ===== 1. 5-fold cross-validation (C and A, seed 42) =====
if not exist splits\cv\fold4.csv (
    python make_cv_splits.py
    if errorlevel 1 goto :failed
)
for %%K in (0 1 2 3 4) do (
    call :run C 42 _cv%%K "paths.split_csv=splits/cv/fold%%K.csv"
    if errorlevel 1 goto :failed
)
for %%K in (0 1 2 3 4) do (
    call :run A 42 _cv%%K "paths.split_csv=splits/cv/fold%%K.csv"
    if errorlevel 1 goto :failed
)
python cv_summary.py --variants C A

echo.
echo ===== 2. Other model families (grading only) =====
for %%S in (42 7 2026) do (
    call :run A %%S _r50 "model.encoder=resnet50"
    if errorlevel 1 goto :failed
)
for %%S in (42 7 2026) do (
    call :run A %%S _vit "model.timm_backbone=vit_base_patch16_224.augreg2_in21k_ft_in1k model.backbone_input=448"
    if errorlevel 1 goto :failed
)
if not exist "%RETFOUND_CKPT%" (
    echo [skip] RETFound checkpoint not found at %RETFOUND_CKPT% - edit RETFOUND_CKPT at the top and run again
) else (
    for %%S in (42 7 2026) do (
        call :run A %%S _rf "model.timm_backbone=vit_large_patch16_224 model.backbone_input=224 model.backbone_ckpt=%RETFOUND_CKPT:\=/%"
        if errorlevel 1 goto :failed
    )
)

echo.
echo ===== 3. Stronger mitigation =====
for %%S in (42 7 2026) do (
    call :run C %%S _gg "data.sampler=group_grade"
    if errorlevel 1 goto :failed
)
for %%S in (42 7 2026) do (
    call :run C %%S _dro "loss.group_dro=true"
    if errorlevel 1 goto :failed
)
REM group DRO, corrected (v6.1): cell weights kept when a cell is absent from a batch + group x grade sampling
for %%S in (42 7 2026) do (
    call :run C %%S _dro2 "loss.group_dro=true data.sampler=group_grade"
    if errorlevel 1 goto :failed
)

echo.
echo ===== 4. Group probes for new runs, then tables =====
if exist outputs\tables\source_probe_v6.csv (echo [skip] probes done) else (
    python source_probe.py --runs outputs\A_s42_r50 outputs\A_s7_r50 outputs\A_s2026_r50 outputs\A_s42_vit outputs\A_s7_vit outputs\A_s2026_vit outputs\C_s42_gg outputs\C_s7_gg outputs\C_s2026_gg outputs\C_s42_dro outputs\C_s7_dro outputs\C_s2026_dro --out outputs\tables\source_probe_v6.csv
)
if exist outputs\A_s42_rf\results.json (
    python source_probe.py --runs outputs\A_s42_rf outputs\A_s7_rf outputs\A_s2026_rf --out outputs\tables\source_probe_rf.csv
)
if exist outputs\tables\source_probe_dro2.csv (echo [skip] DRO2 probes done) else (
    python source_probe.py --runs outputs\C_s42_dro2 outputs\C_s7_dro2 outputs\C_s2026_dro2 --out outputs\tables\source_probe_dro2.csv
    if errorlevel 1 goto :failed
)
python analysis.py
python cv_summary.py --variants C A
echo.
echo Finished. Send me everything in outputs\tables\ and outputs\C_s42\gradcam_severe.png
goto :eof

REM ---- train + evaluate one run:  call :run VARIANT SEED TAG "key=value [key=value ...]"
:run
set RUN=outputs\%1_s%2%3
if exist %RUN%\results.json (
    echo [skip] %RUN% already evaluated
    exit /b 0
)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
if exist %RUN%\last.pth (
    python train.py --variant %1 --seed %2 --tag %3 --set %~4 --resume
) else (
    python train.py --variant %1 --seed %2 --tag %3 --set %~4
)
if errorlevel 1 exit /b 1
if not exist %RUN%\best.pth exit /b 1
echo ===== %RUN%: evaluating  (%date% %time%) =====
python evaluate.py --run %RUN%
if errorlevel 1 exit /b 1
exit /b 0

:failed
echo.
echo !!!!! A step failed. Copy the error above and send it to me, then start run_v6.bat again.
echo !!!!! Finished steps are skipped and an interrupted run resumes from its last epoch.
exit /b 1
