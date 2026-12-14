@echo off
REM ======================================================================
REM  CLOEN journal experiments (code v5). Run ONLY this on the PC, nothing else in parallel.
REM    1. Separate ablation: E = lesion evidence + softmax, F = CORN without evidence (3 seeds each)
REM    2. Group-adversarial CLOEN on severe images (3 seeds)             -> outputs\C_s*_adv
REM    3. MC-Dropout vs one deterministic pass (evaluation only)          -> results_det.json
REM    4. Source probe fitted on train images, scored on unseen images   -> source_probe_v5.csv
REM    5. DDR external test of CLOEN (if DDR is downloaded)              -> results_ddr.json
REM    6. Tables (analysis.py)
REM  Each training run takes about 1 h. Total about 10-12 h. Finished steps are skipped,
REM  an interrupted training resumes from its last epoch: just start the file again.
REM  Usage:  conda activate cloen   then   cd C:\Users\d1121\cloen   then   run_journal.bat
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1
REM ---- folder that contains "DR_grading" and "lesion_segmentation" (leave as is if not downloaded)
set DDR_ROOT=C:\Datasets\DDR

echo ===== 1. Separate ablation: E (evidence + softmax) and F (CORN, no evidence) =====
for %%S in (42 7 2026) do (
    call :plain E %%S
    if errorlevel 1 goto :failed
    call :plain F %%S
    if errorlevel 1 goto :failed
)

echo.
echo ===== 2. Group-adversarial CLOEN =====
for %%S in (42 7 2026) do (
    call :one C %%S _adv model.adv_weight 0.3
    if errorlevel 1 goto :failed
)

echo.
echo ===== 3. MC-Dropout vs deterministic pass (no training) =====
for %%R in (B_s42 B_s7 B_s2026 C_s42 C_s7 C_s2026 D_s42 D_s7 D_s2026) do (
    if exist outputs\%%R\results_det.json (
        echo [skip] outputs\%%R deterministic done
    ) else (
        python evaluate.py --run outputs\%%R --deterministic
        if errorlevel 1 goto :failed
    )
)

echo.
echo ===== 4. Source probe on unseen images =====
if exist outputs\tables\source_probe_v5.csv (
    echo [skip] outputs\tables\source_probe_v5.csv exists
) else (
    python source_probe.py --runs outputs\C_s42 outputs\C_s7 outputs\C_s2026 outputs\A_s42 outputs\A_s7 outputs\A_s2026 outputs\C_s42_cn outputs\C_s7_cn outputs\C_s2026_cn outputs\C_s42_adv outputs\C_s7_adv outputs\C_s2026_adv --out outputs\tables\source_probe_v5.csv
    if errorlevel 1 goto :failed
)

echo.
echo ===== 5. DDR external test =====
if not exist "%DDR_ROOT%" (
    echo [skip] DDR not found at %DDR_ROOT% - download it, edit DDR_ROOT at the top, run this file again
) else (
    for %%S in (42 7 2026) do (
        if exist outputs\C_s%%S\results_ddr.json (
            echo [skip] outputs\C_s%%S already tested on DDR
        ) else (
            python evaluate.py --run outputs\C_s%%S --external_only --ddr_root "%DDR_ROOT%"
            if errorlevel 1 goto :failed
        )
    )
)

echo.
echo ===== 6. Tables =====
python analysis.py
echo.
echo Finished. Send me: everything in outputs\tables\ , and from each folder C_s42, C_s7, C_s2026,
echo B_s*, D_s*: results_det.json ; from C_s42, C_s7, C_s2026: results_ddr.json (if DDR ran).
goto :eof

REM ---- train + evaluate one run with a config change:  call :one VARIANT SEED TAG KEY VALUE
:one
set RUN=outputs\%1_s%2%3
if exist %RUN%\results.json (
    echo [skip] %RUN% already evaluated
    exit /b 0
)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
if exist %RUN%\last.pth (
    python train.py --variant %1 --seed %2 --tag %3 --set %4=%5 --resume
) else (
    python train.py --variant %1 --seed %2 --tag %3 --set %4=%5
)
if errorlevel 1 exit /b 1
if not exist %RUN%\best.pth exit /b 1
echo ===== %RUN%: evaluating  (%date% %time%) =====
python evaluate.py --run %RUN%
if errorlevel 1 exit /b 1
exit /b 0

REM ---- train + evaluate one run with the default config:  call :plain VARIANT SEED
:plain
set RUN=outputs\%1_s%2
if exist %RUN%\results.json (
    echo [skip] %RUN% already evaluated
    exit /b 0
)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
if exist %RUN%\last.pth (
    python train.py --variant %1 --seed %2 --resume
) else (
    python train.py --variant %1 --seed %2
)
if errorlevel 1 exit /b 1
if not exist %RUN%\best.pth exit /b 1
echo ===== %RUN%: evaluating  (%date% %time%) =====
python evaluate.py --run %RUN%
if errorlevel 1 exit /b 1
exit /b 0

:failed
echo.
echo !!!!! A step failed. Read the error above, fix it (or send it to me), then start run_journal.bat again.
echo !!!!! Finished steps are skipped and an interrupted run resumes from its last epoch.
exit /b 1
