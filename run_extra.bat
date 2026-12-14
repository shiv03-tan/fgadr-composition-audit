@echo off
REM ======================================================================
REM  CLOEN extra experiments (after run_all.bat). Run ONLY this on the PC.
REM    1. IDRiD external test of CLOEN (no training, ~10 min per seed)
REM    2. Source probe: style vs lesions behind the _1 gap (~15 min)
REM    3. Colour-normalised CLOEN, 3 seeds (~2 h each)       -> outputs\C_s*_cn
REM    4. Balanced-sampling CLOEN for grade 0, 3 seeds (~2 h each) -> outputs\C_s*_bal
REM    5. Tables: analysis.py + source probe on the colour-normalised runs
REM  Finished steps are skipped, interrupted training resumes.
REM  Usage:  conda activate cloen   then   cd C:\Users\d1121\cloen   then   run_extra.bat
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1
REM ---- set this to the folder that contains "A. Segmentation" and "B. Disease Grading"
set IDRID_ROOT=C:\Datasets\IDRiD

echo ===== 1. IDRiD external test =====
if not exist "%IDRID_ROOT%\B. Disease Grading" (
    echo [skip] IDRiD not found at %IDRID_ROOT% - download it and edit IDRID_ROOT at the top of this file
) else (
    for %%S in (42 7 2026) do (
        if exist outputs\C_s%%S\results_external.json (
            echo [skip] outputs\C_s%%S already tested on IDRiD
        ) else (
            python evaluate.py --run outputs\C_s%%S --external_only --idrid_root "%IDRID_ROOT%"
            if errorlevel 1 goto :failed
        )
    )
)

echo.
echo ===== 2. Source probe (CLOEN and grading-only baseline) =====
if exist outputs\tables\source_probe.csv (
    echo [skip] outputs\tables\source_probe.csv exists
) else (
    python source_probe.py --runs outputs\C_s42 outputs\C_s7 outputs\C_s2026 outputs\A_s42 outputs\A_s7 outputs\A_s2026 --out outputs\tables\source_probe.csv
    if errorlevel 1 goto :failed
)

echo.
echo ===== 3. Colour-normalised CLOEN =====
for %%S in (42 7 2026) do (
    call :one C %%S _cn data.color_norm graham
    if errorlevel 1 goto :failed
)

echo.
echo ===== 4. Balanced sampling (grade 0) =====
for %%S in (42 7 2026) do (
    call :one C %%S _bal data.sampler sqrt_balanced
    if errorlevel 1 goto :failed
)

echo.
echo ===== 5. Tables =====
python source_probe.py --runs outputs\C_s42_cn outputs\C_s7_cn outputs\C_s2026_cn --out outputs\tables\source_probe_cn.csv
python analysis.py
echo.
echo Finished. Send me everything in outputs\tables\ and outputs\C_s42\results_external.json (and _s7, _s2026).
goto :eof

REM ---- train + evaluate one run:  call :one VARIANT SEED TAG CONFIG_KEY VALUE
REM      (key and value are separate because cmd treats "=" as a separator)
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

:failed
echo.
echo !!!!! A step failed. Read the error above, fix it, then start run_extra.bat again.
echo !!!!! Finished steps are skipped and an interrupted run resumes from its last epoch.
exit /b 1
