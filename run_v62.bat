@echo off
REM ======================================================================
REM  Journal revision v6.2 (answers review 3). Run AFTER run_v7.bat has finished.
REM  Usage:  conda activate cloen   then   cd C:\Users\d1121\cloen   then   run_v62.bat
REM    1. 5-fold cross-validation of the strongest mitigation (group x grade sampling)  ~3 h
REM    2. Group probes for balanced sampling (missing table entries)                      ~10 min
REM    3. CV summary with McNemar tests, undergrading counts, external audit, tables       ~15 min
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1

echo ===== 1. 5-fold CV of C + group x grade sampling (seed 42) =====
for %%K in (0 1 2 3 4) do (
    call :run C 42 _ggcv%%K "paths.split_csv=splits/cv/fold%%K.csv data.sampler=group_grade"
    if errorlevel 1 goto :failed
)

echo.
echo ===== 2. Group probes for balanced sampling =====
if exist outputs\tables\source_probe_bal.csv (echo [skip] done) else (
    python source_probe.py --runs outputs\C_s42_bal outputs\C_s7_bal outputs\C_s2026_bal --out outputs\tables\source_probe_bal.csv
    if errorlevel 1 goto :failed
)

echo.
echo ===== 3. Tables =====
python cv_summary.py --variants C A C_gg
if errorlevel 1 goto :failed
python undergrade.py
if errorlevel 1 goto :failed
python external_audit.py --runs outputs\C_s42 outputs\C_s7 outputs\C_s2026 outputs\A_s42
if errorlevel 1 goto :failed
python analysis.py
if errorlevel 1 goto :failed
echo.
echo Finished. Send me everything in outputs\tables\ (cv_summary.csv, cv_mcnemar.csv, undergrading.csv,
echo external_audit.txt, external_colour.csv, source_probe_bal.csv) and the end of this log.
exit /b 0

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
echo !!!!! A step failed. Copy the error above and send it to me, then start run_v62.bat again.
exit /b 1
