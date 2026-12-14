@echo off
REM ======================================================================
REM  Dose-response: share of severe training images from _1 = 0, 25, 50 %
REM  (100 % = _1-only, already done). 3 shares x 3 repeats x 5 folds = 45 runs.
REM  About 35-40 min per run: roughly 26-30 hours in total. Safe to stop and restart.
REM  Run chosen repeats only: run_dose.bat 1 2   (15 runs per repeat, ~10 h each)
REM ======================================================================
setlocal enabledelayedexpansion
set NO_ALBUMENTATIONS_UPDATE=1
if not exist splits\gcv_g1only\r2_fold4.csv (echo Run run_g1only.bat first & exit /b 1)
if "%SHARES%"=="" set SHARES=0 25 50
echo Shares: %SHARES%
python make_dose_splits.py %SHARES%
if errorlevel 1 goto :failed
set REPEATS=0 1 2
if not "%~1"=="" set REPEATS=%*
echo Repeats: %REPEATS%
for %%R in (%REPEATS%) do (
    if %%R==0 set SEED=42
    if %%R==1 set SEED=7
    if %%R==2 set SEED=2026
    for %%S in (%SHARES%) do (
        for %%K in (0 1 2 3 4) do (
            call :run %%R %%K %%S
            if errorlevel 1 goto :failed
        )
    )
    python dose_summary.py > outputs\tables\dose_log.txt 2>&1
)
type outputs\tables\dose_log.txt
echo.
echo ALL DONE. Send me outputs\tables\dose_log.txt
exit /b 0

:run
set RUN=outputs\C_s%SEED%_dose%3%1%2
if exist %RUN%\results.json (
    echo [skip] %RUN% already evaluated
    exit /b 0
)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
if exist %RUN%\last.pth (
    python train.py --variant C --seed %SEED% --tag _dose%3%1%2 --set paths.split_csv=splits/gcv_dose%3/r%1_fold%2.csv --resume
) else (
    python train.py --variant C --seed %SEED% --tag _dose%3%1%2 --set paths.split_csv=splits/gcv_dose%3/r%1_fold%2.csv
)
if errorlevel 1 exit /b 1
if not exist %RUN%\best.pth exit /b 1
echo ===== %RUN%: evaluating  (%date% %time%) =====
python evaluate.py --run %RUN%
if errorlevel 1 exit /b 1
if exist %RUN%\last.pth del %RUN%\last.pth
exit /b 0

:failed
echo.
echo !!!!! A step failed. Copy the error above and send it to me, then start run_dose.bat again.
exit /b 1
