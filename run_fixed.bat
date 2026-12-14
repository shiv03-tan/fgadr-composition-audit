@echo off
REM ======================================================================
REM  Fixed-count control: severe _1 training images fixed (~32 per fold), severe _2/_3 training images x0 and x3.
REM  Validation and test sets are those of the 50% runs. CLOEN, 2 conditions x 5 folds per repeat.
REM  run_fixed.bat 0      -> repeat 1 only (10 runs, ~7 h)      run_fixed.bat 0 1 2 -> all (30 runs, ~20 h)
REM  Safe to stop and restart.
REM ======================================================================
setlocal enabledelayedexpansion
set NO_ALBUMENTATIONS_UPDATE=1
if not exist splits\gcv_dose50\r2_fold4.csv (echo The 50%% dose splits are missing & exit /b 1)
python make_fixed_splits.py || goto :failed
set REPEATS=0 1 2
if not "%~1"=="" set REPEATS=%*
echo Repeats: %REPEATS%
for %%R in (%REPEATS%) do (
    if %%R==0 set SEED=42
    if %%R==1 set SEED=7
    if %%R==2 set SEED=2026
    for %%M in (0 3) do (
        for %%K in (0 1 2 3 4) do (
            call :run %%R %%K %%M
            if errorlevel 1 goto :failed
        )
    )
)
python fixed_summary.py > outputs\tables\fixed_log.txt 2>&1
type outputs\tables\fixed_log.txt
echo.
echo ALL DONE. Send me outputs\tables\fixed_log.txt
exit /b 0

:run
set RUN=outputs\C_s%SEED%_fix%3%1%2
if exist %RUN%\results.json (echo [skip] %RUN% & exit /b 0)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
if exist %RUN%\last.pth (
    python train.py --variant C --seed %SEED% --tag _fix%3%1%2 --set paths.split_csv=splits/gcv_fix%3/r%1_fold%2.csv --resume
) else (
    python train.py --variant C --seed %SEED% --tag _fix%3%1%2 --set paths.split_csv=splits/gcv_fix%3/r%1_fold%2.csv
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
echo !!!!! A step failed. Copy the error above and send it to me, then start run_fixed.bat again.
exit /b 1
