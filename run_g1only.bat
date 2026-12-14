@echo off
REM ======================================================================
REM  Shortcut-removal experiment: CLOEN (C) trained WITHOUT any _2/_3 image.
REM  Same grouped-CV test folds as run_v11.bat, 3 repeats x 5 folds = 15 runs.
REM  Training sets are about half the usual size, so roughly 8-10 hours in total.
REM  Safe to stop and restart: finished runs are skipped, unfinished resume.
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1
if not exist splits\gcv\r2_fold4.csv (echo Run run_v11.bat first & exit /b 1)
python make_g1only_splits.py
if errorlevel 1 goto :failed
for %%R in (0 1 2) do (
    if %%R==0 set SEED=42
    if %%R==1 set SEED=7
    if %%R==2 set SEED=2026
    call :repeat %%R
    if errorlevel 1 goto :failed
    python g1only_summary.py > outputs\tables\g1only_log.txt 2>&1
)
type outputs\tables\g1only_log.txt
echo.
echo ALL DONE. Send me outputs\tables\g1only_log.txt
exit /b 0

:repeat
for %%K in (0 1 2 3 4) do (
    call :run %1 %%K
    if errorlevel 1 exit /b 1
)
exit /b 0

:run
set RUN=outputs\C_s%SEED%_g1only%1%2
if exist %RUN%\results.json (
    echo [skip] %RUN% already evaluated
    exit /b 0
)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
if exist %RUN%\last.pth (
    python train.py --variant C --seed %SEED% --tag _g1only%1%2 --set paths.split_csv=splits/gcv_g1only/r%1_fold%2.csv --resume
) else (
    python train.py --variant C --seed %SEED% --tag _g1only%1%2 --set paths.split_csv=splits/gcv_g1only/r%1_fold%2.csv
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
echo !!!!! A step failed. Copy the error above and send it to me, then start run_g1only.bat again.
exit /b 1
