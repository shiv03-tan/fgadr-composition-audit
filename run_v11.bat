@echo off
REM ======================================================================
REM  CLOEN v11: repeated, duplicate-grouped 5-fold cross-validation.
REM  3 repeats x 5 folds x 2 models (CLOEN = C, grading only = A) = 30 runs.
REM  Duplicate images are kept in the same fold. About 1.5 days in total.
REM  Safe to stop and restart: finished runs are skipped, unfinished resume.
REM  Results can be summarised after any repeat: python gcv_summary.py
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1
if not exist outputs\tables\duplicates_checked.csv (echo Run run_v10.bat first & exit /b 1)
if not exist splits\gcv\r2_fold4.csv (
    python make_gcv_splits.py
    if errorlevel 1 goto :failed
)
for %%R in (0 1 2) do (
    if %%R==0 set SEED=42
    if %%R==1 set SEED=7
    if %%R==2 set SEED=2026
    call :repeat %%R
    if errorlevel 1 goto :failed
    python gcv_summary.py > outputs\tables\gcv_log.txt 2>&1
)
type outputs\tables\gcv_log.txt
echo.
echo ALL DONE. Send me outputs\tables\gcv_log.txt
exit /b 0

:repeat
for %%K in (0 1 2 3 4) do (
    call :run C %1 %%K
    if errorlevel 1 exit /b 1
)
for %%K in (0 1 2 3 4) do (
    call :run A %1 %%K
    if errorlevel 1 exit /b 1
)
exit /b 0

:run
set RUN=outputs\%1_s%SEED%_gcv%2%3
if exist %RUN%\results.json (
    echo [skip] %RUN% already evaluated
    exit /b 0
)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
if exist %RUN%\last.pth (
    python train.py --variant %1 --seed %SEED% --tag _gcv%2%3 --set paths.split_csv=splits/gcv/r%2_fold%3.csv --resume
) else (
    python train.py --variant %1 --seed %SEED% --tag _gcv%2%3 --set paths.split_csv=splits/gcv/r%2_fold%3.csv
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
echo !!!!! A step failed. Copy the error above and send it to me, then start run_v11.bat again.
exit /b 1
