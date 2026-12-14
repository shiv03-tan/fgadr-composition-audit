@echo off
REM ======================================================================
REM  CLOEN: train + evaluate every variant and seed, then build paper tables
REM  Usage (Anaconda Prompt):
REM      conda activate cloen
REM      cd C:\Users\d1121\cloen
REM      run_all.bat
REM  Finished runs (results.json present) are skipped. Interrupted runs resume.
REM  Run ONLY this on the PC: no Paper 2 training at the same time.
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1

REM Priority order: the runs still missing for the paper come first.
for %%R in (C_2026 D_2026 A_7 B_7 A_2026 B_2026 A_42 B_42 C_42 D_42 C_7 D_7) do (
    call :one %%R
    if errorlevel 1 goto :failed
)

echo.
echo ===== all runs done: building tables =====
python analysis.py
python summarize.py
echo.
echo Finished. Send outputs\tables\per_run.csv, by_variant.csv, paired.csv and latex_tables.tex
goto :eof

:one
for /f "tokens=1,2 delims=_" %%a in ("%1") do (set V=%%a& set S=%%b)
set RUN=outputs\%V%_s%S%
if exist %RUN%\results.json (
    echo [skip] %RUN% already evaluated
    exit /b 0
)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
if exist %RUN%\last.pth (
    python train.py --variant %V% --seed %S% --resume
) else (
    python train.py --variant %V% --seed %S%
)
if errorlevel 1 exit /b 1
if not exist %RUN%\best.pth exit /b 1
echo ===== %RUN%: evaluating  (%date% %time%) =====
python evaluate.py --run %RUN%
if errorlevel 1 exit /b 1
exit /b 0

:failed
echo.
echo !!!!! A run failed. Read the error above, fix it, then start run_all.bat again.
echo !!!!! Finished runs are skipped and the failed run resumes from its last epoch.
exit /b 1
