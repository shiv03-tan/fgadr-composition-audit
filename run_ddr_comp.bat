@echo off
REM ======================================================================
REM  DDR composition runs, rerun with longer training (patience 40, up to 90 epochs):
REM  on ~700 DDR images the grading-only model needs 25+ epochs before it starts learning.
REM  15 runs: share 0, 50, 100 %  x  5 folds. Safe to stop and restart.
REM ======================================================================
setlocal enabledelayedexpansion
set NO_ALBUMENTATIONS_UPDATE=1
for %%S in (0 50 100) do (
    for %%K in (0 1 2 3 4) do (
        call :run _dsimL%%S_%%K splits/dsim_s%%S/fold%%K.csv || goto :failed
    )
)
python ddr_summary.py > outputs\tables\ddr_log.txt 2>&1
type outputs\tables\ddr_log.txt
echo.
echo ALL DONE. Send me outputs\tables\ddr_log.txt
exit /b 0

:run
set RUN=outputs\A_s42%1
if exist %RUN%\results.json (echo [skip] %RUN% & exit /b 0)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
set ARGS=--variant A --seed 42 --tag %1 --set paths.fgadr_root=ddr_sim/cue paths.split_csv=%2 paths.cache_dir=cache_dsim_cue paths.idrid_root= train.early_stop_patience=40 train.epochs=90
if exist %RUN%\last.pth (python train.py %ARGS% --resume) else (python train.py %ARGS%)
if errorlevel 1 exit /b 1
if not exist %RUN%\best.pth exit /b 1
echo ===== %RUN%: evaluating  (%date% %time%) =====
python evaluate.py --run %RUN%
if errorlevel 1 exit /b 1
if exist %RUN%\last.pth del %RUN%\last.pth
exit /b 0

:failed
echo.
echo !!!!! A step failed. Copy the error above and send it to me, then start run_ddr_comp.bat again.
exit /b 1
