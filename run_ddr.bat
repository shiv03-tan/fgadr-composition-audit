@echo off
REM ======================================================================
REM  DDR planted-cue experiment, grading-only model (variant A), seed 42.
REM  25 runs: no cue / cue on all images, and cue with share 0, 50, 100 %.
REM  Start AFTER run_dose.bat has finished (needs the GPU). Safe to stop and restart.
REM  Step 1 (CPU, can run any time):  python make_ddr_sim.py  then  python make_ddr_splits.py
REM ======================================================================
setlocal enabledelayedexpansion
set NO_ALBUMENTATIONS_UPDATE=1
if not exist ddr_sim\ids.csv (python make_ddr_sim.py || goto :failed)
if not exist splits\dsim_s100\fold4.csv (python make_ddr_splits.py || goto :failed)
for %%K in (0 1 2 3 4) do (
    call :run _dsimN%%K nocue splits/dsim/fold%%K.csv || goto :failed
    call :run _dsimC%%K cue splits/dsim/fold%%K.csv || goto :failed
)
for %%S in (0 50 100) do (
    for %%K in (0 1 2 3 4) do (
        call :run _dsimS%%S_%%K cue splits/dsim_s%%S/fold%%K.csv || goto :failed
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
set ARGS=--variant A --seed 42 --tag %1 --set paths.fgadr_root=ddr_sim/%2 paths.split_csv=%3 paths.cache_dir=cache_dsim_%2 paths.idrid_root=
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
echo !!!!! A step failed. Copy the error above and send it to me, then start run_ddr.bat again.
exit /b 1
