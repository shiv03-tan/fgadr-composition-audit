@echo off
REM DDR planted-cue: two more seeds (7, 2026) for "no cue" and "cue, all images". 20 runs, ~4-5 h.
setlocal enabledelayedexpansion
set NO_ALBUMENTATIONS_UPDATE=1
for %%S in (7 2026) do (
    for %%K in (0 1 2 3 4) do (
        call :run %%S _dsimN%%K nocue %%K || goto :failed
        call :run %%S _dsimC%%K cue %%K || goto :failed
    )
)
python ddr_summary.py > outputs\tables\ddr_log.txt 2>&1
type outputs\tables\ddr_log.txt
echo.
echo ALL DONE. Send me outputs\tables\ddr_log.txt
exit /b 0

:run
set RUN=outputs\A_s%1%2
if exist %RUN%\results.json (echo [skip] %RUN% & exit /b 0)
echo.
echo ===== %RUN%: training  (%date% %time%) =====
set ARGS=--variant A --seed %1 --tag %2 --set paths.fgadr_root=ddr_sim/%3 paths.split_csv=splits/dsim/fold%4.csv paths.cache_dir=cache_dsim_%3 paths.idrid_root=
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
echo !!!!! A step failed. Copy the error above and send it to me, then start run_ddr_seeds.bat again.
exit /b 1
