@echo off
REM ======================================================================
REM  CLOEN v7c: fair baseline for the multi-dataset model (C_multi).
REM  Trains ONLY C_mdata = same data and sampler as C_multi, without style
REM  augmentation (3 seeds, ~5 h each), then tests C_multi and C_mdata on DDR,
REM  runs the group probes, the external audit and the tables.
REM  Start it in the same window where DDR_ROOT and APTOS_ROOT are set.
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1
if not defined DDR_ROOT set DDR_ROOT=C:\Datasets\DDR\DDR-dataset
if not defined APTOS_ROOT set APTOS_ROOT=C:\Data\APTOS2019
if not exist "%DDR_ROOT%\DR_grading" (echo DDR not found at %DDR_ROOT% & exit /b 1)
if not exist "%APTOS_ROOT%\train.csv" (echo APTOS not found at %APTOS_ROOT% & exit /b 1)
set DATA=data.sampler=style_grade data.extra_train=[ddr,aptos] data.samples_per_epoch=2600 paths.ddr_root=%DDR_ROOT% paths.aptos_root=%APTOS_ROOT%

echo ===== 1. C_mdata: same extra data, no style augmentation =====
for %%S in (42 7 2026) do (
    call :run C %%S _mdata "%DATA% loss.seg_weights=[1,1,1,1,3,3]"
    if errorlevel 1 goto :failed
)

echo.
echo ===== 2. DDR test of C_multi and C_mdata =====
for %%T in (multi mdata) do (
    for %%S in (42 7 2026) do (
        if exist outputs\C_s%%S_%%T\results.json if not exist outputs\C_s%%S_%%T\results_ddr.json (
            python evaluate.py --run outputs\C_s%%S_%%T --ddr_root "%DDR_ROOT%" --external_only
            if errorlevel 1 goto :failed
        )
    )
)

echo.
echo ===== 3. Group probes, external audit, tables =====
python source_probe.py --runs outputs\C_s42_multi outputs\C_s7_multi outputs\C_s2026_multi outputs\C_s42_mdata outputs\C_s7_mdata outputs\C_s2026_mdata --out outputs\tables\source_probe_multi.csv
if errorlevel 1 goto :failed
python external_audit.py --runs outputs\C_s42_multi outputs\C_s7_multi outputs\C_s2026_multi outputs\C_s42_mdata outputs\C_s7_mdata outputs\C_s2026_mdata
if errorlevel 1 goto :failed
python undergrade.py
python analysis.py
if errorlevel 1 goto :failed
echo.
echo Finished. Send me outputs\tables\ and the end of this log.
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
echo !!!!! A step failed. Send me the error, then start run_v7c.bat again.
exit /b 1
