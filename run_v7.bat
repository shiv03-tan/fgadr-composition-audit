@echo off
REM ======================================================================
REM  CLOEN v7: towards a shortcut-robust grader.
REM  Usage:  conda activate cloen   then   cd C:\Users\d1121\cloen   then   run_v7.bat
REM  Finished runs are skipped; an interrupted run resumes. Send me outputs\tables\ at the end.
REM    1. FGADR only (runs now):  style augmentation (Fourier colour/illumination swap between
REM       filename groups + blur/sharpen/noise) + group x grade sampling
REM         C_sty   : CLOEN (ConvNeXt-T + lesion branch), IRMA/NV up-weighted      3 seeds, ~2 h
REM         A_rfsty : RETFound encoder, grading only                               3 seeds, ~3 h
REM    2. Multi-dataset (only if DDR and APTOS folders exist): + DDR train/valid + APTOS train
REM         C_multi, A_rfmulti                                                    3 seeds each, ~10-15 h
REM       The first epoch is slow: every DDR/APTOS image is cropped and cached once.
REM    3. External tests (IDRiD from your config, DDR test), group probes, tables
REM ======================================================================
setlocal
set NO_ALBUMENTATIONS_UPDATE=1
REM ---- edit these three lines for your PC (no spaces in the paths)
if not defined RETFOUND_CKPT set RETFOUND_CKPT=C:\Research\retfound_q2l\weights\RETFound_mae_meh.pth
if not defined DDR_ROOT set DDR_ROOT=C:\Datasets\DDR
if not defined APTOS_ROOT set APTOS_ROOT=C:\Data\APTOS2019

set STY=data.style.enabled=true loss.seg_weights=[1,1,1,1,3,3]
set RF=model.timm_backbone=vit_large_patch16_224 model.backbone_input=224 model.backbone_ckpt=%RETFOUND_CKPT:\=/%

echo ===== 1. Style augmentation, FGADR only =====
for %%S in (42 7 2026) do (
    call :run C %%S _sty "%STY% data.sampler=group_grade"
    if errorlevel 1 goto :failed
)
if not exist "%RETFOUND_CKPT%" (
    echo [skip] RETFound not found at %RETFOUND_CKPT%
) else (
    for %%S in (42 7 2026) do (
        call :run A %%S _rfsty "%STY% data.sampler=group_grade %RF%"
        if errorlevel 1 goto :failed
    )
)

echo.
echo ===== 2. Multi-dataset training (FGADR + DDR + APTOS) =====
set HAVE_MULTI=1
if not exist "%DDR_ROOT%\DR_grading" (echo [skip] DDR not found at %DDR_ROOT% & set HAVE_MULTI=0)
if not exist "%APTOS_ROOT%\train.csv" (echo [skip] APTOS not found at %APTOS_ROOT% & set HAVE_MULTI=0)
set MULTI=%STY% data.sampler=style_grade data.extra_train=[ddr,aptos] data.samples_per_epoch=2600 paths.ddr_root=%DDR_ROOT% paths.aptos_root=%APTOS_ROOT%
if "%HAVE_MULTI%"=="1" (
    for %%S in (42 7 2026) do (
        call :run C %%S _multi "%MULTI%"
        if errorlevel 1 goto :failed
    )
    if exist "%RETFOUND_CKPT%" (
        for %%S in (42 7 2026) do (
            call :run A %%S _rfmulti "%MULTI% %RF%"
            if errorlevel 1 goto :failed
        )
    )
)

echo.
echo ===== 3. External tests, group probes, tables =====
for %%T in (sty rfsty multi rfmulti) do (
    for %%S in (42 7 2026) do (
        if exist outputs\C_s%%S_%%T\results.json call :ddr outputs\C_s%%S_%%T
        if exist outputs\A_s%%S_%%T\results.json call :ddr outputs\A_s%%S_%%T
    )
)
set RUNS=
for %%T in (sty rfsty multi rfmulti) do (
    for %%S in (42 7 2026) do (
        if exist outputs\C_s%%S_%%T\results.json call set RUNS=%%RUNS%% outputs\C_s%%S_%%T
        if exist outputs\A_s%%S_%%T\results.json call set RUNS=%%RUNS%% outputs\A_s%%S_%%T
    )
)
if defined RUNS (
    python source_probe.py --runs %RUNS% --out outputs\tables\source_probe_v7.csv
    if errorlevel 1 goto :failed
)
python analysis.py
if errorlevel 1 goto :failed
echo.
echo Finished. Send me everything in outputs\tables\ and the TEST lines of this log.
exit /b 0

REM ---- DDR test set (external for FGADR-only runs; same dataset for _multi runs)
:ddr
if not exist "%DDR_ROOT%\DR_grading" exit /b 0
if exist %1\results_ddr.json exit /b 0
python evaluate.py --run %1 --ddr_root %DDR_ROOT% --external_only
exit /b 0

REM ---- train + evaluate one run:  call :run VARIANT SEED TAG "key=value [key=value ...]"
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
echo !!!!! A step failed. Copy the error above and send it to me, then start run_v7.bat again.
echo !!!!! Finished steps are skipped and an interrupted run resumes from its last epoch.
exit /b 1
