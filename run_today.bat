@echo off
REM ======================================================================
REM  Everything for today, in order. Start it ONLY after "run_fixed.bat 0" has printed ALL DONE.
REM   1. IDRiD re-check + software versions       (1 min, CPU)
REM   2. QWK correction                            (seconds, CPU)
REM   3. Frozen features of all fold models        (~30-45 min, GPU)
REM   4. Last-layer refitting (DFR)                (~2-5 min, CPU)
REM   5. Fixed-count control, repeats 2 and 3      (~13 h, GPU; runs overnight)
REM  Safe to stop and restart: finished parts are skipped.
REM ======================================================================
set NO_ALBUMENTATIONS_UPDATE=1
if not exist outputs\C_s42_fix304\results.json (
    echo Repeat 1 of the fixed-count control is not finished yet.
    echo Wait until run_fixed.bat 0 prints ALL DONE, then start this again.
    exit /b 1
)
if not exist outputs\mlj mkdir outputs\mlj
copy /y outputs\tables\fixed_log.txt outputs\mlj\fixed_log_repeat1.txt >nul 2>&1

echo ===== 1. IDRiD re-check and versions =====
python check_idrid.py > outputs\mlj\idrid_check.txt 2>&1
python versions.py    > outputs\mlj\versions.txt 2>&1
type outputs\mlj\idrid_check.txt
type outputs\mlj\versions.txt

echo ===== 2. QWK correction =====
python mlj_extras.py qwk > outputs\mlj\mlj_log.txt 2>&1 || goto :failed
type outputs\mlj\mlj_log.txt

echo ===== 3. Frozen features (GPU) =====
python mlj_extras.py features || goto :failed

echo ===== 4. Last-layer refitting =====
python mlj_extras.py dfr >> outputs\mlj\mlj_log.txt 2>&1 || goto :failed
type outputs\mlj\mlj_log.txt

echo.
echo ===== PART 1 DONE. Send me now: outputs\mlj\mlj_log.txt, idrid_check.txt, versions.txt, fixed_log_repeat1.txt =====
echo ===== 5. Fixed-count control, repeats 2 and 3 (overnight) =====
call run_fixed.bat 1 2 || goto :failed
echo.
echo ALL DONE. Tomorrow send me outputs\tables\fixed_log.txt
exit /b 0

:failed
echo.
echo !!!!! A step failed. Copy the error above and send it to me.
exit /b 1
