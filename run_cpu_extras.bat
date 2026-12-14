@echo off
REM CPU-only extras. Safe to run in a second window while run_dose.bat uses the GPU.
set CUDA_VISIBLE_DEVICES=
python cpu_extras.py sweep  > outputs\cpu_extras_log.txt 2>&1
type outputs\cpu_extras_log.txt
echo Starting feature map on CPU (15-40 min)...
python cpu_extras.py embed >> outputs\cpu_extras_log.txt 2>&1
copy /y outputs\cpu_extras_log.txt outputs\cpu_extras\ >nul
powershell -Command "Compress-Archive -Force outputs\cpu_extras\* outputs\cpu_extras_results.zip"
echo.
echo ALL DONE. Send me outputs\cpu_extras_results.zip
