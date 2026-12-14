@echo off
REM CLOEN v8: compute cost (parameters, GPU memory, training and inference time).
REM About 5 minutes. Does not touch any trained model or result.
set NO_ALBUMENTATIONS_UPDATE=1
python profile_compute.py
if errorlevel 1 (echo FAILED & exit /b 1)
echo.
echo Done. Send me outputs\tables\compute.csv
