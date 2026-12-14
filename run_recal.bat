@echo off
REM Threshold recalibration on the repeated CV (about 1 minute, reads saved predictions only).
python recal.py > outputs\tables\recal_log.txt 2>&1
type outputs\tables\recal_log.txt
echo Send me outputs\tables\recal_log.txt
