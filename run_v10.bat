@echo off
REM CLOEN v10: verify the 53 near-duplicate pairs (about 1 minute).
set NO_ALBUMENTATIONS_UPDATE=1
python dup_check.py > outputs\tables\dup_check_log.txt 2>&1
type outputs\tables\dup_check_log.txt
echo.
echo Send me: outputs\tables\dup_check_log.txt and outputs\figures\fig_psev.pdf
echo Look at outputs\figures\duplicates_sheet.png yourself; do not send it (FGADR licence).
