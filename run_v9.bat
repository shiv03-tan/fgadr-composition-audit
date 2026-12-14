@echo off
REM CLOEN v9: score-level analysis of the CV predictions (review response).
REM About 5 minutes. Reads saved predictions only; trains nothing.
set NO_ALBUMENTATIONS_UPDATE=1
python cv_scores.py > outputs\tables\cv_scores_log.txt 2>&1
type outputs\tables\cv_scores_log.txt
echo.
echo Send me: outputs\tables\cv_scores_log.txt and outputs\figures\fig_psev.png
