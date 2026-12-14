@echo off
python dedup_eval.py > outputs\tables\dedup_eval_log.txt 2>&1
type outputs\tables\dedup_eval_log.txt
echo Send me outputs\tables\dedup_eval_log.txt
