#!/bin/bash
# Short status of the subscription labeling run (for checking from the phone).
cd "$(dirname "$0")/.."
LOG=logs/labeling_news_subscription.log
if [ -f logs/labeling.pid ] && kill -0 "$(cat logs/labeling.pid)" 2>/dev/null; then
  if pgrep -f "label_sarcasm_claude_subscription.py" >/dev/null; then echo "STATUS: running (labeling now)"
  else echo "STATUS: running (waiting for usage limit / retry)"; fi
else
  echo "STATUS: NOT running"
fi
echo "now: $(date '+%F %T')"
grep -E "^Saved" "$LOG" 2>/dev/null | tail -1
grep -E "^===|STOPPED|Counts|Error at row" "$LOG" 2>/dev/null | tail -4
