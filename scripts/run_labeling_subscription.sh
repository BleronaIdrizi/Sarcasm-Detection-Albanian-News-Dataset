#!/bin/bash
# Label data/news_sample_v2.csv with the Claude subscription until every row is
# labeled. When a run stops (usage limit, no internet, Mac woke from sleep), it
# waits WAIT_MINUTES and starts again; the label script resumes where it stopped.
#
# Start (from the repository root, in Terminal):
#   caffeinate -is nohup scripts/run_labeling_subscription.sh >/dev/null 2>&1 &
# Status:  scripts/labeling_status.sh
# Stop:    kill $(cat logs/labeling.pid)
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python3.14
IN=data/news_sample_v2.csv
OUT=data/preprocessed_kosovo_news_with_is_sarcasm_v2_claude_subscription.csv
LOG=logs/labeling_news_subscription.log
PIDFILE=logs/labeling.pid
WAIT_MINUTES=${WAIT_MINUTES:-30}
mkdir -p logs

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "Already running (pid $(cat "$PIDFILE")). Not starting a second copy."; exit 1
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"; pkill -P $$ 2>/dev/null' EXIT
trap 'exit 0' TERM INT

while true; do
  echo "=== $(date '+%F %T') run started" >> "$LOG"
  "$PY" -u scripts/label_sarcasm_claude_subscription.py "$IN" "$OUT" --id-col article_id >> "$LOG" 2>&1
  LEFT=$("$PY" -c "import pandas as pd,sys; d=pd.read_csv(sys.argv[1],usecols=['is_sarcasm'],encoding='utf-8-sig'); print(int(d.is_sarcasm.isna().sum()))" "$OUT" 2>/dev/null || echo "?")
  if [ "$LEFT" = "0" ]; then
    echo "=== $(date '+%F %T') ALL ROWS LABELED. Finished." >> "$LOG"; break
  fi
  echo "=== $(date '+%F %T') run stopped, $LEFT rows left. Next try in $WAIT_MINUTES min." >> "$LOG"
  sleep $((WAIT_MINUTES * 60)) &
  wait $!
done
