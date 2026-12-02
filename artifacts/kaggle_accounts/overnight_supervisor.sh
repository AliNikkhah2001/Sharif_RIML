#!/bin/bash
# Keep the Kaggle orchestrator alive for 12 hours; restart on crash.
set -u
ROOT="/Users/alinikkhah/Documents/RIML/Intro"
OUT="$ROOT/artifacts/overnight_run"
mkdir -p "$OUT"
export PATH="/bin:/usr/bin:/usr/sbin:/sbin:/opt/homebrew/bin:$HOME/.local/bin:$PATH"
cd "$ROOT"
# 12h + 15m buffer
SECONDS_WINDOW=$((12 * 3600 + 900))
DEADLINE=$(( $(date +%s) + SECONDS_WINDOW ))
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) supervisor start deadline_epoch=$DEADLINE window_s=$SECONDS_WINDOW" >>"$OUT/supervisor.log"
/usr/bin/caffeinate -dimsu -t "$SECONDS_WINDOW" &
CAFFEINE_PID=$!
trap 'kill $CAFFEINE_PID 2>/dev/null || true' EXIT

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launching orchestrator" >>"$OUT/supervisor.log"
  # Do not reuse a stale shorter deadline from a prior run.
  env -u ORCH_REUSE_DEADLINE \
    "$ROOT/.venv/bin/python" -u "$ROOT/artifacts/kaggle_accounts/overnight_orchestrator.py" \
    >>"$OUT/orchestrator.stdout.log" 2>&1
  code=$?
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) orchestrator exited code=$code" >>"$OUT/supervisor.log"
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE" ]; then
    break
  fi
  # Back off longer on repeated auth failures
  sleep 60
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) supervisor done" >>"$OUT/supervisor.log"
