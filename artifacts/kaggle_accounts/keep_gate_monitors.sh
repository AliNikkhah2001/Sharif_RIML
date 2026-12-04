#!/bin/bash
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT" || exit 1
LOG="$ROOT/artifacts/kaggle_accounts/logs/keep_gate_monitors.log"
python3 "$ROOT/artifacts/kaggle_accounts/patch_kaggle_api_host.py" >/dev/null 2>&1 || true
start_one() {
  local pattern="$1"
  local cmd="$2"
  local out="$3"
  if ! pgrep -f "$pattern" >/dev/null; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) restart $pattern" >>"$LOG"
    nohup bash -lc "$cmd" >>"$out" 2>&1 &
  fi
}
while true; do
  # Primary overnight owner: status poll + COMPLETE download/verify + ERROR repush.
  # watch_lane_b kept below
  start_one 'src/watch_lane_b_cyrus_v2.py' \
    'python3 -u src/watch_lane_b_cyrus_v2.py' \
    "$ROOT/artifacts/kaggle_accounts/logs/watch_lane_b_cyrus_v2.nohup"
  start_one 'src/lane_b_early_smoke_monitor.py' \
    'python3 -u src/lane_b_early_smoke_monitor.py' \
    "$ROOT/artifacts/kaggle_accounts/logs/lane_b_early_smoke.nohup"
  start_one 'src/watch_lane_b_cyrus_v2.py' \
    'python3 -u src/watch_lane_b_cyrus_v2.py' \
    "$ROOT/artifacts/kaggle_accounts/logs/watch_lane_b_cyrus_v2.nohup"
  start_one 'src/overnight_gate_supervisor.py' \
    'python3 -u src/overnight_gate_supervisor.py' \
    "$ROOT/artifacts/kaggle_accounts/logs/overnight_gate_supervisor.nohup"
  start_one 'src/watch_gate_until_verified.py' \
    'python3 -u src/watch_gate_until_verified.py' \
    "$ROOT/artifacts/kaggle_accounts/logs/watch_gate_until_verified.nohup"
  start_one 'src/sniff_gate_complete.py' \
    'python3 -u src/sniff_gate_complete.py' \
    "$ROOT/artifacts/kaggle_accounts/logs/sniff_gate_complete.nohup"
  start_one 'src/hourly_gate_monitor.py' \
    'python3 -u src/hourly_gate_monitor.py' \
    "$ROOT/artifacts/kaggle_accounts/logs/hourly_gate_monitor.nohup"
  start_one 'src/poll_gate_until_complete.py' \
    'python3 -u src/poll_gate_until_complete.py' \
    "$ROOT/artifacts/kaggle_accounts/logs/poll_gate_until_complete.nohup"
  # heartbeat status for overnight visibility
  python3 src/kaggle_en0_api.py >"$ROOT/artifacts/gate_overnight_2026-12-03_status.json" 2>/dev/null || true
  sleep 60
done
