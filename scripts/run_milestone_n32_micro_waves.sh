#!/usr/bin/env bash
# At Idea A train-quota milestones (2500/3500/4500), briefly pause the 5k bank,
# run the ML shape-val N=32 micro-wave (~3–4 min), then resume Idea A.
# Sources: ML_EXPAND_BEST_SCHEDULE_2026-12-04.md + RESEARCHER_NEXT_BETS_2026-12-04.md
#
# Usage: nohup bash scripts/run_milestone_n32_micro_waves.sh >>/tmp/riml_milestone_n32.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/reports/massive_clear_feat_5k_2026-12-03
LOCK=/tmp/riml_massive_clear_feat.lock
PY=.venv/bin/python
STATE=/tmp/riml_milestone_n32_done.txt
touch "$STATE"

quota_now() {
  python3 -c "import json; print(int(json.load(open('$OUT/status.json')).get('n_success') or 0))" 2>/dev/null || echo 0
}

already_done() {
  grep -qx "$1" "$STATE" 2>/dev/null
}

mark_done() {
  echo "$1" >>"$STATE"
}

pause_watchdog() {
  pkill -f 'scripts/run_massive_clear_feat_watchdog.sh' 2>/dev/null || true
}

resume_watchdog() {
  if ! pgrep -f 'scripts/run_massive_clear_feat_watchdog.sh' >/dev/null; then
    nohup bash scripts/run_massive_clear_feat_watchdog.sh >/tmp/riml_watchdog_relaunch.log 2>&1 &
  fi
}

stop_campaign_graceful() {
  pkill -TERM -f '/.venv/bin/python -u src/massive_clear_feat_campaign.py' 2>/dev/null || true
  for _ in $(seq 1 40); do
    if ! pgrep -f '/.venv/bin/python -u src/massive_clear_feat_campaign.py' >/dev/null; then
      return 0
    fi
    sleep 1
  done
  pkill -KILL -f '/.venv/bin/python -u src/massive_clear_feat_campaign.py' 2>/dev/null || true
}

run_micro() {
  local milestone="$1"
  local dest="$OUT/amplify_n32/MILESTONE_${milestone}_SHAPE_VAL"
  mkdir -p "$dest"
  echo "git=$(git rev-parse --short HEAD) milestone=$milestone" | tee -a "$dest/LAUNCH_META.txt"
  echo "$(date -u +%FT%TZ) START milestone=$milestone -> $dest"
  flock "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split val --streams 1 --n 32 --shortlist 8 --idea A \
    --prompt-ids "shape_val:8,shape_val:14,shape_val:83" \
    --max-prompts 3 \
    --blip-device cpu --device cuda --target-successes 9999 \
    --out "$dest"
  echo "$(date -u +%FT%TZ) DONE milestone=$milestone"
}

for milestone in 2500 3500 4500; do
  while true; do
    q="$(quota_now)"
    if already_done "$milestone"; then
      echo "$(date -u +%FT%TZ) skip milestone=$milestone already done (quota=$q)"
      break
    fi
    if [[ "$q" -ge "$milestone" ]]; then
      echo "$(date -u +%FT%TZ) arming milestone=$milestone at quota=$q"
      pause_watchdog
      stop_campaign_graceful
      run_micro "$milestone" || echo "micro-wave failed milestone=$milestone exit=$?"
      mark_done "$milestone"
      resume_watchdog
      sleep 15
      break
    fi
    echo "$(date -u +%FT%TZ) waiting milestone=$milestone quota=$q"
    sleep 180
  done
done

# After 5k (or if already past), arm Researcher R2 once when flock becomes free via wait-r2 protocol.
if ! already_done "r2_after_5k"; then
  echo "$(date -u +%FT%TZ) waiting for quota>=5000 to run READ_FAILCLOSED_WAVE_R2"
  while [[ "$(quota_now)" -lt 5000 ]]; do
    echo "$(date -u +%FT%TZ) pre-r2 wait quota=$(quota_now)"
    sleep 300
  done
  touch /tmp/riml_allow_idle_probes
  pause_watchdog
  stop_campaign_graceful
  bash scripts/run_agent_idle_probes.sh r2 || echo "r2 failed exit=$?"
  mark_done "r2_after_5k"
  rm -f /tmp/riml_allow_idle_probes
  resume_watchdog
fi

echo "$(date -u +%FT%TZ) all milestones + r2 processed; exiting"
