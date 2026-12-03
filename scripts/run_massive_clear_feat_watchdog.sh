#!/usr/bin/env bash
# Keep Idea-A massive clear-feat campaign alive on local CUDA.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="$ROOT/artifacts/reports/massive_clear_feat_5k_2026-12-03"
LOGDIR="$OUT/logs"
mkdir -p "$LOGDIR"
LOCK=/tmp/riml_massive_clear_feat.lock
PY="$ROOT/.venv/bin/python"

while true; do
  if [[ -f "$OUT/status.json" ]]; then
    n=$(python3 -c "import json; print(json.load(open('$OUT/status.json')).get('n_success',0))" 2>/dev/null || echo 0)
    if [[ "$n" -ge 5000 ]]; then
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) target reached n_success=$n (goal 5000)" | tee -a "$LOGDIR/watchdog.log"
      exit 0
    fi
  fi
  "$PY" scripts/prune_massive_clear_feat_generated.py | tee -a "$LOGDIR/watchdog.log" || true
  LOG="$LOGDIR/campaign_ideaA_$(date -u +%Y%m%dT%H%M%SZ).log"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) launching campaign target=5000 -> $LOG" | tee -a "$LOGDIR/watchdog.log"
  # shortlist=8: H2 falsified sl=4 (TierA mean Δ −0.088); keep N=8 for throughput toward 5k
  flock -n "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split all --streams 8 --n 8 --shortlist 8 --idea A \
    --blip-device cpu --device cuda --target-successes 5000 \
    --out "$OUT" >>"$LOG" 2>&1 || true
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) campaign exited; sleep 15 then restart if needed" | tee -a "$LOGDIR/watchdog.log"
  sleep 15
done
