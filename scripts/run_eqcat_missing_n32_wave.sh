#!/usr/bin/env bash
# One-shot: N=32 clear-feat on Equal-cat seed-grid prompt_ids that lack a bank success.
# Pauses Idea A briefly (~10–20 min), then resumes watchdog.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/reports/massive_clear_feat_5k_2026-12-03/amplify_n32/EQCAT_MISSING_N32
LOCK=/tmp/riml_massive_clear_feat.lock
PY=.venv/bin/python
IDS="color_val:134,color_val:193,shape_val:181,shape_val:297,shape_val:96,texture_val:132,texture_val:15,texture_val:207,texture_val:30"

mkdir -p "$OUT"
echo "git=$(git rev-parse --short HEAD) start=$(date -u +%FT%TZ)" | tee "$OUT/LAUNCH_META.txt"

echo "$(date -u +%FT%TZ) pause watchdog + stop Idea A for EQCAT_MISSING_N32"
pkill -f 'scripts/run_massive_clear_feat_watchdog.sh' 2>/dev/null || true
pkill -TERM -f '/.venv/bin/python -u src/massive_clear_feat_campaign.py' 2>/dev/null || true
for _ in $(seq 1 40); do
  pgrep -f '/.venv/bin/python -u src/massive_clear_feat_campaign.py' >/dev/null || break
  sleep 1
done
pkill -KILL -f '/.venv/bin/python -u src/massive_clear_feat_campaign.py' 2>/dev/null || true

flock "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
  --split val --streams 1 --n 32 --shortlist 8 --idea A \
  --prompt-ids "$IDS" \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out "$OUT" \
  | tee -a "$OUT/run.log"

echo "$(date -u +%FT%TZ) EQCAT wave done; resume watchdog"
if ! pgrep -f 'scripts/run_massive_clear_feat_watchdog.sh' >/dev/null; then
  nohup bash scripts/run_massive_clear_feat_watchdog.sh >/tmp/riml_watchdog_relaunch.log 2>&1 &
fi
echo "$(date -u +%FT%TZ) resumed" | tee -a "$OUT/LAUNCH_META.txt"
