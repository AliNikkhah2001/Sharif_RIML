#!/usr/bin/env bash
# Run Researcher/ML idle probes ONLY when Idea A flock is free.
# Usage:
#   scripts/run_agent_idle_probes.sh wait-a1     # block until flock free, then H1/A1
#   scripts/run_agent_idle_probes.sh a1          # try once (flock -n); exit 75 if busy
#   scripts/run_agent_idle_probes.sh a2-sl4      # H2 shortlist=4 arm
#   scripts/run_agent_idle_probes.sh b1          # H5/Idea B volcano panel
#   scripts/run_agent_idle_probes.sh t1          # texture identity micro-wave
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/reports/massive_clear_feat_5k_2026-12-03
LOCK=/tmp/riml_massive_clear_feat.lock
PY=.venv/bin/python
PANEL_JSON="$OUT/analysis/H1_N32_PANEL_2026-12-03.json"
OVERLAY="$OUT/configs/attribute_slots_overlay.json"

panel_csv() {
  "$PY" -c "import json; print(json.load(open('$PANEL_JSON'))['prompt_ids_csv'])"
}

record_git() {
  echo "git=$(git rev-parse --short HEAD) status_ts=$(python3 -c "import json; print(json.load(open('$OUT/status.json')).get('ts'))")" \
    | tee -a "$1/LAUNCH_META.txt"
}

run_a1() {
  local dest="$OUT/amplify_n32/READ_FAILCLOSED_WAVE"
  mkdir -p "$dest"
  record_git "$dest"
  local ids
  ids="$(panel_csv)"
  echo "H1/A1 panel: $ids"
  flock -n "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split all --streams 1 --n 32 --shortlist 8 --idea A \
    --prompt-ids "$ids" \
    --blip-device cpu --device cuda --target-successes 9999 \
    --out "$dest"
}

run_a2_sl4() {
  local dest="$OUT/amplify_n32/SHORTLIST4"
  mkdir -p "$dest"
  record_git "$dest"
  local ids
  ids="$(panel_csv)"
  flock -n "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split all --streams 1 --n 32 --shortlist 4 --idea A \
    --prompt-ids "$ids" \
    --blip-device cpu --device cuda --target-successes 9999 \
    --out "$dest"
}

run_b1() {
  local dest="$OUT/ideaB_volcano_overlay"
  mkdir -p "$dest"
  record_git "$dest"
  flock -n "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split val --streams 1 --n 32 --shortlist 8 --idea B \
    --prompt-ids "shape_val:181,shape_val:8,shape_val:14" \
    --overlay-json "$OVERLAY" \
    --blip-device cpu --device cuda --target-successes 9999 \
    --out "$dest"
}

run_t1() {
  local dest="$OUT/amplify_n32/TEXTURE_IDENTITY"
  mkdir -p "$dest"
  record_git "$dest"
  flock -n "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split all --streams 1 --n 32 --shortlist 8 --idea A \
    --prompt-ids "texture_train:694,texture_train:139,texture_train:34,texture_train:312,texture_train:556,texture_val:207" \
    --blip-device cpu --device cuda --target-successes 9999 \
    --out "$dest"
}

wait_flock() {
  echo "Waiting for flock $LOCK (Idea A must finish/pause; do not kill campaign manually unless intentional)…"
  while ! flock -n "$LOCK" true 2>/dev/null; do
    if pgrep -f massive_clear_feat_campaign.py >/dev/null; then
      q=$(python3 -c "import json; print(json.load(open('$OUT/status.json')).get('n_success'))" 2>/dev/null || echo '?')
      echo "$(date -u +%FT%TZ) still busy quota=$q"
    else
      echo "$(date -u +%FT%TZ) no campaign PID but lock held; waiting"
    fi
    sleep 120
  done
  echo "flock free"
}

cmd="${1:-}"
case "$cmd" in
  wait-a1)
    wait_flock
    run_a1
    ;;
  a1) run_a1 || { echo "BUSY or failed (exit $?)"; exit 75; } ;;
  a2-sl4) run_a2_sl4 || exit 75 ;;
  b1) run_b1 || exit 75 ;;
  t1) run_t1 || exit 75 ;;
  *)
    echo "usage: $0 {wait-a1|a1|a2-sl4|b1|t1}"
    exit 2
    ;;
esac
