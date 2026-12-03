#!/usr/bin/env bash
# Run Researcher/ML idle probes ONLY when Idea A flock is free.
# Usage:
#   scripts/run_agent_idle_probes.sh wait-a1     # block until flock free, then H1/A1
#   scripts/run_agent_idle_probes.sh a1          # try once (flock -n); exit 75 if busy
#   scripts/run_agent_idle_probes.sh a2-sl4      # H2 shortlist=4 arm
#   scripts/run_agent_idle_probes.sh b1          # H5/Idea B volcano panel
#   scripts/run_agent_idle_probes.sh t1          # texture identity micro-wave
#   scripts/run_agent_idle_probes.sh r2|wait-r2  # Researcher FAIL-CLOSED R2 (N=32)
#   scripts/run_agent_idle_probes.sh milestone-shape [TAG]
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
  # --split all required: panel mixes shape_val + shape_train optimize ids
  flock -n "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split all --streams 1 --n 32 --shortlist 8 --idea B \
    --prompt-ids "shape_val:181,shape_val:8,shape_val:14,shape_train:290,shape_val:58,shape_train:463,shape_train:39" \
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

# Researcher 2026-12-04: N=32 R2 on pri-0 FAIL-CLOSED val majors (idle only).
run_r2() {
  local dest="$OUT/amplify_n32/READ_FAILCLOSED_WAVE_R2"
  mkdir -p "$dest"
  record_git "$dest"
  flock -n "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split all --streams 1 --n 32 --shortlist 8 --idea A \
    --prompt-ids "color_val:135,color_val:136,color_val:174,color_val:19,color_val:12,color_val:51,shape_val:83,shape_val:8" \
    --blip-device cpu --device cuda --target-successes 9999 \
    --out "$dest"
}

# ML expand-best: ≤3-prompt shape val micro-wave (~3–4 min) at milestones.
run_milestone_shape() {
  local tag="${1:-MANUAL}"
  local dest="$OUT/amplify_n32/MILESTONE_${tag}_SHAPE_VAL"
  mkdir -p "$dest"
  record_git "$dest"
  flock -n "$LOCK" "$PY" -u src/massive_clear_feat_campaign.py \
    --split val --streams 1 --n 32 --shortlist 8 --idea A \
    --prompt-ids "shape_val:8,shape_val:14,shape_val:83" \
    --max-prompts 3 \
    --blip-device cpu --device cuda --target-successes 9999 \
    --out "$dest"
}

quota_now() {
  python3 -c "import json; print(int(json.load(open('$OUT/status.json')).get('n_success') or 0))" 2>/dev/null || echo 0
}

# Only start idle probes when Idea A quota met OR operator arm-file exists.
# Prevents racing the watchdog's 15s restart gap (would steal CUDA from 5k).
idle_armed() {
  local q
  q="$(quota_now)"
  if [[ -f /tmp/riml_allow_idle_probes ]]; then
    echo "armed via /tmp/riml_allow_idle_probes (quota=$q)"
    return 0
  fi
  if [[ "$q" -ge 5000 ]]; then
    echo "armed via train-quota>=5000 (quota=$q)"
    return 0
  fi
  return 1
}

wait_flock() {
  echo "Waiting for Idea A completion (quota>=5000) OR /tmp/riml_allow_idle_probes — then flock…"
  while true; do
    q="$(quota_now)"
    if idle_armed; then
      if flock -n "$LOCK" true 2>/dev/null; then
        echo "flock free and armed (quota=$q)"
        return 0
      fi
      echo "$(date -u +%FT%TZ) armed but flock busy (quota=$q)"
    else
      echo "$(date -u +%FT%TZ) not armed yet quota=$q/5000 (touch /tmp/riml_allow_idle_probes to pause-A and run probes)"
    fi
    sleep 120
  done
}

cmd="${1:-}"
case "$cmd" in
  wait-a1)
    wait_flock
    run_a1
    ;;
  wait-r2)
    wait_flock
    run_r2
    ;;
  a1) run_a1 || { echo "BUSY or failed (exit $?)"; exit 75; } ;;
  a2-sl4) run_a2_sl4 || exit 75 ;;
  b1) run_b1 || exit 75 ;;
  t1) run_t1 || exit 75 ;;
  r2) run_r2 || { echo "BUSY or failed (exit $?)"; exit 75; } ;;
  milestone-shape) run_milestone_shape "${2:-MANUAL}" || exit 75 ;;
  *)
    echo "usage: $0 {wait-a1|wait-r2|a1|a2-sl4|b1|t1|r2|milestone-shape}"
    exit 2
    ;;
esac
