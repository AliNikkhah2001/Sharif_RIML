#!/usr/bin/env bash
# After Idea A train-quota hits 5000, decode the Equal-cat 180 seed grid with
# clear-feat BoN (SD-Turbo×N → CLIP → BLIP slot-product) and stage adapter dirs.
#
# Fence: this is NOT the joint ReNO teacher protocol. It is an experimental
# decode policy for movement toward sealed Equal-cat scoring. Official BLIP-VQA
# still requires CUDA via equal_cat_blip_vqa_followon.py --print-score-command.
# Do not claim >0.6135 until that scorer returns a mean.
#
# Usage:
#   nohup bash scripts/run_equal_cat_clearfeat_decode_after_5k.sh >>/tmp/riml_eqcat_decode.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT_BANK=artifacts/reports/massive_clear_feat_5k_2026-12-03
DECODE_OUT=artifacts/reports/equal_cat_clearfeat_decode_180_2026-12-04
LOCK=/tmp/riml_massive_clear_feat.lock
PY=.venv/bin/python
STATUS="$OUT_BANK/status.json"

quota_now() {
  python3 -c "import json; print(int(json.load(open('$STATUS')).get('n_success') or 0))" 2>/dev/null || echo 0
}

echo "$(date -u +%FT%TZ) waiting for train-quota>=5000 before Equal-cat clear-feat decode"
while [[ "$(quota_now)" -lt 5000 ]]; do
  echo "$(date -u +%FT%TZ) quota=$(quota_now)/5000"
  sleep 300
done

mkdir -p "$DECODE_OUT"
# Skip re-decode if an early/full adapter stage already produced all three categories.
if ls "$DECODE_OUT"/adapter_color_* >/dev/null 2>&1 \
  && ls "$DECODE_OUT"/adapter_shape_* >/dev/null 2>&1 \
  && ls "$DECODE_OUT"/adapter_texture_* >/dev/null 2>&1; then
  echo "$(date -u +%FT%TZ) adapters already present; skipping BoN decode" | tee -a "$DECODE_OUT/LAUNCH_META.txt"
else
  echo "$(date -u +%FT%TZ) quota met; pausing Idea A watchdog for decode window"
  pkill -f 'scripts/run_massive_clear_feat_watchdog.sh' 2>/dev/null || true
  pkill -TERM -f '/.venv/bin/python -u src/massive_clear_feat_campaign.py' 2>/dev/null || true
  sleep 5
  pkill -KILL -f '/.venv/bin/python -u src/massive_clear_feat_campaign.py' 2>/dev/null || true

  echo "git=$(git rev-parse --short HEAD) start=$(date -u +%FT%TZ)" | tee -a "$DECODE_OUT/LAUNCH_META.txt"

  # Unique prompt_ids in the 180 grid (15 prompts × 12 seeds → generate per prompt with N=32 once,
  # then the Python helper expands/copies per seed with documented policy).
  flock "$LOCK" "$PY" -u src/equal_cat_clearfeat_decode_180.py \
    --seed-grid artifacts/equal_cat_blip_vqa_followon/seed_grid.json \
    --out "$DECODE_OUT" \
    --n 32 --shortlist 8 \
    --device cuda --blip-device cpu \
    --not-equal-cat-until-official-score

  echo "$(date -u +%FT%TZ) decode finished; see $DECODE_OUT/REPORT.md"
fi
echo "Next: run printed CUDA BLIP_vqa commands from REPORT.md (or equal_cat_blip_vqa_followon --print-score-command)."

# After adapter dirs exist, print and attempt official CUDA BLIP-VQA per category.
# Fence: only promote if mean > 0.6135 AND Read audit.
echo "$(date -u +%FT%TZ) AUTO_OFFICIAL_BLIP: printing score commands"
"$PY" src/equal_cat_blip_vqa_followon.py --print-score-command | tee "$DECODE_OUT/OFFICIAL_BLIP_COMMANDS.sh" || true
for d in "$DECODE_OUT"/adapter_color_* "$DECODE_OUT"/adapter_shape_* "$DECODE_OUT"/adapter_texture_*; do
  [[ -d "$d" ]] || continue
  OUT_ABS=$(readlink -f "$d")
  echo "$(date -u +%FT%TZ) scoring $OUT_ABS"
  RUNNER="$d/run_official_blip.sh"
  sed "s|<OUT>|$OUT_ABS|g" "$DECODE_OUT/OFFICIAL_BLIP_COMMANDS.sh" >"$RUNNER"
  chmod +x "$RUNNER"
  if bash "$RUNNER" >"$d/blip_vqa_stdout.txt" 2>"$d/blip_vqa_stderr.txt"; then
    echo "BLIP_OK $d" | tee -a "$DECODE_OUT/LAUNCH_META.txt"
  else
    echo "BLIP_FAIL $d" | tee -a "$DECODE_OUT/LAUNCH_META.txt"
  fi
done
echo "$(date -u +%FT%TZ) AUTO_OFFICIAL_BLIP done; inspect category means before any >0.6135 claim"
