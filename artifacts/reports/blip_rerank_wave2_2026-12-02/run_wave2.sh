#!/bin/zsh
set -uo pipefail
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT"
PY=".venv-tto/bin/python"
LOG="artifacts/reports/blip_rerank_wave2_2026-12-02/wave2.log"
mkdir -p artifacts/reports/blip_rerank_wave2_2026-12-02

# Remaining Phase-A prompts not already in completed blip_rerank_* summaries
# Format: tag|prompt_id|text|N
JOBS=(
  'leaf|color_val:193|a yellow leaf and a green butterfly|16'
  'stoplights|color_val:281|Many stoplights flash yellow on a snow covered street.|16'
  'mouse|shape_val:297|The big elephant and the small mouse made an unlikely pair.|16'
  'tiger|shape_val:91|a big tiger and a small kitten|16'
  'tire_rug|texture_val:132|a rubber tire and a fluffy rug|16'
  'bracelet|texture_val:207|a metallic bracelet and a fabric jacket|16'
  'jar|texture_val:30|a plastic container and a glass jar|16'
  'tire_bottle|texture_val:72|a rubber tire and a plastic bottle|16'
)

for spec in "${JOBS[@]}"; do
  IFS='|' read -r tag pid text N <<<"$spec"
  OUT="artifacts/reports/blip_rerank_${tag}_2026-12-02"
  if [[ -f "$OUT/summary.json" ]]; then
    echo "skip_done $tag" | tee -a "$LOG"
    continue
  fi
  mkdir -p "$OUT"
  # Resume retries: MPS may jetsam mid-decode; script resumes existing k*.png
  tries=0
  while [[ ! -f "$OUT/summary.json" && $tries -lt 8 ]]; do
    tries=$((tries + 1))
    ns=$(ls "$OUT/samples"/k*.png 2>/dev/null | wc -l | tr -d ' ')
    echo "=== TRY$tries $tag $pid N=$N samples=$ns $(date -u +%H:%M:%S) ===" | tee -a "$LOG"
    "$PY" -u src/blip_rerank_bon_candidates.py \
      --prompt-id "$pid" --text "$text" --n "$N" --shortlist 8 \
      --out "$OUT" >> "$OUT/run.log" 2>&1 || true
    sleep 3
  done
  if [[ ! -f "$OUT/summary.json" ]]; then
    echo "FAIL $tag after retries" | tee -a "$LOG"
    continue
  fi
  "$PY" -c "import json;from pathlib import Path;s=json.loads(Path('$OUT/summary.json').read_text());print(f\"DONE $tag delta={s['delta_blip_vs_id']:+.3f} id={s['identity']['blip_product']:.3f}->rr={s['pick_blip_rerank']['blip_product']:.3f}\")" \
    | tee -a "$LOG"
done
echo WAVE2_DONE | tee -a "$LOG"
