#!/bin/zsh
set -euo pipefail
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT"
PY=".venv-tto/bin/python"
LOGROOT="artifacts/reports/noun_product_bon_hard_2026-12-02"
PROMPTS=(
  'shape_val:96|a big elephant and a small cricket|big elephant|small cricket|cricket'
  'shape_val:91|a big tiger and a small kitten|big tiger|small kitten|kitten'
  'shape_val:83|a round cookie and a square tin|round cookie|square tin|square tin'
)
N=12
for spec in "${PROMPTS[@]}"; do
  IFS='|' read -r pid text n1 n2 req <<<"$spec"
  safe=${pid//:/_}
  OUT="${LOGROOT}_${safe}"
  mkdir -p "$OUT"
  if [ -f "$OUT/summary.json" ]; then
    echo "skip_done $pid" | tee -a "$LOGROOT/queue.log"
    continue
  fi
  printf '[{"prompt_id":"%s","text":"%s","nouns":["%s","%s"],"required":["%s"]}]\n' "$pid" "$text" "$n1" "$n2" "$req" > "$OUT/prompts.json"
  echo "=== START $pid N=$N $(date -u +%H:%M:%S) ===" | tee -a "$LOGROOT/queue.log"
  "$PY" -u src/noun_min_bon_select.py --n "$N" --no-ir \
    --prompts-json "$OUT/prompts.json" --out "$OUT" \
    >> "$OUT/run.log" 2>&1
  echo "=== DONE $pid ===" | tee -a "$LOGROOT/queue.log"
  "$PY" -c "import json;from pathlib import Path;s=json.loads(Path('$OUT/summary.json').read_text());r=s['results'][0];print(f\"  d_nmin={r['delta_noun_min']:+.4f} d_nprod={r['delta_noun_product']:+.4f} kmin={r['pick_noun_min']['k']} kprod={r['pick_noun_product']['k']}\")" | tee -a "$LOGROOT/queue.log"
done
echo ALL_HARD_DONE | tee -a "$LOGROOT/queue.log"
