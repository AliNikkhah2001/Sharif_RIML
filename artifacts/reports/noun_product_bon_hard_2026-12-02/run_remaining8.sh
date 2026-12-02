#!/bin/zsh
set -uo pipefail
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT"
PY=".venv-tto/bin/python"
OUTROOT="artifacts/reports/noun_product_bon_hard_2026-12-02"
N=8
run_one() {
  local pid="$1" text="$2" n1="$3" n2="$4" req="$5"
  local safe=${pid//:/_}
  local OUT="${OUTROOT}_${safe}"
  mkdir -p "$OUT/samples"
  printf '[{"prompt_id":"%s","text":"%s","nouns":["%s","%s"],"required":["%s"]}]\n' \
    "$pid" "$text" "$n1" "$n2" "$req" > "$OUT/prompts.json"
  local tries=0
  while [[ ! -f "$OUT/summary.json" && $tries -lt 10 ]]; do
    tries=$((tries+1))
    echo "=== TRY$tries $pid N=$N samples=$(ls $OUT/samples 2>/dev/null|wc -l|tr -d ' ') $(date -u +%H:%M:%S) ===" | tee -a "$OUTROOT/queue.log"
    "$PY" -u src/noun_min_bon_select.py --n "$N" --no-ir \
      --prompts-json "$OUT/prompts.json" --out "$OUT" >> "$OUT/run.log" 2>&1 || true
    sleep 3
  done
  if [[ -f "$OUT/summary.json" ]]; then
    "$PY" -c "import json;from pathlib import Path;s=json.loads(Path('$OUT/summary.json').read_text());r=s['results'][0];print('DONE', '$pid', f\"dmin={r['delta_noun_min']:+.4f}\", f\"dprod={r['delta_noun_product']:+.4f}\")" | tee -a "$OUTROOT/queue.log"
  else
    echo "FAIL $pid" | tee -a "$OUTROOT/queue.log"
  fi
}
run_one "shape_val:91" "a big tiger and a small kitten" "big tiger" "small kitten" "kitten"
run_one "shape_val:83" "a round cookie and a square tin" "round cookie" "square tin" "square tin"
echo ALL_HARD_DONE | tee -a "$OUTROOT/queue.log"
