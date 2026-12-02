#!/bin/zsh
set -uo pipefail
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT"
PY=".venv-tto/bin/python"
OUTROOT="artifacts/reports/noun_product_bon_hard_2026-12-02"
N=12

run_with_resume() {
  local pid="$1" text="$2" n1="$3" n2="$4" req="$5"
  local safe=${pid//:/_}
  local OUT="${OUTROOT}_${safe}"
  mkdir -p "$OUT"
  printf '[{"prompt_id":"%s","text":"%s","nouns":["%s","%s"],"required":["%s"]}]\n' \
    "$pid" "$text" "$n1" "$n2" "$req" > "$OUT/prompts.json"
  local tries=0
  while [[ ! -f "$OUT/summary.json" && $tries -lt 8 ]]; do
    tries=$((tries + 1))
    echo "=== TRY $tries $pid $(date -u +%H:%M:%S) samples=$(ls "$OUT/samples" 2>/dev/null | wc -l | tr -d ' ') ===" \
      | tee -a "$OUTROOT/queue.log"
    "$PY" -u src/noun_min_bon_select.py --n "$N" --no-ir \
      --prompts-json "$OUT/prompts.json" --out "$OUT" >> "$OUT/run.log" 2>&1 || true
    sleep 2
  done
  if [[ -f "$OUT/summary.json" ]]; then
    "$PY" -c "import json;from pathlib import Path;s=json.loads(Path(r'$OUT/summary.json').read_text());r=s['results'][0];print(f\"DONE $pid dmin={r['delta_noun_min']:+.4f} dprod={r['delta_noun_product']:+.4f} kmin={r['pick_noun_min']['k']} kprod={r['pick_noun_product']['k']}\")" \
      | tee -a "$OUTROOT/queue.log"
  else
    echo "FAIL $pid after retries" | tee -a "$OUTROOT/queue.log"
  fi
}

run_with_resume "shape_val:91" "a big tiger and a small kitten" "big tiger" "small kitten" "kitten"
run_with_resume "shape_val:83" "a round cookie and a square tin" "round cookie" "square tin" "square tin"
echo ALL_HARD_DONE | tee -a "$OUTROOT/queue.log"
