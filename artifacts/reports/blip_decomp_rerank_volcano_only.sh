#!/bin/bash
set -u
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT"
PY="$ROOT/.venv-tto/bin/python"
OUT="artifacts/reports/blip_decomp_rerank_volcano_n32_2026-12-02"
LOG="$ROOT/artifacts/reports/blip_decomp_rerank_driver.log"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) volcano_only_start" >>"$LOG"
n=0
while [[ ! -f "$OUT/summary.json" ]]; do
  n=$((n+1))
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) RUN $OUT chunk$n max_new=1" >>"$LOG"
  "$PY" -u src/blip_decomp_rerank_existing.py \
    --samples "artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples" \
    --out "$OUT" --prompt-id "shape_val:181" \
    --text "a pyramidal mountain and a conical volcano" \
    --questions "a volcano?" "a conical volcano?" "a cone-shaped mountain?" "is the volcano conical?" \
    --max-new 1 >>"$OUT/run.log" 2>&1
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)   rc=$?" >>"$LOG"
  sleep 1
  [[ $n -gt 80 ]] && { echo "FAIL" >>"$LOG"; exit 1; }
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) status $OUT true" >>"$LOG"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DRIVER_DONE" >>"$LOG"
