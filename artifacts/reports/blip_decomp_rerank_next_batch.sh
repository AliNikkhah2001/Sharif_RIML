#!/bin/bash
set -u
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT"
PY="$ROOT/.venv-tto/bin/python"
LOG="$ROOT/artifacts/reports/blip_decomp_rerank_driver.log"
run_job() {
  local samples="$1" out="$2" pid="$3" text="$4"; shift 4
  mkdir -p "$out"
  local n=0
  while [[ ! -f "$out/summary.json" ]]; do
    n=$((n+1))
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) RUN $out chunk$n" >>"$LOG"
    "$PY" -u src/blip_decomp_rerank_existing.py \
      --samples "$samples" --out "$out" --prompt-id "$pid" --text "$text" \
      --questions "$@" --max-new 1 >>"$out/run.log" 2>&1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)   rc=$?" >>"$LOG"
    sleep 1
    [[ $n -gt 80 ]] && return 1
  done
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) status $out true" >>"$LOG"
}
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) next_batch_start" >>"$LOG"
run_job \
  "artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples" \
  "artifacts/reports/blip_decomp_rerank_jar_n32_2026-12-02" \
  "texture_val:30" "a plastic container and a glass jar" \
  "a glass jar?" "a jar?" "is there glass?" "a plastic container?"
run_job \
  "artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples" \
  "artifacts/reports/blip_decomp_rerank_bracelet_n32_2026-12-02" \
  "texture_val:207" "a metallic bracelet and a fabric jacket" \
  "a metallic bracelet?" "a bracelet?" "a fabric jacket?" "a jacket?"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DRIVER_DONE_NEXT" >>"$LOG"
