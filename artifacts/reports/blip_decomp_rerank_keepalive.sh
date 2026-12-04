#!/bin/bash
# KeepAlive chunked decomp re-rank (max-new=1) until both summaries exist.
set -u
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT"
PY="$ROOT/.venv-tto/bin/python"
LOG="$ROOT/artifacts/reports/blip_decomp_rerank_driver.log"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) keepalive_start" >>"$LOG"

run_job() {
  local samples="$1" out="$2" pid="$3" text="$4"
  shift 4
  local qs=("$@")
  mkdir -p "$out"
  local n=0
  while [[ ! -f "$out/summary.json" ]]; do
    n=$((n + 1))
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) RUN $out chunk$n max_new=1" >>"$LOG"
    "$PY" -u src/blip_decomp_rerank_existing.py \
      --samples "$samples" --out "$out" \
      --prompt-id "$pid" --text "$text" \
      --questions "${qs[@]}" --max-new 1 \
      >>"$out/run.log" 2>&1
    local rc=$?
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)   rc=$rc" >>"$LOG"
    sleep 1
    if [[ $n -gt 80 ]]; then
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) FAIL too_many_chunks $out" >>"$LOG"
      return 1
    fi
  done
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) status $out true" >>"$LOG"
}

run_job \
  "artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples" \
  "artifacts/reports/blip_decomp_rerank_cricket_n32_2026-12-02" \
  "shape_val:96" \
  "a big elephant and a small cricket" \
  "a cricket?" "an insect?" "a small insect?" "is there a cricket?"

run_job \
  "artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples" \
  "artifacts/reports/blip_decomp_rerank_volcano_n32_2026-12-02" \
  "shape_val:181" \
  "a pyramidal mountain and a conical volcano" \
  "a volcano?" "a conical volcano?" "a cone-shaped mountain?" "is the volcano conical?"

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DRIVER_DONE" >>"$LOG"
