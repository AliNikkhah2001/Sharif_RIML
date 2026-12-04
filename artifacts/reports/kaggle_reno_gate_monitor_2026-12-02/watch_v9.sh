#!/bin/bash
set -u
ROOT="/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
cd "$ROOT"
AS="$ROOT/artifacts/kaggle_accounts/kaggle_as.sh"
LOG="$ROOT/artifacts/reports/kaggle_reno_gate_monitor_2026-12-02/watch_v9.log"
for i in $(seq 1 80); do
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) poll $i ===" >>"$LOG"
  for pair in tertiary:cyrusgreatpowerful/reno-short-multireward-gate-v1 tertiary:cyrusgreatpowerful/riml-clear-feat-longrun-10h-v1 quaternary:meysamaghili425354/riml-clear-feat-longrun-10h-v1; do
    slot=${pair%%:*}; ref=${pair#*:}
    st=$("$AS" "$slot" kernels status "$ref" 2>/dev/null | tail -1)
    echo "$ref $st" >>"$LOG"
  done
  "$AS" tertiary kernels logs cyrusgreatpowerful/reno-short-multireward-gate-v1 >"$ROOT/artifacts/reports/kaggle_reno_gate_monitor_2026-12-02/cyrus_gate_watch.txt" 2>&1 || true
  if rg -q "protobuf_runtime_ok|ModuleNotFound|load_failed|No module named|scores.json|prompt_id|HPSLoss|ERROR|VersionError" "$ROOT/artifacts/reports/kaggle_reno_gate_monitor_2026-12-02/cyrus_gate_watch.txt" 2>/dev/null; then
    echo "HIT" >>"$LOG"
    rg -n "protobuf_runtime_ok|ModuleNotFound|load_failed|No module named|scores|prompt_id|HPS|ERROR|VersionError|clip|SD-Turbo|Downloading" "$ROOT/artifacts/reports/kaggle_reno_gate_monitor_2026-12-02/cyrus_gate_watch.txt" | tail -30 >>"$LOG"
  fi
  # stop if COMPLETE
  if echo "$st" | rg -q COMPLETE; then echo COMPLETE_SEEN >>"$LOG"; fi
  sleep 90
done
echo DONE_WATCH >>"$LOG"
