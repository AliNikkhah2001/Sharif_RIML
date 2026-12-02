#!/usr/bin/env bash
# One OS process per prompt so MPS fully releases between BLIP/SD swaps.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/artifacts/reports/method_comparison_2026-12-02}"
PY="$ROOT/.venv-tto/bin/python"
N="${N:-12}"
SHORTLIST="${SHORTLIST:-6}"
LOG="$OUT/run_driver.log"
mkdir -p "$OUT"
cd "$ROOT"
exec >>"$LOG" 2>&1
echo "=== driver start $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
PROMPTS=$("$PY" -u src/build_method_comparison_report.py --list-prompts)
echo "prompts:"
echo "$PROMPTS"
echo "$PROMPTS" | while IFS= read -r pid; do
  [ -z "$pid" ] && continue
  echo "=== process $pid ==="
  if ! "$PY" -u src/build_method_comparison_report.py --n "$N" --shortlist "$SHORTLIST" --only-prompt "$pid"; then
    echo "FAILED $pid"
  fi
done
echo "=== finalize ==="
"$PY" -u src/build_method_comparison_report.py --finalize-only
echo "=== driver done $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
