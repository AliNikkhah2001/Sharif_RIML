#!/bin/bash
set -euo pipefail
ROOT="/Users/alinikkhah/Documents/RIML/Intro"
OUT="$ROOT/artifacts/overnight_run"
mkdir -p "$OUT"
export PATH="/bin:/usr/bin:/usr/sbin:/sbin:/opt/homebrew/bin:$HOME/.local/bin:$PATH"
cd "$ROOT"
# Prevent idle sleep for ~10.5 hours while orchestrator runs
exec /usr/bin/caffeinate -dimsu -t 37800 \
  "$ROOT/.venv/bin/python" -u "$ROOT/artifacts/kaggle_accounts/overnight_orchestrator.py" \
  >>"$OUT/orchestrator.log" 2>&1
