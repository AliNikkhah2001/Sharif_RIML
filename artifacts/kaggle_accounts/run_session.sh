#!/bin/bash
# 8-hour dual-account Kaggle session manager (live CLI + auto push/download).
set -euo pipefail
ROOT="/Users/alinikkhah/Documents/RIML/Intro"
OUT="$ROOT/artifacts/session_run"
mkdir -p "$OUT"
export PATH="/bin:/usr/bin:/usr/sbin:/sbin:/opt/homebrew/bin:$HOME/.local/bin:$PATH"
cd "$ROOT"
HOURS="${1:-8}"
# Ensure CLI talks to www.kaggle.com/api (api.kaggle.com is often edge-403 here).
/usr/bin/python3 "$ROOT/artifacts/kaggle_accounts/patch_kaggle_api_host.py" >>"$OUT/launcher.log" 2>&1 || true
# Keep Mac awake for the window (+15m buffer)
SECONDS_WINDOW=$(python3 - <<PY
print(int(float("$HOURS") * 3600 + 900))
PY
)
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) session launcher hours=$HOURS window_s=$SECONDS_WINDOW" >>"$OUT/launcher.log"
exec /usr/bin/caffeinate -dimsu -t "$SECONDS_WINDOW" \
  "$ROOT/.venv/bin/python" -u "$ROOT/artifacts/kaggle_accounts/session_manager.py" run --hours "$HOURS" \
  2>>"$OUT/session.stderr.log"
