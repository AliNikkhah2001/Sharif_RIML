#!/usr/bin/env bash
# Run kaggle for a named account with Wi-Fi (en0) IP_BOUND_IF binding.
# Prefer src/run_kaggle_via_en0.py (large SaveKernel-safe). Falls back to
# CONNECT proxy only if the Python wrapper is missing.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WRAP="$ROOT/src/run_kaggle_via_en0.py"
python3 "$ROOT/artifacts/kaggle_accounts/patch_kaggle_api_host.py" >/dev/null 2>&1 || true
if [[ -f "$WRAP" ]]; then
  exec python3 "$WRAP" "$@"
fi
# Fallback: local CONNECT proxy (can drop large pushes).
PROXY_PORT="${RIML_EN0_PROXY_PORT:-18080}"
PROXY_URL="http://127.0.0.1:${PROXY_PORT}"
LOG="$ROOT/artifacts/kaggle_accounts/logs/en0_https_proxy.log"
if ! curl -sS --max-time 2 -x "$PROXY_URL" https://api.ipify.org >/dev/null 2>&1; then
  nohup python3 "$ROOT/src/en0_https_proxy.py" --port "$PROXY_PORT" >>"$LOG" 2>&1 &
  sleep 1
fi
export HTTPS_PROXY="$PROXY_URL" HTTP_PROXY="$PROXY_URL" https_proxy="$PROXY_URL" http_proxy="$PROXY_URL"
export NO_PROXY="127.0.0.1,localhost" no_proxy="$NO_PROXY"
exec bash "$ROOT/artifacts/kaggle_accounts/kaggle_as.sh" "$@"
