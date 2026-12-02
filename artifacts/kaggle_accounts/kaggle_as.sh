#!/usr/bin/env bash
set -euo pipefail
acct="${1:?primary|secondary}"; shift
# Clear OAuth env so account-specific creds win.
unset KAGGLE_API_TOKEN || true
# api.kaggle.com is edge-blocked on some networks; kagglesdk PROD is patched to
# https://www.kaggle.com/api (see site-packages/kagglesdk/kaggle_env.py).
case "$acct" in
  primary)
    # Prefer OAuth access token (legacy kaggle.json key often 401s via www API).
    if [[ -f "$HOME/.kaggle/accounts/primary/access_token" ]]; then
      export KAGGLE_API_TOKEN="$(tr -d '\n\r' < "$HOME/.kaggle/accounts/primary/access_token")"
      unset KAGGLE_USERNAME KAGGLE_KEY || true
    elif [[ -f "$HOME/.kaggle/access_token" ]]; then
      export KAGGLE_API_TOKEN="$(tr -d '\n\r' < "$HOME/.kaggle/access_token")"
      unset KAGGLE_USERNAME KAGGLE_KEY || true
    elif [[ -f "$HOME/.kaggle/kaggle.json" ]]; then
      user=$(python3 -c "import json;print(json.load(open('$HOME/.kaggle/kaggle.json'))['username'])")
      key=$(python3 -c "import json;print(json.load(open('$HOME/.kaggle/kaggle.json'))['key'])")
      export KAGGLE_USERNAME="$user"
      export KAGGLE_KEY="$key"
      unset KAGGLE_API_TOKEN || true
    fi
    ;;
  secondary)
    tok="$HOME/.kaggle/accounts/secondary/access_token"
    [[ -f "$tok" ]] || { echo "missing token: $tok" >&2; exit 1; }
    export KAGGLE_API_TOKEN="$(tr -d '\n\r' < "$tok")"
    # Do not leak primary username/key into secondary calls.
    unset KAGGLE_USERNAME KAGGLE_KEY || true
    ;;
  *) echo "account must be primary|secondary" >&2; exit 1;;
esac
echo "[kaggle_as] account=$acct" >&2
exec kaggle "$@"
