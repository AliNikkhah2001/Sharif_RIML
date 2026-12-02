#!/usr/bin/env bash
set -euo pipefail
acct="${1:?primary|secondary|tertiary|quaternary|<slot>}"; shift
# Clear OAuth env so account-specific creds win.
unset KAGGLE_API_TOKEN || true
# api.kaggle.com is edge-blocked on some networks; kagglesdk PROD is patched to
# https://www.kaggle.com/api (see site-packages/kagglesdk/kaggle_env.py).

_run_api_key_slot() {
  local slot="$1"
  shift
  local cfg="$HOME/.kaggle/accounts/$slot"
  local kj="$cfg/kaggle.json"
  [[ -f "$kj" ]] || { echo "missing $slot kaggle.json: $kj" >&2; exit 1; }
  # Strip OAuth leftovers from the slot dir.
  rm -f "$cfg/access_token" "$cfg/mcp_access_token" "$cfg/credentials.json"
  export KAGGLE_CONFIG_DIR="$cfg"
  unset KAGGLE_API_TOKEN || true
  local user key stamp
  user=$(python3 -c "import json;print(json.load(open('$kj'))['username'])")
  key=$(python3 -c "import json;print(json.load(open('$kj'))['key'])")
  export KAGGLE_USERNAME="$user"
  export KAGGLE_KEY="$key"
  stamp="$$"
  local shadowed=()
  local f src bak
  # kagglesdk always prefers ~/.kaggle/access_token over kaggle.json.
  for f in access_token access_token.txt mcp_access_token credentials.json; do
    src="$HOME/.kaggle/$f"
    if [[ -f "$src" ]]; then
      bak="$HOME/.kaggle/${f}.__shadow_${slot}_${stamp}"
      mv "$src" "$bak"
      shadowed+=("$bak:$src")
    fi
  done
  restore_shadow() {
    local pair bak src
    for pair in "${shadowed[@]:-}"; do
      bak="${pair%%:*}"
      src="${pair#*:}"
      if [[ -f "$bak" ]]; then
        mv "$bak" "$src"
      fi
    done
  }
  trap restore_shadow EXIT
  echo "[kaggle_as] account=$slot user=$user" >&2
  kaggle "$@"
  local status=$?
  restore_shadow
  trap - EXIT
  exit "$status"
}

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
    unset KAGGLE_USERNAME KAGGLE_KEY || true
    ;;
  tertiary|quaternary)
    _run_api_key_slot "$acct" "$@"
    ;;
  *)
    # Generic named slot: ~/.kaggle/accounts/<slot>/kaggle.json
    if [[ -f "$HOME/.kaggle/accounts/$acct/kaggle.json" ]]; then
      _run_api_key_slot "$acct" "$@"
    else
      echo "account must be primary|secondary|tertiary|quaternary or a slot under ~/.kaggle/accounts/<slot>/kaggle.json" >&2
      exit 1
    fi
    ;;
esac
echo "[kaggle_as] account=$acct" >&2
exec kaggle "$@"
