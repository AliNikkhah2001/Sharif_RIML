#!/usr/bin/env bash
# Restore AES-encrypted agent credentials. Owner-authorized password below.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PASS="${RIML_SECRETS_PASS:-btpacetttcctw}"
ENC="$ROOT/secrets/agent_credentials.enc"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 \
  -in "$ENC" -out "$TMP/bundle.tar.gz" -pass "pass:${PASS}"
tar -xzf "$TMP/bundle.tar.gz" -C "$TMP"

mkdir -p "$HOME/.kaggle/accounts/primary" "$HOME/.kaggle/accounts/secondary" "$HOME/.config/vastai"

install_file() {
  local src="$1" dest="$2"
  if [[ -f "$src" ]]; then
    mkdir -p "$(dirname "$dest")"
    cp -p "$src" "$dest"
    chmod 600 "$dest" 2>/dev/null || true
    echo "restored $dest"
  fi
}

install_file "$TMP/kaggle/kaggle.json" "$HOME/.kaggle/kaggle.json"
install_file "$TMP/kaggle/credentials.json" "$HOME/.kaggle/credentials.json"
install_file "$TMP/kaggle/access_token" "$HOME/.kaggle/access_token"
install_file "$TMP/kaggle/mcp_access_token" "$HOME/.kaggle/mcp_access_token"
install_file "$TMP/kaggle/mcp_oauth.json" "$HOME/.kaggle/mcp_oauth.json"
for f in "$TMP/kaggle/accounts/primary/"*; do
  [[ -e "$f" ]] || continue
  install_file "$f" "$HOME/.kaggle/accounts/primary/$(basename "$f")"
done
for f in "$TMP/kaggle/accounts/secondary/"*; do
  [[ -e "$f" ]] || continue
  install_file "$f" "$HOME/.kaggle/accounts/secondary/$(basename "$f")"
done
install_file "$TMP/vastai/vast_api_key" "$HOME/.config/vastai/vast_api_key"

if [[ -f "$TMP/env/OPENROUTER_API_KEY" ]]; then
  KEY="$(cat "$TMP/env/OPENROUTER_API_KEY")"
  echo "OpenRouter key restored to memory for this script only."
  echo "Run:  export OPENROUTER_API_KEY='(value from decrypted env/OPENROUTER_API_KEY)'"
  # Print to a root-only file the agent can source, then delete
  umask 077
  printf 'export OPENROUTER_API_KEY=%q\n' "$KEY" > "$HOME/.riml_openrouter_env"
  chmod 600 "$HOME/.riml_openrouter_env"
  echo "wrote $HOME/.riml_openrouter_env — source it, then delete the file"
fi

echo "Done. Try: $ROOT/artifacts/kaggle_accounts/kaggle_as.sh primary quota"
