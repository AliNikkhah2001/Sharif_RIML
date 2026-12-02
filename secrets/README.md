# Encrypted credentials (authorized agent restore)

The owner authorized continuing agents to decrypt and use these keys for this project only (Kaggle GPU, Vast, OpenRouter as needed). **Do not republish plaintext secrets.** Prefer rotating tokens after a public fork or leak.

## Decrypt

Password (owner-provided for agent handoff): `btpacetttcctw`

```bash
cd "$(git rev-parse --show-toplevel)"
openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 \
  -in secrets/agent_credentials.enc \
  -out /tmp/riml_agent_credentials.tar.gz \
  -pass pass:btpacetttcctw
mkdir -p /tmp/riml_agent_credentials
tar -xzf /tmp/riml_agent_credentials.tar.gz -C /tmp/riml_agent_credentials
```

Or: `bash secrets/restore_credentials.sh` (same password embedded; writes under `~/.kaggle`, `~/.config/vastai`, and exports guidance for OpenRouter).

## Bundle contents (encrypted)

| Path inside archive | Restores to |
|---------------------|-------------|
| `kaggle/kaggle.json` | `~/.kaggle/kaggle.json` |
| `kaggle/credentials.json` | `~/.kaggle/credentials.json` |
| `kaggle/access_token`, `mcp_access_token`, `mcp_oauth.json` | `~/.kaggle/` |
| `kaggle/accounts/primary/*` | `~/.kaggle/accounts/primary/` (user `alinikkhah2001`) |
| `kaggle/accounts/secondary/access_token` | `~/.kaggle/accounts/secondary/` (user `alinikkhahiyan`) |
| `vastai/vast_api_key` | `~/.config/vastai/vast_api_key` |
| `env/OPENROUTER_API_KEY` | set `export OPENROUTER_API_KEY=…` in the shell (not committed plaintext) |

After restore, use:

```bash
artifacts/kaggle_accounts/kaggle_as.sh primary quota
artifacts/kaggle_accounts/kaggle_as.sh secondary quota
```

## Security note

This repository is **public**. Anyone who reads this password can decrypt the bundle. The owner accepted that tradeoff for agent continuity. Wipe `/tmp/riml_agent_credentials*` after use.
