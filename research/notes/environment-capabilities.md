# Environment Capability Check

Recorded during local setup on 2026-11-19. This is an environment snapshot, not a research compute estimate.

## Local machine and notebook workflow

- Workspace: macOS on Apple M1 Pro; 16 GB unified memory; Metal support; 10 reported logical CPU count.
- Python 3.11.4 is installed.
- Jupyter, `nbformat`, `nbclient`, NumPy, scikit-learn, PyTorch, TensorFlow, and Matplotlib are importable in the default Python environment.
- The workspace is writable. The generic synthetic notebook in `notebooks/local_synthetic_smoke_test.ipynb` executed successfully via `nbclient` and saved a result JSON locally.
- The `jupyter nbconvert` CLI currently fails to load because the installed `jupyter_contrib_nbextensions` imports `notebook.base`, unavailable in the installed Notebook version. This was not repaired because the notebook was successfully executed through `nbclient`.

## Vast.ai access

- Official Vast.ai install script downloaded from `https://vast.ai/install.sh`, inspected, and executed on 2026-11-19. Installed Vast.ai CLI version **1.11.1** under `~/.local/share/vastai`; no sudo was used. PATH startup files were not modified; call the CLI by full path or source the generated `~/.local/share/vastai/env.sh` in a shell.
- `vastai --help` runs successfully. The CLI is operational locally.
- The user reports saving a Vast API key via the CLI's hidden interactive prompt; the secret value was not inspected or copied into the project.
- `vastai show user` was tested without printing account fields. Vast returned HTTP 401 saying the key lacks privileges for this endpoint until a Two-Factor Authentication (2FA) session is established. This indicates authentication is not complete for account/balance access; balance remains unverified.
- Vast's response offered TOTP, SMS, email, or backup-code 2FA flows. User should complete the appropriate flow locally in their terminal; do not send codes, secrets, or backup codes in chat.
- No Vast.ai account details or balance were verified. No reservation was made and no charge incurred.
- The user-provided access-request screenshot showed status waiting for security-manager approval. This is evidence about that request only, not about current account status.

## Kaggle access

- Kaggle CLI **2.2.4** is available at `/opt/homebrew/bin/kaggle` (Homebrew Python 3.11 environment). This is distinct from the system Python package `kaggle` 1.6.17; use the Homebrew CLI for current OAuth features.
- The user completed Kaggle's OAuth browser login as `alinikkhah2001`. An initial `kaggle quota` call failed because CLI auth selected the existing legacy API-key configuration first.
- Read-only quota was successfully checked while isolating the legacy config for that single command: **GPU 0/30.00 hours; TPU 0/20.00 hours**, refresh at **2026-11-21 00:00 UTC**. No accelerator run was launched.
- Kaggle CLI 2.2.4 warns that 2.2.5 is available. Do not modify/overwrite local Kaggle credentials automatically; use OAuth priority/isolated config for API checks and ask before changing user configuration.
- The user pasted a Kaggle API token into chat; it is treated as compromised. Do not use or record it. User was instructed to revoke it and create a replacement if needed.

## External model provider access

- Rechecked 2026-11-19 after the assignment was supplied: no direct xAI/Grok, Google/Gemini, or Anthropic model endpoint/integration is available in the active dynamic-tool catalog. No external OpenAI API endpoint is available for a separately attributed call; this assistant is OpenAI-powered, but its answer is not a second independent provider vote.
- Local Cursor specialist agents (Researcher, ML Engineer, Implementation Engineer, Evaluator) are available and have provided research, protocol, validity, and code-readiness reviews. They are not substitute Grok/Gemini/Anthropic APIs. No response is invented or attributed to those providers.

## Current accelerator snapshot (read-only, refreshed 2026-11-19)

- Default local PyTorch: version 2.11.0, macOS arm64; CUDA unavailable; MPS available. This environment does not meet the assignment's single CUDA GPU with ≤14 GB VRAM for differentiable ReNO/reward-model experiments.
- Kaggle CLI 2.2.4 OAuth quota refreshed read-only: GPU 0/30 hours used, 30 remaining; TPU 0/20 hours used, 20 remaining; refresh at 2026-11-21 00:00 UTC. This does not establish runtime behavior, storage availability, or approve launching a workload.
- Official Kaggle docs are stale/inconsistent with the observed late-2026 platform; current web results from multiple sources indicate the active GPU choice is T4 x2, i.e. two separate 16 GB cards, though official docs still list older P100/T4 information. This must be confirmed in the user's actual notebook UI before relying on it. Under a literal physical VRAM maximum of 14 GB, 16 GB T4s are not compliant.
- Vast CLI 1.11.1 is installed. Prior account verification returned 401 pending 2FA; no present reservation/access/balance verification was done. No instance was reserved.
- No remote GPU has been launched. No credentials were printed, read, or copied during this refresh.

## Implications

- A small CPU/laptop synthetic smoke test is feasible; it validates plumbing only.
- The project and assignment are identified in `research/PROJECT_BRIEF.md`. A literature-anchored but unprofiled workload estimate is in `research/notes/compute-estimate.md`; stage runtimes and actual VRAM remain unverified.
- The user selected available Kaggle hardware, even if physical capacity exceeds the assignment's 14 GB specification. Document actual hardware and usage and any resulting deviation. Do not start remote compute until the exact workload, resource/quota budget, authorized credential pathway, and explicit approval are recorded.
