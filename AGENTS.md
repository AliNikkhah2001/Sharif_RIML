## Learned User Preferences

- Prefer a multi-agent research workflow (Researcher, ML Engineer, Implementation, Report Styler, Evaluator) with hard critique loops rather than single-pass answers.
- Run real GPU experiments on Kaggle notebooks, monitor them closely, and preserve run outputs, checkpoints, models, plots, and logs; do not stall on endless local-only synthetic loops when Kaggle is available.
- Never present synthetic checks, placeholders, or unverified claims as experimental results; label pending evidence honestly and fail closed instead of fabricating metrics, plots, or approvals.
- Keep primary alignment evaluation on official T2I-CompBench Disentangled BLIP-VQA (Color/Shape/Texture); do not substitute generic CLIP similarity.
- Prefer five distinct LaTeX report layout variants with narrow margins where allowed, shared truthful content, and no invented findings or fake qualitative galleries.
- Re-run ideation with slightly drifted independent brainstorms (often five runs), then combine findings; keep continuous result logging toward validated visual samples and clear outperformance versus baseline.
- Prefer source-pinned upstream ReNO semantics, provenance/hashes, resumable checkpoints, and explicit disclosure of hardware or protocol deviations.
- Do not block progress on speculative license or permission guesses once the user has authorized the approach; still avoid putting credentials or secrets in repo outputs.
- Verify laptop/CPU paths on pseudo samples before scaling to GPU, but treat CPU smoke tests as non-evidence for GPU validity.
- **Kaggle lanes:** (A) short **CPU**/local notebooks prove methods and show results fast; (B) **GPU queue** jobs must be **self-contained, already-proven, ≥10h**, with checkpoints, plots, samples, learning curves, REPORT, and resume/backups — do not park deep T4 queues on 1-cell smokes. Estimate calendar time as queue-drain ETA + run wall (pos ~1377 ≈ 2.5–10h wait from public 2026 measurements).

## Learned Workspace Facts

- Active workspace root is `/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro`; related history also exists under `/Users/alinikkhah/Documents/RIML/Intro`.
- Online git remote is `https://github.com/AliNikkhah2001/Sharif_RIML.git` (`origin`); results README is repo-root `README.md`.
- Agent resume pack: `.cursor/skills/riml-continue/SKILL.md`, `research/notes/agent-handoff/HANDOFF.md`, `research/notes/agent-handoff/CONVERSATION_COMPACT.md`, `research/notes/agent-handoff/LAPTOP_GPU_CONTINUE.md`, `artifacts/agent_handoff_state.json`.
- While Kaggle primary GPU is 0.00h, continue the validation-agent clear-feat path on a **laptop CUDA/MPS GPU** per `LAPTOP_GPU_CONTINUE.md` (SD-Turbo×N → CLIP shortlist → BLIP slot-product → Read); do not restart falsified MSE mappers. Downloads inventory: `artifacts/LARGE_FILES_NOT_IN_GIT.md`.
- Project scope is learning a prompt-conditioned mapper from random SD-Turbo initial noise to ReNO-optimized noise (M1 residual regression, M2 CVAE, M3 conditional diffusion), distilled in `research/PROJECT_BRIEF.md`.
- Prompt protocol targets T2I-CompBench Color/Shape/Texture with 120 prompts × 12 seeds (1,440 pairs) and a prompt-disjoint 90/15/15 split.
- Teacher target is a fixed four-reward ReNO-style objective on frozen SD-Turbo FP16, commonly referenced with 50 scoring points / 49 updates; assignment compute framing is a single GPU ≤14 GB VRAM.
- Reports live under `reports/` with shared body content across five layout variants; Section 8 covers open research paths beyond core M1–M3.
- Durable success gate used in active goals: beat Equal-cat BLIP-VQA random baseline **0.6135** (teacher reference ~0.7427) and produce validated inspected image samples; audited M1/M2 still below random (0.5890 / 0.5881).
- Settled: supervised latent-MSE / HyperNoise-to-z* / bottleneck-MLP / M2 prior-mean collapse ≈ identity; ImageReward-only TTO is not a CompBench promotion path; mainline is Dec-5 joint 50-pt ReNO gate → noun Read → Equal-cat BLIP.
- Phase A kernel `notebooks/kaggle_short_reno_gate` (`alinikkhah2001/reno-short-multireward-gate-v1`) staged but unpushed while GPU remaining is 0.00h until 2026-12-05; launchd `com.riml.push-reno-gate` watches quota.
- Kaggle is the primary remote GPU venue for this project; local auth/config helpers live under project `artifacts/kaggle_accounts/` and user `~/.kaggle` without committing secrets.
- **Hard rule:** Kaggle `notebook` pushes upload **only the `.ipynb`**. Sibling `.py` files are not on the kernel — embed sources in cells, mount a code dataset, or use a script kernel. Private notebooks look “nonexistent” to non-owner logins; prefer public or owner auth for inspection.
- Free GPU shape `NvidiaTeslaT4` is **GPU T4 x2** (P100 retired); not a separate single- vs multi-GPU product toggle. Batch GPU concurrent sessions ≈ 2/account. Phone verification required for GPU; CPU can run without it. **meysam + cyrus phone-verified (2026-12-02)**; interactive Edit showed queue position **1377** → **platform T4 volume/capacity**, not VPN/dual-plan/missing verify. Stay in queue; do not thrash resubmits. When the session starts, run **Lane-B ≥10h longrun** (`notebooks/kaggle_clear_feat_longrun`), not another smoke. Policy: `research/notes/kaggle-cpu-short-vs-gpu-long-policy-2026-12-02.md`.
- Fresh-quota API-key accounts: `kaggle_as.sh tertiary` (`cyrusgreatpowerful`), `quaternary` (`meysamaghili425354`). Cursor `user-kaggle` MCP OAuth is a **single** linked identity (usually primary), not multi-account API keys — drive extra accounts via `kaggle_as.sh`, not MCP, unless each account completes MCP-compatible OAuth.
- Primary chats to resume from: [Research project setup](a88bb9c7-bd26-4af1-abef-5f2da467f648), [Model validation research](9719a601-8bd4-4233-aaa9-866705f664b8), [Project location and README](5419112c-0143-4431-b60c-e17029c897dc).
