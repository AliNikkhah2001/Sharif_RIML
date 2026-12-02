# Agent handoff pack

Start here if you are a new AI agent (or human) picking up this project.

| File | Purpose |
|------|---------|
| [LAPTOP_GPU_CONTINUE.md](LAPTOP_GPU_CONTINUE.md) | **Laptop CUDA/MPS path** from chat `9719a601…` — downloads, checkpoints, Steps A–E |
| [HANDOFF.md](HANDOFF.md) | Current state, next actions, fail-closed rules |
| [CONVERSATION_COMPACT.md](CONVERSATION_COMPACT.md) | Compacted multi-chat timeline |
| [../../.cursor/skills/riml-continue/SKILL.md](../../../.cursor/skills/riml-continue/SKILL.md) | Cursor skill — attach / follow for resume work |
| [../../.cursor/skills/riml-continue/reference.md](../../../.cursor/skills/riml-continue/reference.md) | Artifact paths, kernels, transcript IDs |
| [../../../artifacts/agent_handoff_state.json](../../../artifacts/agent_handoff_state.json) | Machine-readable snapshot |
| [../../../README.md](../../../README.md) | Results, plots, samples |
| [../../../AGENTS.md](../../../AGENTS.md) | Durable preferences |
| [../../../artifacts/LARGE_FILES_NOT_IN_GIT.md](../../../artifacts/LARGE_FILES_NOT_IN_GIT.md) | Weights omitted from GitHub |

Quick check:

```bash
.venv-tto/bin/python src/riml_goal_status.py
cat artifacts/push_reno_gate_when_quota/status.json
```

Laptop clear-feat smoke (after staging SD-Turbo + BLIP):

```bash
python src/blip_rerank_bon_candidates.py --device cuda \
  --prompt-id color_val:136 --text "a brown bird and a blue bear" --n 32 \
  --out artifacts/reports/blip_rerank_bird_bear_laptop_smoke
```
