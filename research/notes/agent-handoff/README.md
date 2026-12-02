# Agent handoff pack

Start here if you are a new AI agent (or human) picking up this project.

| File | Purpose |
|------|---------|
| [HANDOFF.md](HANDOFF.md) | Current state, next actions, fail-closed rules |
| [CONVERSATION_COMPACT.md](CONVERSATION_COMPACT.md) | Compacted multi-chat timeline |
| [../../.cursor/skills/riml-continue/SKILL.md](../../../.cursor/skills/riml-continue/SKILL.md) | Cursor skill — attach / follow for resume work |
| [../../.cursor/skills/riml-continue/reference.md](../../../.cursor/skills/riml-continue/reference.md) | Artifact paths, kernels, transcript IDs |
| [../../../artifacts/agent_handoff_state.json](../../../artifacts/agent_handoff_state.json) | Machine-readable snapshot |
| [../../../README.md](../../../README.md) | Results, plots, samples |
| [../../../AGENTS.md](../../../AGENTS.md) | Durable preferences |

Quick check:

```bash
.venv-tto/bin/python src/riml_goal_status.py
cat artifacts/push_reno_gate_when_quota/status.json
```
