#!/usr/bin/env bash
# Durable 2h fallback wake — must survive agent shell teardown (use nohup, not setsid).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
sleep 7200
echo "$(date -Iseconds) AGENT_LOOP_WAKE_riml-goal {\"prompt\":\"Wake: RIML 2h heartbeat — re-poll v3 latents, quota via riml_goal_status.py, catch next finished pair; goal unmet until Equal-cat > 0.6135.\"}" >> artifacts/riml_goal_2h_heartbeat.log