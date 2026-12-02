#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
while [[ ! -f artifacts/short_tto_mps_v3/images/07_latents.pt ]]; do
  sleep 180
done
n=$(find artifacts/short_tto_mps_v3/images -maxdepth 1 -name '*_latents.pt' | wc -l | tr -d ' ')
echo "$(date -Iseconds) AGENT_LOOP_WAKE_riml-goal {\"prompt\":\"Wake: v3 pair 07 ready (07_latents.pt, finished=$n). Read identity+best color_val:136 bird/bear; log IR+binding; sync report; re-arm ≥9 if v3 running; GPU if quota>0. Goal unmet.\"}" >> artifacts/short_tto_mps_v3/latent_poll_wake.log