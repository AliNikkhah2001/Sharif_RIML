#!/usr/bin/env bash
# CPU-only cluster/failure refresh for massive clear-feat. Does NOT touch CUDA campaign.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${1:-$ROOT/artifacts/reports/massive_clear_feat_5k_2026-12-03}"
PY="${ROOT}/.venv/bin/python"
exec "$PY" "$ROOT/src/analyze_massive_clear_feat_clusters.py" --out "$OUT"
