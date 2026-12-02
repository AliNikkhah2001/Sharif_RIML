#!/usr/bin/env bash
# After teacher-test merge + dataset upload, rebuild and push held-out pipelines.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
TEST_DS="${1:-alinikkhah2001/teacher-test-180-v1}"
EXPORT_DS="${2:-alinikkhah2001/mapper-real-export-v1}"
SEL_DS="${3:-alinikkhah2001/mapper-selection-v1}"

rm -rf artifacts/kaggle_eval_pipeline_v2 artifacts/kaggle_eval_pipeline_secondary_v2
.venv/bin/python -m src.build_eval_pipeline_kaggle \
  --destination artifacts/kaggle_eval_pipeline_v2 \
  --owner alinikkhah2001 \
  --tag heldoutv2 \
  --dataset-source "$TEST_DS" \
  --dataset-source "$EXPORT_DS" \
  --dataset-source "$SEL_DS" \
  --teacher-mount teacher-test \
  --export-mount mapper-real-export \
  --selection-mount mapper-selection \
  --watchdog-seconds 28800

.venv/bin/python -m src.build_eval_pipeline_kaggle \
  --destination artifacts/kaggle_eval_pipeline_secondary_v2 \
  --owner alinikkhahiyan \
  --tag heldoutv2 \
  --dataset-source "$TEST_DS" \
  --dataset-source "$EXPORT_DS" \
  --dataset-source "$SEL_DS" \
  --teacher-mount teacher-test \
  --export-mount mapper-real-export \
  --selection-mount mapper-selection \
  --watchdog-seconds 28800

echo "Built heldout v2 notebooks. Push with:"
echo "  bash artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p artifacts/kaggle_eval_pipeline_v2"
echo "  bash artifacts/kaggle_accounts/kaggle_as.sh secondary kernels push -p artifacts/kaggle_eval_pipeline_secondary_v2"
