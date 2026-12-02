#!/usr/bin/env bash
# Run after both test-only teacher shards download COMPLETE.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
S0="${1:-artifacts/kaggle_teacher_test_only_s0_output}"
S1="${2:-artifacts/kaggle_teacher_test_only_s1_output}"
OUT="${3:-artifacts/teacher_test_180_v1}"
MANIFEST="${4:-artifacts/teacher_merged_1260_v1/manifest.json}"
SOURCE="${5:-data/raw/reno-staging}"

find_dataset() {
  local root="$1"
  if [[ -f "$root/dataset/provenance.json" ]]; then echo "$root/dataset"; return; fi
  if [[ -f "$root/provenance.json" ]]; then echo "$root"; return; fi
  local hit
  hit="$(find "$root" -maxdepth 4 -type f -name provenance.json 2>/dev/null | head -1 || true)"
  if [[ -n "$hit" ]]; then dirname "$hit"; return; fi
  echo "no provenance under $root" >&2
  return 1
}

d0="$(find_dataset "$S0")"
d1="$(find_dataset "$S1")"
rm -rf "$OUT"
.venv/bin/python - <<PY
from pathlib import Path
from src.real_teacher_dataset import merge_shards
merge_shards(
    [Path("$d0"), Path("$d1")],
    "$MANIFEST",
    "$SOURCE",
    "$OUT",
    split_design="approved-automated-bounded",
)
print("merged", "$OUT")
PY
.venv/bin/python - <<PY
import json
from pathlib import Path
from src.heldout_images import compare_teacher_provenance
export=json.loads(Path("artifacts/mapper_real_export_v1/manifest.json").read_text())
train=export["provenance"]["teacher"]["teacher_provenance"]
test=json.loads(Path("$OUT/provenance.json").read_text())
print(compare_teacher_provenance(train, test))
n=len(list(Path("$OUT/records").glob("*.json")))
print("records", n)
assert n==180, n
PY
