#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/ali/Documents/sharif_riml/.venv/bin:$PATH"
ROOT="/home/ali/Documents/sharif_riml"
WEIGHT="$ROOT/data/external/blip/model_base_vqa_capfilt_large.pth"
SRC="$ROOT/data/external/T2I-CompBench/BLIPvqa_eval"
OUT_ABS="/home/ali/Documents/sharif_riml/artifacts/reports/equal_cat_clearfeat_decode_180_2026-12-04/adapter_texture_clearfeat_bon"
WORK="$(mktemp -d)/BLIPvqa_eval"
cp -R "$SRC" "$WORK"
python -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); t=p.read_text(); old=sys.argv[2]; new=sys.argv[3];
assert t.count(old)==1, "pretrained URL missing"; p.write_text(t.replace(old, new))'   "$WORK/configs/vqa.yaml"   'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth'   "$WEIGHT"
cd "$WORK" && python BLIP_vqa.py --out_dir "$OUT_ABS" --np_num 8
