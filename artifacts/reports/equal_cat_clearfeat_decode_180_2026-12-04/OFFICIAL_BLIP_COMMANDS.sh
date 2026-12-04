# Post-gate official BLIP-VQA. Do not run this until Phase A binds
# (bird on color_val:136, square tin on shape_val:83, separate volcano on shape_val:181)
# and the 12 manifest seeds have been decoded to 180 PNGs.
# CUDA only. Do not run it on MPS, and do not run it while short_tto_mps_v3 is alive.
# Do not edit the hashed checkout file configs/vqa.yaml. This copy is disposable.
# <OUT> is a new absolute directory from src/t2i_blip_vqa_adapter.py prepare_run
# (one category and one method). Repeat for color, shape, and texture.
# Equal-cat is the mean of those three category means. It clears 0.6135 only if
# that mean is above 0.6135. Fifteen Phase A images are not this mean.
set -euo pipefail
ROOT="/home/ali/Documents/sharif_riml"
WEIGHT="/home/ali/Documents/sharif_riml/data/external/blip/model_base_vqa_capfilt_large.pth"
SRC="$ROOT/data/external/T2I-CompBench/BLIPvqa_eval"
WORK="$(mktemp -d)/BLIPvqa_eval"
cp -R "$SRC" "$WORK"
python3 -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); t=p.read_text(); old=sys.argv[2]; new=sys.argv[3];
assert t.count(old)==1, "pretrained URL missing"; p.write_text(t.replace(old, new))' \
  "$WORK/configs/vqa.yaml" \
  'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth' \
  "$WEIGHT"
cd "$WORK" && python3 BLIP_vqa.py --out_dir "<OUT>" --np_num 8
