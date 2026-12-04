# Overnight gate assurance 2026-12-03

## Live jobs
- tertiary/cyrus + quaternary/meysam `reno-short-multireward-gate-v1`: **RUNNING** / **RUNNING**
- Approx start: `2026-12-03T19:50:31Z` (~**27 min** elapsed)
- Past old ~5 min Float/Half crash: **True**
- Live logs/files still empty while RUNNING (Kaggle batch flush) — expected; supervisor downloads `short_reno_gate/.*` on COMPLETE

## Prior ERROR inventory (not reusable)
- Wall ~315s → memsave Conv float32 zeros vs FP16 weights
- Partial zips ~1.6GB / ~1.3GB: **hf-cache under /kaggle/working**, no gate PNGs / scores.json / latents
- Fixed in overnight push: Conv+MaxPool+BatchNorm dtype, Dropout, HF→`/kaggle/tmp/riml-hf-cache`, apply+backward smoke

## Assurance controls
- `keep_gate_monitors.sh` now restarts `overnight_gate_supervisor.py` every 60s
- Supervisor polls every **120s**; on ERROR deletes+repush hardened selfcontained; on COMPLETE downloads+verifies
- Local notebooks rebuilt to entry sha `8b43e…` with MaxPool2d/BatchNorm runtime monkeypatches (for next ERROR repush)
- **Not** interrupting healthy RUNNING sessions (would burn GPU)

## Success gate tonight
COMPLETE + verified `short_reno_gate/scores.json` + `images/*.png` + `*_latents.pt` (not Equal-cat)
