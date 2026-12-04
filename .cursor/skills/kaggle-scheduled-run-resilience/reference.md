# Kaggle resilience — extended reference

## Official limits (Notebooks docs)

- Session wall: **12h** CPU/GPU editing/batch; **9h** TPU (confirm current docs before planning).
- `/kaggle/working`: **~20 GB** persisted into notebook versions.
- Scratch outside working: larger but **not** kept after session.
- Idle interactive timeout (~20 min) — use Save & Run All for long jobs.

## Dataset versioning pattern

```bash
# Inside notebook (internet on; kaggle.json via Add-ons → Secrets or pre-placed):
# Keep UPLOAD_DIR tiny: status.json, REPORT.md, latest PNGs/latents only.
kaggle datasets init -p /kaggle/working/ckpt_upload   # once
# edit dataset-metadata.json id → username/riml-…-ckpt-v1
kaggle datasets version -p /kaggle/working/ckpt_upload -m "round 3 partial" --dir-mode zip
```

Attach that dataset as **input** on the next push for resume.

## Anti-patterns

- `except Exception: pass` inside a tight time loop
- `round_{i}/` directory for every failed attempt
- Cloning HF into `/kaggle/working`
- Requiring `kernel-metadata.json` at `HERE` without writing it
- Google Drive mount
- Claiming mid-run files are “safe” without a download/verify path

## RIML incident 2026-12-03 (Lane-B)

- Kernel: `*/riml-clear-feat-longrun-10h-v1`
- Wall ~9.6h then `OSError: [Errno 28] No space left on device` during nbconvert
- Root: `FileNotFoundError` for `/kaggle/working/kernel-metadata.json` inside `assert_plan_files`, caught by extra-seed `while remaining()>900`, **436k** near-instant retries
- Zip: ~437k `status.json` + ~437k tracebacks; **0** PNG/pt
- Kernels later deleted to free T4 for short gate

## Incident 2026-12-04b — SyntaxError from notebook builder f-string

Pushed Lane-B v2 with literal `{ckpt_dataset!r}` left in a code cell (builder f-string mangling). Failed ~6 min in after SD load. **Mitigation:** `ast.parse` every code cell in `build_clear_feat_longrun_v2.py` before write; refuse push if SyntaxError.
