# Clear-feat ≥10h longrun — submit / resume

Policy: `research/notes/kaggle-cpu-short-vs-gpu-long-policy-2026-12-02.md`.

## Lane split
- **CPU / local:** short proofs (BLIP-rr, decomp). Not this notebook.
- **GPU queue:** **this** notebook — self-contained, ≥10h, checkpoints, plots, samples, REPORT.

## Queue ETA (pos 1377 example)
Public Nov 2026 drains ≈ **2–10 positions/min** → wait **~2.5–10 h**, then **≥10 h** run. Stay in queue; when the session starts, **Run All on this longrun**, not smoke.

## Push (CLI)
```bash
# meysam
artifacts/kaggle_accounts/kaggle_as.sh quaternary kernels push -p notebooks/kaggle_clear_feat_longrun
# cyrus
artifacts/kaggle_accounts/kaggle_as.sh tertiary kernels push -p notebooks/kaggle_clear_feat_longrun_cyrus
```

## URLs
- Meysam: https://www.kaggle.com/code/meysamaghili425354/riml-clear-feat-longrun-10h-v1
- Cyrus: https://www.kaggle.com/code/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v1

## Resume after kill / quota
1. Download output zip.
2. Version `checkpoints/` (+ figures/images) as dataset `riml-clear-feat-ckpt-v1`.
3. Remount dataset on next push; §2 loads `status.json`.

## Download
```bash
artifacts/kaggle_accounts/kaggle_as.sh quaternary kernels output -k meysamaghili425354/riml-clear-feat-longrun-10h-v1 -p artifacts/kaggle_meysam_longrun_download
```
