# Wave1 execution

## 2026-11-23 08:03 UTC path status
- Path3 trial0 ERROR: `Path 3 trial 0 is synthetic only` (guard in research_kaggle_runtime). Rebuilt/pushed **research-path3-realexpt1** (trial=1); currently QUEUED on primary.
- Path4 COMPLETE: best val latent MSE **0.04139613493021589**, ~176s, artifacts in `artifacts/kaggle_path4_real_output/`.
- Path2 COMPLETE: best_validation_mse **0.04139335122373369**, ~55s wall, artifacts in `artifacts/kaggle_path2_real_output/`.
- Path5 built (`artifacts/kaggle_path5_real_export_v1/`); waits for primary GPU after path3.
- Mapper selection already on disk: M1 t2 0.041388; M2 t3 0.041365; M3 t7 ~1587.7.
- Overnight supervisor+orchestrator restarted (12h window); skips COMPLETE paths; adopts in-flight; will push path5 when primary frees.
- Held-out / BLIP-VQA / Main Results still blocked on SD-Turbo staging.

## 2026-11-27 18:04 UTC resume
- Overnight window ended 2026-11-23 with path5 still QUEUED/UNKNOWN; monitor dead; primary auth stale → refreshed.
- Path2/3/4 local COMPLETE (val MSE 0.041393 / 0.041479 / 0.041396). Mapper selection intact.
- Path5 re-pushed → **RUNNING** on primary; 12h supervisor watching for download.
- Path1 push on secondary **ERROR**: missing `/kaggle/input/SIDECAR/manifest.json` (real token sidecar not staged). Hold path1 until sidecar+snapshot dataset exists.
- Held-out/VQA still blocked on SD-Turbo input staging.

- Path5 COMPLETE (~152s wall); artifacts in artifacts/kaggle_path5_real_output/. Path1 still blocked on sidecar.
