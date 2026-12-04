# Gate ERROR 2026-12-03 — memsave Conv Float/Half

## Runs

| Account | Kernel | Status | Wall to fail | Session |
|---------|--------|--------|-------------:|---------|
| cyrus (tertiary) | reno-short-multireward-gate-v1 | ERROR | ~315 s | kf/377698393 |
| meysam (quaternary) | reno-short-multireward-gate-v1 | ERROR | ~same class | kf/377698414 |

## What worked before crash

- protobuf force → **6.31.1** OK
- MemSaveDropout source patch + smoke OK
- SD-Turbo + rewards load OK
- `dtype_smoke_vae_decode_ok torch.float16`
- Crash on **`dtype_smoke_apply_backward`** → `pipe.apply(...).sum().backward()`

## Root cause

```
RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.HalfTensor) should be the same
  at memsave_torch.nn.functional.Conv._MemSaveConv.backward → aten.convolution_backward
```

Upstream memsave `Conv.py` (commit `154f88c`) builds missing activations with
`torch.zeros(shape, device=ctx.device)` → **default float32**, while SD-Turbo weights are FP16.
Even when tensors are saved, mixed activation/weight dtypes hit the same aten check.

## Artifacts from ERROR runs

- Partial output zips ~1.6GB / ~1.3GB: mostly **hf-cache under /kaggle/working** (not reusable gate images).
- Logs: `artifacts/kaggle_cyrus_gate_err_20261203/logs_cli.txt`
- **No** verified `short_reno_gate/scores.json` + PNGs + `*_latents.pt` (goal still open).
- Per-prompt partial latents never started (crash during model load smokes).

## Fixes shipped in entry (overnight)

1. Source + runtime patch for memsave Conv backward dtype alignment.
2. HF cache redirected to `/kaggle/tmp/riml-hf-cache` (not under working) so outputs stay downloadable.
3. Keep existing dropout / encode_prompt FP16 / per-prompt `scores.json` + `*_latents.partial.pt` checkpoints.

Not Equal-cat.
