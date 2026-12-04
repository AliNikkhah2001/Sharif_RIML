# Gate / longrun failure investigation (2026-12-03)

Not Equal-cat. Goal remains steps 2–3: COMPLETE short joint ReNO gate + verified `short_reno_gate/` download.

## Observed runs

| Run | Account | Wall (log stream) | Outcome | Reusable artifacts |
|-----|---------|-------------------|---------|--------------------|
| `reno-short-multireward-gate-v1` (pre-harden) | cyrus | **~6.2 min** (t=9→381s) | ERROR after load | **None**: no `short_reno_gate/` images/scores/latents. Download is mostly HF cache + log. |
| `riml-clear-feat-longrun-10h-v1` | meysam | **~9.1 h** to disk-full, session hung ~**9.1 h more** | ERROR disk full | Zip ~466 MB, **1.31M files**, **0 PNG / 0 latents / 0 scores**. Empty-round status.json spam only. |
| `riml-clear-feat-longrun-10h-v1` | cyrus | same pattern | ERROR disk full | Same: not a 15-prompt gate tree. |
| Gate v2 (module-replace only) | cyrus+meysam | — | Still **QUEUED** (empty logs) when harden started | N/A |

## Root causes

### A. Gate dropout TypeError (primary)

Pinned `memsave_torch@154f88c` `MemSaveDropout.forward`:

```python
return dropoutMemSave(x, self.p, self.train)  # method, not bool
```

`torch.dropout` requires `train: bool` →  
`TypeError: dropout(): argument 'train' (position 3) must be bool, not method`.

- Still present on **upstream master** (checked 2026-12-03).
- Hits on first decode/score; all 15 prompts + multiseed failed in ~6s after models loaded.
- Protobuf path was already fixed (`protobuf_runtime_ok 6.31.1`).

### B. Longrun disk fill (separate; do not re-push until fixed)

Empty-round runaway (~436k `round_*` dirs) → `OSError: [Errno 28] No space left on device`.  
No gate images/metrics. Lane-B cannot satisfy steps 2–3 from these outputs.

### C. Other known install failures (already staged)

- `pip install -r` ResolutionImpossible (image-reward vs protobuf) → staged install order.
- protobuf 3.20.3 / 5.29.5 vs TF gencode 6.31.1 → force `protobuf==6.31.1` pre/post.

## Hardening shipped in `short_reno_gate_entry.py`

1. **Source patch** after memsave clone: `self.train` → `self.training` before pip install; write `memsave_dropout_source_patch.json`.
2. **Monkeypatch** installed `MemSaveDropout.forward` to `torch.dropout(..., bool(self.training))`.
3. **Smoke test** before HF/SD download (`memsave_dropout_smoke.json`); fail closed if TypeError returns.
4. **Module replace** UNet/VAE/text_encoder/HPS/IR/CLIP/PickScore MemSaveDropout → `nn.Dropout`.
5. PickScore `convert_to_memory_saving(..., dropout=False)`.
6. Keep protobuf staged install + AutoProcessor check.

Local proof: source patch, replace, patched class forward, smoke — all passed on this machine.

## Follow-up: v3 run (dropout harden) → new ERROR

| Run | Wall | Outcome |
|-----|------|---------|
| cyrus v3 / meysam v2 | ~5m 10s (browser) | ERROR |

Dropout defenses worked (`source_patch`, `smoke ok`, `replaced unet=70 vae=26`). New failure on every prompt:

`RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.HalfTensor) should be the same`

Cause: memsave `convert_to_memory_saving` inside `RewardStableDiffusion.__init__` without a subsequent `.to(device, dtype)` (ReNO/HyperNoise do cast). Mixed FP32 activations into FP16 conv weights.

### Additional harden (v4)

1. `.to(device, dtype)` after pipe load.
2. Monkeypatch `convert_to_memory_saving(..., dropout=False)` for pipe + rewards.
3. Re-cast all modules after Dropout surgery.
4. `dtype_smoke_vae_decode_ok` before scoring.
5. Abort after first systemic dtype/dropout failure (save GPU hours).

## Next

Push v4; monitor until COMPLETE; verify `scores.json` + PNGs + `*_latents.pt`. Not Equal-cat.

## v4: dtype cast + VAE smoke still failed on apply

- `dtype_smoke_vae_decode_ok` passed; first prompt still Float vs Half.
- Root: `prepare_latents(..., prompt_embeds.dtype)` — FP32 text embeds upcast latents into FP16 UNet.
- v5: wrap `encode_prompt` to cast embeds to FP16; add `dtype_smoke_apply_backward_ok`; skip multiseed on systemic abort.
