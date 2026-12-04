---
name: kaggle-scheduled-run-resilience
description: >-
  Prevent costly Kaggle Save & Run All failures: disk/file-count storms, missing
  metadata asserts, HF cache in /kaggle/working, no checkpoints, mid-run loss.
  Use when authoring or debugging long GPU/CPU Kaggle notebooks, Lane-B jobs,
  overnight kernels, or any scheduled run where a morning ERROR after hours is
  unacceptable.
---

# Kaggle scheduled-run resilience

## Non-negotiables (read before pushing)

1. **`/kaggle/working` ≤ ~20 GB** and has a **practical file-count limit**. Filling it with tiny files kills the session as surely as a 20 GB weight dump ([Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)).
2. Outputs persist into a **notebook version only after Save & Run All finishes** (or is cancelled with whatever was already flushed). Design so **partial progress is already on disk in a small, downloadable tree**.
3. **Scratch** (`/kaggle/tmp` or `/kaggle/temp`) is for caches — **not** for the only copy of checkpoints. Official docs: working is auto-saved; scratch is not.
4. **Do not mount Google Drive** in Kaggle (`google.colab.drive` does not work). Pull files with `gdown` if needed; push durable artifacts via **Kaggle Datasets API** (`kaggle datasets version`) or by attaching a prior notebook’s output as input.
5. Pushing a kernel uploads **only the `.ipynb`**. Embed sources or attach a code dataset. Never assume sibling `.py` / `kernel-metadata.json` exist on disk unless the notebook **writes them**.

## Failure classes seen in production (RIML 2026-12)

| Symptom | Real cause | Fix |
|---------|------------|-----|
| Morning ERROR after ~9h; zip full of `round_*/status.json` + `_traceback.txt`, **0 PNG/ckpt** | Fast exception in a `while remaining()>…` loop → **retry storm** + disk full (`OSError: [Errno 28]`) | Hard **failure budget** (e.g. 3 consecutive); exponential backoff; **stop writing** per-failure dirs; fail closed |
| `FileNotFoundError: .../kernel-metadata.json` | Assert ran with `HERE=/kaggle/working` but metadata never materialized | Embed + write metadata in setup cell; assert must **synthesize** or skip missing metadata |
| GB-scale output zip, no gate images | HF hub cache under `/kaggle/working/hf-cache` | `HF_HOME`/`HUGGINGFACE_HUB_CACHE` → `/kaggle/tmp/...` |
| ERROR ~5 min, Float/Half in memsave Conv | `torch.zeros(..., device=)` default float32 vs FP16 weights | Patch dtype + smoke `apply().sum().backward()` before long work |
| Protobuf / TF VersionError after import OK | Wrong protobuf pin | Pin **`protobuf==6.31.1`** (project-proven) |
| COMPLETE locally empty / HTML “JSON” | REST download without auth/en0 | Prefer **Kaggle CLI** bound to non-VPN iface; verify `scores.json` parses |
| COMPLETE in ~20 min after good baseline; `round_*_traceback` = `unexpected source for RewardStableDiffusion` | Extra rounds set `RIML_GATE_OUT=.../round_XX` so `work=out.parent` nests a second ReNO tree while `sys.modules` still points at `/kaggle/working/reno` | Pin **`RIML_WORK_DIR=/kaggle/working`**; invalidate stale checkout imports; **cache/reuse** loaded models across rounds; do not re-clone under round dirs |
| Kernel API `files=0` / empty log while RUNNING | Kaggle often withholds output/log until version flush | Treat **RUNNING past prior crash wall** as provisional health; alert on early COMPLETE/ERROR; download on terminal state |

## Mandatory notebook skeleton

```text
1. Config: WALL, OUT tree, remaining(), disk_free(), file_count()
2. Materialize: decode EMBEDDED → write .py + kernel-metadata.json
3. Env: HF cache → /kaggle/tmp; print df -h; refuse start if free < 3 GB
4. Resume: load compact status.json from /kaggle/input/<ckpt-dataset> or OUT
5. Work loop:
   - try unit of work
   - on success: atomic save artifacts + rotate ≤N checkpoints
   - on failure: log once, consecutive_fail += 1; if >= MAX: break (do not spin)
   - heartbeat print every ≤5 min (avoid silent-cell kill)
6. Mid-run backup (optional but preferred for ≥2h jobs):
   - every K successes: `kaggle datasets version -p OUT_SLIM -m "ckpt"` using secrets
   - or write to a tiny OUT_SLIM/ and document manual “New Dataset” from output
7. REPORT.md + figures always written even on partial completion
```

## Persistence options (official / community)

| Method | Mid-session? | Notes |
|--------|--------------|-------|
| Files under `/kaggle/working` | Yes (local disk) | Cap 20 GB; keep trees small |
| Notebook output → **input of next notebook** | After version completes | Chain notebooks ([docs](https://www.kaggle.com/docs/notebooks)) |
| **`kaggle datasets version -p …`** | Yes if API creds in session | Best automated backup; keep upload dir slim ([API metadata](https://github.com/Kaggle/kaggle-api/blob/main/docs/datasets_metadata.md)) |
| Google Drive mount | **No** | Use `gdown` for inbound only ([SO](https://stackoverflow.com/questions/59715317/mount-google-drive-in-kaggle-notebook)) |
| `/kaggle/tmp` | Session only | Caches/weights downloads |

## Agent checklist before `kernels push`

- [ ] No unbounded `while` around work that can fail in &lt;1s without backoff + max fails
- [ ] Asserts do not require files the notebook never writes
- [ ] HF / pip / git clones not under `/kaggle/working` unless deleted before finish
- [ ] Checkpoint schema is **one** small JSON + few artifacts, not one directory per failed attempt
- [ ] Self-contained `.ipynb` embeds sources; metadata id matches account
- [ ] Download/verify plan uses CLI; verifier rejects plan-only JSON
- [ ] Document: not Equal-cat / not competition metric unless that is the true goal
- [ ] If the notebook has **extra rounds** under nested `GATE_OUT`, pin a stable work dir and reuse models (see RewardStableDiffusion unexpected-source row)

## After an ERROR

1. Download logs + output zip immediately (before delete).
2. Classify: retry-storm / disk / OOM / dtype / dependency / queue cancel.
3. Fix notebook; add regression smoke that would have caught it in &lt;2 minutes.
4. Append the failure to the project’s `research/notes/*kaggle*failures*` log.
5. Only then repush — never “hope” a 10h rerun.

## References

- https://www.kaggle.com/docs/notebooks (20 GB working, Save & Run All, attach notebook output)
- https://github.com/Kaggle/kaggle-api/blob/main/docs/datasets_metadata.md
- https://www.kaggle.com/discussions/questions-and-answers/310434 (dataset version from notebook outputs)
- https://stackoverflow.com/questions/59715317/mount-google-drive-in-kaggle-notebook
- Unsloth #534 — disk full on Kaggle 20 GB saves
