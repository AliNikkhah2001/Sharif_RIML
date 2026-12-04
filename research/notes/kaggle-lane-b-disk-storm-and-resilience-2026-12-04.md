# Lane-B failure autopsy + resilience (2026-12-04)

## Verdict

**Not primarily GPU OOM or wall-clock timeout.** Meysam Lane-B ran ~**9.6h** then died with `OSError: [Errno 28] No space left on device` while writing `__results__.html`. Disk was already filled by a **retry storm**.

## Root cause chain

1. Baseline / round called `clear_feat_wins_entry.main()` → `short_reno_gate_entry.write_plan` → `_assert_plan_files_clear`.
2. Assert did `Path('/kaggle/working/kernel-metadata.json').read_text()` because `HERE` was `/kaggle/working` after materialize/import.
3. **`kernel-metadata.json` was never written** into working (Kaggle push does not drop it next to decoded `.py` unless the notebook does).
4. `FileNotFoundError` raised in &lt;1s.
5. Notebook cell 4 loop: `while remaining() > 900: try cfe.main(); except: write traceback; copy status` — **no failure budget, no backoff**.
6. Result: **~436,888** `round_*/status.json` + equal number of `_traceback.txt` (completed always `[]`). Zip ~466MB of junk; **0 PNG / 0 `.pt`**.
7. Finalizer nbconvert then hit Errno 28.

Cyrus longrun download locally empty; both Lane-B kernels were **deleted** to free T4x2 for the short gate (which later COMPLETED).

## Official constraints (saved in skill)

- `/kaggle/working` ≈ **20 GB** persisted ([Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)).
- Scratch `/kaggle/tmp` not durable.
- **No Colab-style Drive mount**; use `gdown` inbound + **`kaggle datasets version`** for mid-run backup ([SO](https://stackoverflow.com/questions/59715317/mount-google-drive-in-kaggle-notebook), [Kaggle API dataset metadata](https://github.com/Kaggle/kaggle-api/blob/main/docs/datasets_metadata.md)).
- Chain notebook outputs as inputs for resume.

## Cross-project skill

`~/.cursor/skills/kaggle-scheduled-run-resilience/` (also copied under this repo `.cursor/skills/`).

## Accounts

Use **two notebooks** (same code, different `kernel-metadata.id`):

| Slot | User | Role |
|------|------|------|
| tertiary | cyrusgreatpowerful | Lane-B copy A (~19h GPU left as of 2026-12-04) |
| quaternary | meysamaghili425354 | Lane-B copy B (~10h left) |

Parallel is fine (separate accounts). Do **not** start Lane-B until short-gate noun Read is scheduled or you explicitly want more candidates — short gate steps 2–3 already succeeded.
