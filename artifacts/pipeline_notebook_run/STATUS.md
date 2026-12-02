# Current pipeline status (2026-11-22T13:25:19.517103+00:00)

## Teacher data
- **shard0**: COMPLETE locally from fresh12 — **633 / 633** (missing 0)
- **shard1**: fresh15-1 RUNNING on Kaggle (resume from fresh7; restored 435, ~192 remaining)
- Combined once fresh15 finishes: target **1260**

## Progress logging fix (queued for next resume)
- Runner now tees generation logs to the Kaggle UI and polls `status.json` with **tqdm**
- Embedded teacher `.py` left unchanged so resume provenance stays valid

## Non-blockers while GPU runs
- CPU: `pipeline-inventory-cpu` (attached fresh12-0 + fresh7-1)
- Local: path 1–5 smoke outputs already on disk; mapper/export still need full teacher merge
- Second Kaggle account: API token still required (browser profiles not logged into Kaggle)

## Still blocked on fresh15 (or next resume)
Merge → export safetensors → mapper sweep → held-out eval → Section 8 GPU → main_results.json
