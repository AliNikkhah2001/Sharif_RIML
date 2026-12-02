# Overnight plan (≈10 h sleep window) — 2026-11-23

Laptop stays on. Orchestrator: `artifacts/kaggle_accounts/overnight_orchestrator.py`  
Log: `artifacts/overnight_run/orchestrator.log`  
Status: `artifacts/overnight_run/status.json`

## Goal by morning

1. Finish mapper trials **4–8** (download + push), dual-account.
2. Write **selection.json** once each of m1/m2/m3 has ≥1 complete trial.
3. Start **path4** then **path2** real GPU on free slots (export only — not blocked on selection).
4. Refresh primary OAuth periodically so CLI does not die mid-night.

## Explicitly NOT overnight (blockers)

| Work | Blocker |
|------|---------|
| Held-out image gen | Needs frozen SD-Turbo **input dataset** staged on Kaggle + selection; not uploaded as a ready mount tonight |
| Official BLIP-VQA | Needs held-out images + CompBench/BLIP pins |
| Main Results number fill | Needs VQA artifacts |
| Path acceptance VQA | Needs VQA protocol |
| Invented metrics / Jira writes | Forbidden |

## Schedule (orchestrator logic)

```text
loop every ~2 min until deadline (~10h):
  refresh primary OAuth every 90 min
  for each known COMPLETE kernel without local metrics → download
  if account GPU slot free:
    push next missing mapper trial (5→8) preferring
      primary: odd trials, secondary: even (already used pattern)
  when m1+m2+m3 all present locally → run select_mapper_checkpoints
  if mapper queue empty and path not started:
    secondary → path4-real; when free → path2-real
    primary  → path3-real; when free → path5-real
  never cancel RUNNING kernels
```

## Needs (inputs already available)

- Datasets: `*/mapper-real-export-v1` on both accounts  
- Built notebooks: `artifacts/kaggle_mapper_export_built/{primary,secondary}_t{5..8}`  
- Path notebooks: `artifacts/kaggle_path{2,3,4,5}_real_export_v1`  
- Tokens: primary refresh via `credentials.json`; secondary `KGAT` in `accounts/secondary/access_token`

## Morning checklist

1. Read `artifacts/overnight_run/status.json`
2. Confirm trials 0–8 + selection
3. Check path kernel statuses / download outputs
4. Next human/agent step: stage SD-Turbo inputs → held-out → VQA


## Live status at lights-out (2026-11-23 ~02:55 +0330)

- Trials **0–4** downloaded locally (m1+m2 covered; **m3 still missing** → needs trials 6–8).
- Trials **5–6** were pushed to Kaggle earlier; status/API later returned **403** on both accounts.
- Orchestrator + supervisor installed; they **retry auth every 10 minutes** if 403, then continue mapper→selection→paths.
- **Held-out / VQA will NOT run overnight** (SD-Turbo inputs not staged).
- Morning: if still 403, re-auth primary (`kaggle auth login` / new API token) and secondary KGAT; then re-run supervisor or push remaining trials.

Watch files:
- `artifacts/overnight_run/status.json`
- `artifacts/overnight_run/orchestrator.log`
- `artifacts/overnight_run/supervisor.log`
