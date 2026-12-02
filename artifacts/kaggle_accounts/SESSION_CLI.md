# Session manager CLI

Live dual-account Kaggle controller for the next 8 hours.

```bash
# one-shot table
.venv/bin/python artifacts/kaggle_accounts/session_manager.py status

# live 8h loop (tqdm + rich table): auto-push, poll, download
.venv/bin/python artifacts/kaggle_accounts/session_manager.py run --hours 8

# or keep laptop awake
bash artifacts/kaggle_accounts/run_session.sh 8
```

State file: `artifacts/session_run/status.json`  
Log: `artifacts/session_run/session.log`  
Plan: `artifacts/kaggle_accounts/session_plan.json`

Jobs managed: path2/3/4/5 suites → then heldout-eval (needs teacher + selection + export datasets).
