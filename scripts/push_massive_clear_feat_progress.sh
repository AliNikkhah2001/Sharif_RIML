#!/usr/bin/env bash
# Periodic commit+push of ledger/status/REPORT (not bulk PNGs).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/reports/massive_clear_feat_5k_2026-12-03
export GIT_AUTHOR_NAME='Ali Nikkhah'
export GIT_AUTHOR_EMAIL='alinikkhah2001@users.noreply.github.com'
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"

python3 - <<'PY'
import json
from pathlib import Path
out = Path("artifacts/reports/massive_clear_feat_5k_2026-12-03")
st = json.loads((out / "status.json").read_text())
c = st.get("counts", {})
(out / "REPORT.md").write_text(
    f"""# Massive clear-feat campaign report

Updated: {st.get('ts')}
Idea: `{st.get('idea')}`

## Live counts
- successes: **{st.get('n_success')}** / 2000 (train={c.get('success_train')}, val={c.get('success_val')}) [retarget]
- majors (Δ≥0.20): {c.get('major_total')} (train={c.get('major_train')}, val={c.get('major_val')})
- attempts: {c.get('attempts')} (errors={c.get('errors')})
- last: `{st.get('last_attempt_key')}` success={st.get('last_success')} Δ={st.get('last_delta')} wall={st.get('last_wall_sec')}s

## Honesty
BLIP-rr diagnostic only. Sealed Equal-cat gate remains open until official CompBench Disentangled BLIP-VQA > 0.6135.
"""
)
# Refresh persistence report if evaluator script exists.
import subprocess, sys
script = Path("src/massive_clear_feat_eval_persist.py")
if script.is_file():
    subprocess.run([sys.executable, str(script)], check=False)
print("n_success", st.get("n_success"))
PY

python3 scripts/refresh_clear_feat_interim_status.py "$OUT" || true

git add "$OUT/REPORT.md" "$OUT/status.json" "$OUT/ledger.jsonl" "$OUT/eval" "$OUT/GOAL_STATUS.md" "$OUT/INTERIM_STATUS.md" "$OUT/EQUAL_CAT_STAGING.md" || true
git add "$OUT"/read_audit_majors_*.json 2>/dev/null || true
# Parallel-agent analysis (md/json only — no PNGs)
if [[ -d "$OUT/analysis" ]]; then
  git add "$OUT/analysis/"*.md "$OUT/analysis/"*.json 2>/dev/null || true
fi
# Keep push helper + campaign source current when parallel agents patch them
git add scripts/push_massive_clear_feat_progress.sh scripts/refresh_clear_feat_interim_status.py src/massive_clear_feat_campaign.py src/analyze_massive_clear_feat_clusters.py 2>/dev/null || true
if git diff --cached --quiet; then
  echo "no progress changes"
  exit 0
fi
n=$(python3 -c "import json; print(json.load(open('$OUT/status.json')).get('n_success',0))")
git commit -m "chore: massive clear-feat progress update (successes=${n})" || true
git push origin HEAD || true
