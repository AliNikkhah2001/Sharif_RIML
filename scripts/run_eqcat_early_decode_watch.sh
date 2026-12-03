#!/usr/bin/env bash
# Wait for early Equal-cat clear-feat decode to finish, stage/score, resume 5k.
# Fence: do not claim >0.6135 until official mean is parsed and Read-audited.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DECODE=artifacts/reports/equal_cat_clearfeat_decode_180_2026-12-04
LOG=/tmp/riml_eqcat_early_watch.log
PY=.venv/bin/python
BANK=artifacts/reports/massive_clear_feat_5k_2026-12-03

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

ledger_lines() {
  if [[ -f "$DECODE/campaign/ledger.jsonl" ]]; then
    wc -l <"$DECODE/campaign/ledger.jsonl" | tr -d ' '
  else
    echo 0
  fi
}

log "watching early Equal-cat decode"
while pgrep -f "equal_cat_clearfeat_decode_180.py" >/dev/null 2>&1; do
  log "decode_alive ledger_lines=$(ledger_lines)"
  sleep 120
done
log "decode process gone; ledger_lines=$(ledger_lines)"

# Stage adapters from campaign ledger if needed
if ! ls "$DECODE"/adapter_color_* >/dev/null 2>&1; then
  log "staging adapters from campaign ledger"
  "$PY" -u src/equal_cat_clearfeat_decode_180.py \
    --seed-grid artifacts/equal_cat_blip_vqa_followon/seed_grid.json \
    --out "$DECODE" --skip-campaign --n 32 --shortlist 8 \
    --not-equal-cat-until-official-score >>"$DECODE/early_decode.log" 2>&1 || log "stage_failed"
fi

"$PY" src/equal_cat_blip_vqa_followon.py --print-score-command >"$DECODE/OFFICIAL_BLIP_COMMANDS.sh" || true
for d in "$DECODE"/adapter_color_* "$DECODE"/adapter_shape_* "$DECODE"/adapter_texture_*; do
  [[ -d "$d" ]] || continue
  OUT_ABS=$(readlink -f "$d")
  RUNNER="$d/run_official_blip.sh"
  sed "s|<OUT>|$OUT_ABS|g" "$DECODE/OFFICIAL_BLIP_COMMANDS.sh" >"$RUNNER"
  chmod +x "$RUNNER"
  log "scoring $OUT_ABS"
  if bash "$RUNNER" >"$d/blip_vqa_stdout.txt" 2>"$d/blip_vqa_stderr.txt"; then
    log "BLIP_OK $d"
  else
    log "BLIP_FAIL $d"
  fi
done

"$PY" - <<'PY'
import json, re
from pathlib import Path
from datetime import datetime, timezone
root = Path("artifacts/reports/equal_cat_clearfeat_decode_180_2026-12-04")
RANDOM = 0.6135
means = {}
for p in sorted(root.glob("adapter_*")):
    if not p.is_dir():
        continue
    text = ""
    for name in ("blip_vqa_stdout.txt", "blip_vqa_stderr.txt"):
        f = p / name
        if f.exists():
            text += f.read_text(errors="ignore") + "\n"
    # Common CompBench patterns
    m = re.findall(r"BLIP-VQA score:\s*([0-9]*\.?[0-9]+)", text)
    if not m:
        m = re.findall(r"(?:mean|avg|Average|score)\s*[:=]\s*([0-9]*\.?[0-9]+)", text, flags=re.I)
    nums = [float(x) for x in m]
    means[p.name] = {"parsed_numbers": nums[-5:], "blip_vqa_score": nums[-1] if nums else None, "stdout_tail": text[-800:]}
cat_means = {}
for cat in ("color", "shape", "texture"):
    hits = [v["blip_vqa_score"] for k, v in means.items() if cat in k and v.get("blip_vqa_score") is not None]
    if hits:
        cat_means[cat] = hits[-1]
eq = None
if len(cat_means) == 3:
    eq = sum(cat_means.values()) / 3.0
summary = {
    "schema": "equal-cat-clearfeat-score-attempt-v1",
    "ts": datetime.now(timezone.utc).isoformat(),
    "not_equal_cat_blip": eq is None,
    "category_means_parsed": cat_means,
    "equal_cat_mean_parsed": eq,
    "random_baseline": RANDOM,
    "clears_random_0_6135": bool(eq is not None and eq > RANDOM),
    "per_adapter": means,
    "note": "Parsed from BLIP stdout/stderr; verify against official summary files before promotion.",
}
(root / "SCORE_ATTEMPT.json").write_text(json.dumps(summary, indent=2) + "\n")
(root / "GOAL_EQUAL_CAT.md").write_text(
    f"# Equal-cat score attempt\n\n"
    f"- parsed equal-cat mean: `{eq}`\n"
    f"- clears 0.6135: `{bool(eq is not None and eq > RANDOM)}`\n"
    f"- category means: `{cat_means}`\n"
    f"- fence: require Read audit + file check before claim\n"
)
print(json.dumps({"equal_cat_mean_parsed": eq, "clears": bool(eq is not None and eq > RANDOM), "cats": cat_means}))
PY

log "resume Idea A 5k watchdog"
nohup bash scripts/run_massive_clear_feat_watchdog.sh >>"$BANK/logs/watchdog_outer.log" 2>&1 &
# After-5k waiter: skip re-decode if adapters already exist
nohup bash scripts/run_equal_cat_clearfeat_decode_after_5k.sh >>/tmp/riml_eqcat_decode.log 2>&1 &
bash scripts/push_massive_clear_feat_progress.sh >>/tmp/mcf_push_hourly.log 2>&1 || true
log "DONE early eqcat watch"
