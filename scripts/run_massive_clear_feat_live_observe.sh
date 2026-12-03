#!/usr/bin/env bash
# Launch web dashboard + TensorBoard + optional CLI for clear-feat campaign.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${OUT:-$ROOT/artifacts/reports/massive_clear_feat_5k_2026-12-03}"
PY="${PY:-$ROOT/.venv/bin/python}"
PORT="${PORT:-8765}"
TB_PORT="${TB_PORT:-6006}"
LOGDIR="$OUT/logs"
mkdir -p "$LOGDIR" "$OUT/tb"

echo "Campaign observe"
echo "  web:        http://127.0.0.1:${PORT}/"
echo "  tensorboard http://127.0.0.1:${TB_PORT}/ (logdir $OUT/tb)"
echo "  out:        $OUT"

# TB event writer + web (no CLI in background so logs stay clean)
nohup "$PY" -u src/massive_clear_feat_live_monitor.py --out "$OUT" --web --tb \
  --host 127.0.0.1 --port "$PORT" \
  >>"$LOGDIR/live_monitor.log" 2>&1 &
echo $! >"$LOGDIR/live_monitor.pid"
echo "monitor pid $(cat "$LOGDIR/live_monitor.pid")"

# TensorBoard UI
if "$PY" -c "import tensorboard" 2>/dev/null; then
  nohup "$PY" -m tensorboard.main --logdir "$OUT/tb" --host 127.0.0.1 --port "$TB_PORT" \
    --reload_interval 5 \
    >>"$LOGDIR/tensorboard.log" 2>&1 &
  echo $! >"$LOGDIR/tensorboard.pid"
  echo "tensorboard pid $(cat "$LOGDIR/tensorboard.pid")"
else
  echo "tensorboard package missing; web dashboard still up"
fi

# Foreground CLI (tqdm + rich)
exec "$PY" -u src/massive_clear_feat_live_monitor.py --out "$OUT" --cli
