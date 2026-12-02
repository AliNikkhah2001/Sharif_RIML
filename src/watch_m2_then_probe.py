#!/usr/bin/env python3
"""Poll M2 full-train summary, then run multi-sample oracle probe on best ckpt.

Not Equal-cat BLIP. Not a promotion. Detach-safe.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_OUT = ROOT / "artifacts/teacher_joint_m2_full_2026-12-02"
SUMMARY = TRAIN_OUT / "summary.json"
PROBE_OUT = ROOT / "artifacts/m2_multisample_val_probe_2026-12-02"
STATUS = TRAIN_OUT / "watch_probe_status.json"
PY = ROOT / ".venv-tto/bin/python"
PROBE = ROOT / "src/m2_multisample_val_probe.py"


def write_status(**kw):
    payload = {"ts": datetime.now(timezone.utc).isoformat(), **kw}
    STATUS.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    deadline = time.time() + 6 * 3600
    write_status(state="waiting_for_summary", summary=str(SUMMARY))
    while time.time() < deadline:
        if SUMMARY.is_file():
            break
        time.sleep(30)
    else:
        write_status(state="timeout_no_summary")
        return 1

    data = json.loads(SUMMARY.read_text())
    trials = data.get("trials") or []
    if not trials:
        write_status(state="empty_trials", summary=data)
        return 2
    best = max(trials, key=lambda t: t.get("relative_improvement_vs_identity", -1e9))
    ckpt = ROOT / best["checkpoint"]
    if not ckpt.is_file():
        # fall back to label_best.pt in train out
        alt = TRAIN_OUT / f"{best['label']}_best.pt"
        ckpt = alt if alt.is_file() else TRAIN_OUT / f"{best['label']}_last.pt"
    write_status(state="probing", ckpt=str(ckpt), trial=best.get("label"))
    PROBE_OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PY),
        str(PROBE),
        "--ckpt",
        str(ckpt),
        "--k",
        "8",
        "--device",
        "cpu",
        "--out",
        str(PROBE_OUT),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT))
    write_status(state="probe_done", returncode=proc.returncode, ckpt=str(ckpt))
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
