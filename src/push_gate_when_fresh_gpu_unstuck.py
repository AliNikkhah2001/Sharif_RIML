#!/usr/bin/env python3
"""After a fresh-account GPU smoke COMPLETE, push the Lane-B ≥10h longrun.

Deep T4 queues must not be followed by another toy job. Policy:
`research/notes/kaggle-cpu-short-vs-gpu-long-policy-2026-12-02.md`.
Does not touch primary. Does not fabricate noun_gate_pass / Equal-cat.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"
OUT = ROOT / "artifacts/push_gate_when_fresh_gpu_unstuck"
OUT.mkdir(parents=True, exist_ok=True)
STATUS = OUT / "status.json"
EVENTS = OUT / "events.jsonl"

# 2026-12-02 evening: T4 queue drained; live jobs are short ReNO gates (RUNNING).
# Do not cancel — download on COMPLETE, then noun Read. Lane-B longrun can follow
# on remaining weekly quota if noun gate needs more trajectories.
ACCOUNTS = (
    {
        "slot": "quaternary",
        "user": "meysamaghili425354",
        "smoke": "meysamaghili425354/reno-short-multireward-gate-v1",
        "gate_dir": "notebooks/kaggle_short_reno_gate_selfcontained_meysam",
        "gate_id": "meysamaghili425354/reno-short-multireward-gate-v1",
        "download_dir": "artifacts/kaggle_meysam_gate_download",
        "download_on_complete": True,
    },
    {
        "slot": "tertiary",
        "user": "cyrusgreatpowerful",
        "smoke": "cyrusgreatpowerful/reno-short-multireward-gate-v1",
        "gate_dir": "notebooks/kaggle_short_reno_gate_selfcontained_cyrus",
        "gate_id": "cyrusgreatpowerful/reno-short-multireward-gate-v1",
        "download_dir": "artifacts/kaggle_cyrus_gate_download",
        "download_on_complete": True,
    },
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def event(kind: str, **payload) -> None:
    row = {"ts": utc_now(), "kind": kind, **payload}
    with EVENTS.open("a") as f:
        f.write(json.dumps(row) + "\n")


def write_status(data: dict) -> None:
    data = {**data, "ts": utc_now(), "script": "src/push_gate_when_fresh_gpu_unstuck.py"}
    STATUS.write_text(json.dumps(data, indent=2) + "\n")


def run_as(slot: str, *args: str) -> tuple[int, str]:
    cmd = ["bash", str(KAGGLE_AS), slot, *args]
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def parse_status(text: str) -> str | None:
    for token in ("COMPLETE", "RUNNING", "QUEUED", "ERROR", "CANCELLED"):
        if f"KernelWorkerStatus.{token}" in text or f'"{token}"' in text:
            return token
        if f"status \"{token}\"" in text or f"status {token}" in text.lower():
            return token
    if "has status" in text:
        # e.g. has status "KernelWorkerStatus.QUEUED"
        if "QUEUED" in text:
            return "QUEUED"
        if "RUNNING" in text:
            return "RUNNING"
        if "COMPLETE" in text:
            return "COMPLETE"
        if "ERROR" in text:
            return "ERROR"
    return None


def smoke_status(acc: dict) -> str | None:
    code, text = run_as(acc["slot"], "kernels", "status", "-k", acc["smoke"])
    st = parse_status(text)
    event("smoke_poll", slot=acc["slot"], smoke=acc["smoke"], code=code, status=st, tail=text[-300:])
    return st


def push_gate(acc: dict) -> dict:
    """Push Lane-B longrun (name kept for status schema compatibility)."""
    code, text = run_as(acc["slot"], "kernels", "push", "-p", acc["gate_dir"])
    ok = code == 0 and "successfully pushed" in text.lower()
    event("longrun_push", slot=acc["slot"], kernel=acc["gate_id"], code=code, ok=ok, tail=text[-500:])
    return {"ok": ok, "code": code, "tail": text[-500:]}


def load_prior() -> dict:
    if STATUS.is_file():
        try:
            return json.loads(STATUS.read_text())
        except Exception:
            return {}
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=180)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    prior = load_prior()
    pushed = set(prior.get("pushed_gates") or [])

    while True:
        snapshot = {"accounts": {}, "pushed_gates": sorted(pushed)}
        for acc in ACCOUNTS:
            st = smoke_status(acc)
            snapshot["accounts"][acc["slot"]] = {
                "smoke": acc["smoke"],
                "status": st,
                "gate_id": acc["gate_id"],
                "gate_pushed": acc["gate_id"] in pushed,
            }
            if acc["gate_id"] in pushed:
                continue
            if st == "COMPLETE":
                # Download completed kernel outputs; do not re-push the same kernel.
                out_dir = ROOT / acc.get(
                    "download_dir",
                    f"artifacts/kaggle_{acc['user']}_gate_download",
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                code, text = run_as(
                    acc["slot"],
                    "kernels",
                    "output",
                    "-k",
                    acc["gate_id"],
                    "-p",
                    str(out_dir),
                )
                ok = code == 0
                event("longrun_download", slot=acc["slot"], kernel=acc["gate_id"], code=code, ok=ok, tail=text[-500:])
                if ok:
                    pushed.add(acc["gate_id"])
                    snapshot["accounts"][acc["slot"]]["gate_pushed"] = True
                    snapshot["accounts"][acc["slot"]]["download_dir"] = str(out_dir)
                    # CPU post-process: inventory + noun Read worklist (not Equal-cat).
                    pp = subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "src/process_clear_feat_longrun_download.py"),
                            "--download",
                            str(out_dir),
                        ],
                        cwd=str(ROOT),
                        capture_output=True,
                        text=True,
                    )
                    event(
                        "longrun_postprocess",
                        slot=acc["slot"],
                        code=pp.returncode,
                        tail=((pp.stdout or "") + (pp.stderr or ""))[-500:],
                    )
                    snapshot["accounts"][acc["slot"]]["postprocess_code"] = pp.returncode
                else:
                    snapshot["accounts"][acc["slot"]]["download_error"] = text[-500:]
            elif st == "RUNNING":
                snapshot["note"] = "Lane-B longrun RUNNING; wait for COMPLETE then download"
            elif st == "QUEUED":
                snapshot.setdefault("notes", []).append(f"{acc['slot']} longrun still QUEUED (T4 capacity)")
        snapshot["pushed_gates"] = sorted(pushed)
        write_status(snapshot)
        if args.once or not args.watch:
            break
        if len(pushed) >= len(ACCOUNTS):
            event("all_pushed")
            break
        time.sleep(max(30, args.interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
