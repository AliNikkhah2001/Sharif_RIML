#!/usr/bin/env python3
"""Poll meysam/cyrus reno-short gates after the protobuf staged-install fix.

- On meysam ERROR (old resolver): re-push fixed self-contained notebook.
- On COMPLETE: download outputs into artifacts/kaggle_*_gate_download.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"
LOG = ROOT / "artifacts/kaggle_accounts/logs/gate_protobuf_fix_watch.log"
EVENTS = ROOT / "artifacts/kaggle_accounts/logs/gate_protobuf_fix_events.jsonl"

ACCOUNTS = (
    {
        "slot": "tertiary",
        "kid": "cyrusgreatpowerful/reno-short-multireward-gate-v1",
        "push_dir": ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_cyrus",
        "download_dir": ROOT / "artifacts/kaggle_cyrus_gate_download",
        "repush_on_error": True,
    },
    {
        "slot": "quaternary",
        "kid": "meysamaghili425354/reno-short-multireward-gate-v1",
        "push_dir": ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_meysam",
        "download_dir": ROOT / "artifacts/kaggle_meysam_gate_download",
        "repush_on_error": True,
    },
)


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{_ts()} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def event(payload: dict) -> None:
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with EVENTS.open("a") as f:
        f.write(json.dumps({"ts": _ts(), **payload}) + "\n")


def run_as(slot: str, *args: str, timeout: int = 600) -> tuple[int, str]:
    cmd = ["bash", str(AS), slot, *args]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
    text = (p.stdout or "") + (p.stderr or "")
    # drop upgrade noise
    lines = [ln for ln in text.splitlines() if "outdated" not in ln.lower()]
    return p.returncode, "\n".join(lines)


def status(slot: str, kid: str) -> str:
    code, text = run_as(slot, "kernels", "status", "-k", kid, timeout=120)
    for token in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "CANCELLED"):
        if token in text:
            return token
    return f"UNKNOWN:{code}:{text[-200:]}"


def push(slot: str, path: Path) -> str:
    code, text = run_as(slot, "kernels", "push", "-p", str(path), timeout=300)
    event({"action": "push", "slot": slot, "code": code, "tail": text[-800:]})
    return text


def download(slot: str, kid: str, dest: Path) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    code, text = run_as(slot, "kernels", "output", "-k", kid, "-p", str(dest), timeout=900)
    event({"action": "download", "slot": slot, "kid": kid, "code": code, "tail": text[-800:]})
    return text


def main() -> int:
    log("watch_start")
    pushed_meysam = False
    done: set[str] = set()
    for i in range(180):  # ~6h at 120s
        for acc in ACCOUNTS:
            st = status(acc["slot"], acc["kid"])
            log(f"{acc['slot']} {acc['kid']} -> {st}")
            event({"action": "status", "slot": acc["slot"], "kid": acc["kid"], "status": st})
            key = acc["slot"]
            if st == "ERROR" and acc["repush_on_error"] and not pushed_meysam:
                log(f"repush_on_error {acc['slot']}")
                out = push(acc["slot"], acc["push_dir"])
                log(f"repush_tail {out[-400:]}")
                if "successfully pushed" in out.lower():
                    pushed_meysam = True
            if st == "COMPLETE" and key not in done:
                log(f"download_complete {acc['slot']}")
                download(acc["slot"], acc["kid"], acc["download_dir"])
                done.add(key)
            if st == "ERROR" and not acc["repush_on_error"] and key not in done:
                log(f"download_error_logs {acc['slot']}")
                download(acc["slot"], acc["kid"], acc["download_dir"])
                done.add(key)
        if len(done) == len(ACCOUNTS) and pushed_meysam:
            break
        # if cyrus complete and meysam already pushed+complete, stop early
        if "tertiary" in done and "quaternary" in done:
            break
        time.sleep(120)
    log("watch_end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
