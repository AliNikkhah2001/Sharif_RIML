#!/usr/bin/env python3
"""Poll teacher-test shards; download outputs on COMPLETE."""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AS_SH = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"
JOBS = [
    ("primary", "alinikkhah2001/reno-teacher-testonly1-0-of-2", ROOT / "artifacts/kaggle_teacher_test_only_s0_output"),
    ("secondary", "alinikkhahiyan/reno-teacher-testonly1-1-of-2", ROOT / "artifacts/kaggle_teacher_test_only_s1_output"),
]
STATUS_PATH = ROOT / "artifacts/teacher_test_live_status.json"
LOG = ROOT / "artifacts/monitor_teacher_testonly1.log"


def run(acct: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(AS_SH), acct, *args],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(ROOT),
    )


def parse_status(text: str) -> str:
    for tok in ("COMPLETE", "ERROR", "CANCELLED", "RUNNING", "QUEUED"):
        if tok in text:
            return tok
    return "UNKNOWN"


def main() -> None:
    os.chdir(ROOT)
    state = {slug: {"status": None, "downloaded": (out / ".downloaded").is_file()} for _, slug, out in JOBS}
    deadline = time.time() + 10 * 3600
    with LOG.open("a") as log:
        while time.time() < deadline:
            utc = datetime.now(timezone.utc).isoformat()
            snap = {"utc": utc, "jobs": {}}
            all_done = True
            for acct, slug, out in JOBS:
                r = run(acct, "kernels", "status", slug)
                raw = ((r.stdout or "") + (r.stderr or "")).strip()
                line = raw.splitlines()[-1] if raw else "no-output"
                st = parse_status(line)
                if state[slug]["status"] != st:
                    msg = f"{utc} {slug} {st}"
                    print(msg, flush=True)
                    log.write(msg + "\n")
                    log.flush()
                    state[slug]["status"] = st
                snap["jobs"][slug] = {"account": acct, "status": st, "raw": line, "downloaded": state[slug]["downloaded"]}
                if st == "COMPLETE" and not state[slug]["downloaded"]:
                    out.mkdir(parents=True, exist_ok=True)
                    print(f"downloading {slug}", flush=True)
                    d = run(acct, "kernels", "output", slug, "-p", str(out), "-o", "-q")
                    log.write(f"download {slug} exit={d.returncode}\n")
                    log.flush()
                    if d.returncode == 0:
                        (out / ".downloaded").write_text(utc + "\n")
                        state[slug]["downloaded"] = True
                        snap["jobs"][slug]["downloaded"] = True
                if st not in ("COMPLETE", "ERROR", "CANCELLED"):
                    all_done = False
                elif st == "COMPLETE" and not state[slug]["downloaded"]:
                    all_done = False
                elif st in ("ERROR", "CANCELLED"):
                    all_done = all_done  # terminal failure still ends wait for that job
            STATUS_PATH.write_text(json.dumps(snap, indent=2) + "\n")
            if all_done:
                print("ALL_TERMINAL", json.dumps(state), flush=True)
                log.write("ALL_TERMINAL\n")
                break
            time.sleep(180)
        else:
            print("MONITOR_TIMEOUT", flush=True)
            log.write("MONITOR_TIMEOUT\n")


if __name__ == "__main__":
    main()
