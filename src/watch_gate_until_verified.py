#!/usr/bin/env python3
"""Long-lived watcher: poll short ReNO gates via en0 until verified download.

Uses kaggle_as_en0 for output/push. Fail-closed verify via
verify_short_reno_gate_download. Not Equal-cat.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kaggle_en0_api import kernel_status  # noqa: E402
from verify_short_reno_gate_download import gate_download_ok  # noqa: E402

AS = ROOT / "artifacts/kaggle_accounts/kaggle_as_en0.sh"
LOG = ROOT / "artifacts/kaggle_accounts/logs/watch_gate_until_verified.log"
STATUS = ROOT / "artifacts/watch_gate_until_verified_status.json"
INTERVAL = 300  # 5 min
MAX_H = 36
GATES = (
    (
        "tertiary",
        "cyrusgreatpowerful",
        "reno-short-multireward-gate-v1",
        ROOT / "artifacts/kaggle_cyrus_gate_download",
        ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_cyrus",
    ),
    (
        "quaternary",
        "meysamaghili425354",
        "reno-short-multireward-gate-v1",
        ROOT / "artifacts/kaggle_meysam_gate_download",
        ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_meysam",
    ),
)


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{ts()} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def run_as(slot: str, *args: str, timeout: int = 600) -> str:
    p = subprocess.run(
        ["bash", str(AS), slot, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )
    return "\n".join(
        ln
        for ln in ((p.stdout or "") + (p.stderr or "")).splitlines()
        if "outdated" not in ln.lower()
    )


def main() -> int:
    log("watch_start goal=steps_2_3_verified_download")
    last_push: dict[str, float] = {}
    cooldown = 20 * 60
    end = time.time() + MAX_H * 3600
    while time.time() < end:
        snap: dict = {"gate": {}, "done": False}
        for slot, owner, slug, dest, push_path in GATES:
            kid = f"{owner}/{slug}"
            st = kernel_status(slot, owner, slug)
            snap["gate"][slot] = st
            log(f"{slot} {kid} -> {st}")
            if st == "RUNNING":
                # Heartbeat: pull logs tail so overnight ERROR is visible early.
                try:
                    logs = run_as(slot, "kernels", "logs", kid, timeout=180)
                    Path(ROOT / "artifacts/kaggle_accounts/logs" / f"{slot}_gate_live.log").write_text(
                        logs[-120000:] + "\n"
                    )
                    for key in (
                        "Traceback",
                        "RuntimeError",
                        "dtype_smoke_apply_backward_ok",
                        "memsave_conv_dtype",
                        "=== [",
                        "abort_systemic",
                    ):
                        if key in logs:
                            log(f"live_log {slot} has {key}")
                except Exception as exc:  # noqa: BLE001
                    log(f"live_log {slot} failed: {type(exc).__name__}")
            if st == "COMPLETE":
                dest.mkdir(parents=True, exist_ok=True)
                # Prefer gate artifacts only — never pull hf-cache / __pycache__.
                out = run_as(
                    slot,
                    "kernels",
                    "output",
                    kid,
                    "-p",
                    str(dest),
                    "-o",
                    "--file-pattern",
                    r"short_reno_gate/.*",
                    timeout=1800,
                )
                log(f"download {slot}: {out[-240:]}")
                ok = gate_download_ok(dest)
                snap["download_ok"] = ok
                snap["winner"] = slot
                STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
                if ok:
                    log(f"GOAL_STEPS_2_3_COMPLETE slot={slot} dest={dest}")
                    return 0
                log(f"COMPLETE but verify failed dest={dest}; will treat as ERROR")
                st = "ERROR"
            if st == "ERROR":
                now = time.time()
                if now - last_push.get(slot, 0) >= cooldown:
                    out = run_as(slot, "kernels", "push", "-p", str(push_path), timeout=300)
                    log(f"repush {slot}: {out[-240:]}")
                    if "successfully pushed" in out.lower():
                        last_push[slot] = now
            # FORBIDDEN/QUEUED/RUNNING: wait
        STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
        time.sleep(INTERVAL)
    log("watch_end without verified download")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
