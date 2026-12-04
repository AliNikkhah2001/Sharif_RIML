#!/usr/bin/env python3
"""Single durable overnight supervisor for short ReNO gates.

- Polls status via en0 REST every 5 min (no kernels-logs hang).
- On COMPLETE: downloads short_reno_gate/* only and verifies.
- On ERROR: cooldown-repush hardened selfcontained notebooks.
- Heartbeats to artifacts/overnight_tight_poll_status.json.
Not Equal-cat.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kaggle_en0_api import kernel_status  # noqa: E402
from verify_short_reno_gate_download import gate_download_ok  # noqa: E402

AS = ROOT / "artifacts/kaggle_accounts/kaggle_as_en0.sh"
LOG = ROOT / "artifacts/kaggle_accounts/logs/overnight_gate_supervisor.log"
STATUS = ROOT / "artifacts/overnight_tight_poll_status.json"
INTERVAL = 120
MAX_H = 16
PUSH_COOLDOWN = 20 * 60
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
    log("supervisor_start")
    last_push: dict[str, float] = {}
    end = time.time() + MAX_H * 3600
    while time.time() < end:
        snap: dict = {"gate": {}, "done": False}
        try:
            for slot, owner, slug, dest, push_path in GATES:
                kid = f"{owner}/{slug}"
                try:
                    st = kernel_status(slot, owner, slug)
                except Exception as exc:  # noqa: BLE001
                    st = f"STATUS_FAIL:{type(exc).__name__}"
                snap["gate"][slot] = st
                log(f"{slot} {kid} -> {st}")

                # Never burn GPU if a verified local download already exists.
                if gate_download_ok(dest):
                    snap["download_ok"] = True
                    snap["winner"] = slot
                    snap["done"] = True
                    STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
                    log(f"GOAL_STEPS_2_3_COMPLETE local_verified slot={slot} dest={dest}")
                    return 0

                if st == "COMPLETE":
                    dest.mkdir(parents=True, exist_ok=True)
                    try:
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
                        log(f"download {slot}: {out[-300:]}")
                    except Exception as exc:  # noqa: BLE001
                        log(f"download_fail {slot}: {type(exc).__name__}: {exc}")
                        out = ""
                    ok = gate_download_ok(dest)
                    snap["download_ok"] = ok
                    snap["winner"] = slot
                    STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
                    if ok:
                        log(f"GOAL_STEPS_2_3_COMPLETE slot={slot} dest={dest}")
                        return 0
                    log(f"COMPLETE but verify failed; treating as ERROR slot={slot}")
                    st = "ERROR"

                if st == "ERROR":
                    # Guard: if the other account already verified locally, do not
                    # delete/repush and waste T4x2 quota chasing a redundant twin.
                    if any(gate_download_ok(d) for *_rest, d, _p in GATES):
                        log(f"skip_repush {slot}: local verified download already present")
                        continue
                    now = time.time()
                    if now - last_push.get(slot, 0) >= PUSH_COOLDOWN:
                        try:
                            # Free T4x2 session slot then push hardened notebook.
                            run_as(slot, "kernels", "delete", kid, "-y", timeout=180)
                            out = run_as(slot, "kernels", "push", "-p", str(push_path), timeout=300)
                            log(f"repush {slot}: {out[-300:]}")
                            if "successfully pushed" in out.lower():
                                last_push[slot] = now
                        except Exception as exc:  # noqa: BLE001
                            log(f"repush_fail {slot}: {type(exc).__name__}: {exc}")

            STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
        except Exception as exc:  # noqa: BLE001
            log(f"loop_error {type(exc).__name__}: {exc}")
            STATUS.write_text(
                json.dumps({"ts": ts(), "gate": snap.get("gate", {}), "loop_error": str(exc)}, indent=2)
                + "\n"
            )
        time.sleep(INTERVAL)
    log("supervisor_end without verified download")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
