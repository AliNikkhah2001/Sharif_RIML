#!/usr/bin/env python3
"""Hourly monitor toward plan steps 2–3: short joint ReNO gate COMPLETE + download.

Lane-B longruns may occupy slots. When a slot is free/ERROR, push
`reno-short-multireward-gate-v1` (protobuf==6.31.1 self-contained). On gate
COMPLETE, download to artifacts/kaggle_*_gate_download and exit success if
images/scores exist. Not Equal-cat.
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
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as_en0.sh"
LOG = ROOT / "artifacts/kaggle_accounts/logs/hourly_gate_monitor.log"
EVENTS = ROOT / "artifacts/kaggle_accounts/logs/hourly_gate_monitor_events.jsonl"
STATUS = ROOT / "artifacts/hourly_gate_monitor_status.json"

LONGRUN = (
    {
        "slot": "quaternary",
        "kid": "meysamaghili425354/riml-clear-feat-longrun-10h-v1",
        "dl": ROOT / "artifacts/kaggle_meysam_longrun_download",
    },
    {
        "slot": "tertiary",
        "kid": "cyrusgreatpowerful/riml-clear-feat-longrun-10h-v1",
        "dl": ROOT / "artifacts/kaggle_cyrus_longrun_download",
    },
)
GATE = (
    {
        "slot": "quaternary",
        "kid": "meysamaghili425354/reno-short-multireward-gate-v1",
        "push": ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_meysam",
        "dl": ROOT / "artifacts/kaggle_meysam_gate_download",
    },
    {
        "slot": "tertiary",
        "kid": "cyrusgreatpowerful/reno-short-multireward-gate-v1",
        "push": ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_cyrus",
        "dl": ROOT / "artifacts/kaggle_cyrus_gate_download",
    },
)

INTERVAL_SEC = 3600
MAX_HOURS = 36


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{ts()} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def event(payload: dict) -> None:
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with EVENTS.open("a") as f:
        f.write(json.dumps({"ts": ts(), **payload}) + "\n")


def run_as(slot: str, *args: str, timeout: int = 600) -> tuple[int, str]:
    p = subprocess.run(
        ["bash", str(AS), slot, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )
    text = "\n".join(
        ln
        for ln in ((p.stdout or "") + (p.stderr or "")).splitlines()
        if "outdated" not in ln.lower()
    )
    return p.returncode, text


def status(slot: str, kid: str) -> str:
    # Prefer en0-bound REST status (immune to Happ/utun4 403).
    try:
        from kaggle_en0_api import kernel_status

        owner, slug = kid.split("/", 1)
        st = kernel_status(slot, owner, slug)
        if st in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "CANCELLED", "FORBIDDEN"):
            return st
        if st.startswith("BAD_JSON") or st.startswith("CURL_FAIL"):
            pass  # fall through to CLI
        elif st not in ("unknown", ""):
            return st
    except Exception:
        pass
    _, text = run_as(slot, "kernels", "status", "-k", kid, timeout=120)
    for token in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "CANCELLED"):
        if token in text:
            return token
    # VPN/datacenter egress is blocked by Kaggle edge — never treat as MISSING
    # or the monitor will thrash SaveKernel pushes.
    if "403" in text or "Forbidden" in text:
        return "FORBIDDEN"
    if "404" in text or "denied" in text.lower() or "Cannot access" in text:
        return "MISSING"
    return f"UNKNOWN:{text[-160:]}"


def push(slot: str, path: Path) -> str:
    _, text = run_as(slot, "kernels", "push", "-p", str(path), timeout=300)
    event({"action": "push", "slot": slot, "path": str(path), "tail": text[-600:]})
    return text


def download(slot: str, kid: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    _, text = run_as(slot, "kernels", "output", "-k", kid, "-p", str(dest), timeout=1200)
    event({"action": "download", "slot": slot, "kid": kid, "tail": text[-600:]})


def gate_download_ok(dest: Path) -> bool:
    """Require scores.json + PNGs + latent .pt under short_reno_gate/."""
    from verify_short_reno_gate_download import gate_download_ok as _ok

    return _ok(dest)


def write_status(payload: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps({"ts": ts(), **payload}, indent=2) + "\n")


def main() -> int:
    log("hourly_gate_monitor_start goal=steps_2_3_short_joint_reno_gate")
    # Do not permanently mark QUEUED as pushed — that blocked ERROR re-push later.
    last_push_ts: dict[str, float] = {}
    push_cooldown_s = 20 * 60
    for hour in range(MAX_HOURS):
        snap: dict = {"hour": hour, "longrun": {}, "gate": {}}
        # 1) poll gates first — never thrash-push while RUNNING/QUEUED
        for g in GATE:
            st = status(g["slot"], g["kid"])
            snap["gate"][g["slot"]] = st
            log(f"gate {g['slot']} {g['kid']} -> {st}")
            event({"kind": "gate", "slot": g["slot"], "kid": g["kid"], "status": st})
            if st == "COMPLETE":
                download(g["slot"], g["kid"], g["dl"])
                if gate_download_ok(g["dl"]):
                    snap["done"] = True
                    snap["winner"] = g["slot"]
                    write_status(snap)
                    log(f"GOAL_STEPS_2_3_COMPLETE slot={g['slot']} dir={g['dl']}")
                    return 0
                log(f"gate COMPLETE but download incomplete {g['dl']}")

        # 2) poll longruns — download on COMPLETE; push gate only if slot free and gate idle
        now = time.time()
        for lr in LONGRUN:
            st = status(lr["slot"], lr["kid"])
            snap["longrun"][lr["slot"]] = st
            log(f"longrun {lr['slot']} {lr['kid']} -> {st}")
            event({"kind": "longrun", "slot": lr["slot"], "kid": lr["kid"], "status": st})
            if st == "COMPLETE":
                download(lr["slot"], lr["kid"], lr["dl"])
            gate = next(g for g in GATE if g["slot"] == lr["slot"])
            gate_st = snap["gate"].get(lr["slot"], status(gate["slot"], gate["kid"]))
            slot_busy = gate_st in ("RUNNING", "QUEUED") or st in ("RUNNING", "QUEUED")
            cooled = now - last_push_ts.get(lr["slot"], 0) >= push_cooldown_s
            # Push short gate only when this account has no active GPU job and gate needs start/fix
            if (
                not slot_busy
                and cooled
                and gate_st in ("ERROR", "MISSING", "CANCELLED", "COMPLETE")
            ):
                out = push(gate["slot"], gate["push"])
                log(f"gate_push {gate['slot']} gate_was={gate_st} longrun_was={st} {out[-300:]}")
                if "successfully pushed" in out.lower():
                    last_push_ts[lr["slot"]] = now

        write_status(snap)
        if hour + 1 >= MAX_HOURS:
            break
        log(f"sleep {INTERVAL_SEC}s until next hourly poll")
        time.sleep(INTERVAL_SEC)

    log("hourly_gate_monitor_end without verified gate download")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
