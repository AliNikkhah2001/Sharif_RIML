#!/usr/bin/env python3
"""Poll short ReNO gates every 5 min until verified COMPLETE download."""
from __future__ import annotations
import json, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as_en0.sh"
LOG = ROOT / "artifacts/kaggle_accounts/logs/poll_gate_until_complete.log"
STATUS = ROOT / "artifacts/poll_gate_until_complete_status.json"
INTERVAL = 300
MAX_H = 12
GATES = (
    ("tertiary", "cyrusgreatpowerful/reno-short-multireward-gate-v1",
     ROOT / "artifacts/kaggle_cyrus_gate_download",
     ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_cyrus"),
    ("quaternary", "meysamaghili425354/reno-short-multireward-gate-v1",
     ROOT / "artifacts/kaggle_meysam_gate_download",
     ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_meysam"),
)

def ts():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{ts()} {msg}"
    print(line, flush=True)
    LOG.open("a").write(line + "\n")

def run_as(slot, *args, timeout=600):
    p = subprocess.run(["bash", str(AS), slot, *args], capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
    return "\n".join(ln for ln in ((p.stdout or "") + (p.stderr or "")).splitlines() if "outdated" not in ln.lower())

def status(slot, kid):
    try:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from kaggle_en0_api import kernel_status
        owner, slug = kid.split("/", 1)
        st = kernel_status(slot, owner, slug)
        if st in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "CANCELLED", "FORBIDDEN"):
            return st
    except Exception:
        pass
    text = run_as(slot, "kernels", "status", "-k", kid, timeout=120)
    for token in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "CANCELLED"):
        if token in text:
            return token
    if "403" in text or "Forbidden" in text:
        return "FORBIDDEN"
    return "UNKNOWN"

def gate_ok(dest: Path) -> bool:
    from verify_short_reno_gate_download import gate_download_ok

    return gate_download_ok(dest)

def main():
    log("poll_start")
    last_push = {}
    end = time.time() + MAX_H * 3600
    while time.time() < end:
        snap = {"gate": {}}
        for slot, kid, dest, push_path in GATES:
            st = status(slot, kid)
            snap["gate"][slot] = st
            log(f"{slot} -> {st}")
            if st == "COMPLETE":
                dest.mkdir(parents=True, exist_ok=True)
                run_as(slot, "kernels", "output", "-k", kid, "-p", str(dest), timeout=1800)
                ok = gate_ok(dest)
                snap["download_ok"] = ok
                STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
                if ok:
                    log(f"GOAL_STEPS_2_3_COMPLETE slot={slot}")
                    return 0
                log("COMPLETE but verify failed; will repush")
                st = "ERROR"
            if st == "ERROR":
                now = time.time()
                if now - last_push.get(slot, 0) >= 1200:
                    out = run_as(slot, "kernels", "push", "-p", str(push_path), timeout=300)
                    log(f"repush {slot}: {out[-200:]}")
                    if "successfully pushed" in out.lower():
                        last_push[slot] = now
        STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
        time.sleep(INTERVAL)
    log("poll_end without success")
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
