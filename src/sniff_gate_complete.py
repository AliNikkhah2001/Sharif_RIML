#!/usr/bin/env python3
"""Finer-grained sniffer for short ReNO gate COMPLETE + verified download."""
from __future__ import annotations
import json, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as_en0.sh"
LOG = ROOT / "artifacts/kaggle_accounts/logs/sniff_gate_complete.log"
STATUS = ROOT / "artifacts/sniff_gate_complete_status.json"
INTERVAL = 600  # 10 min
MAX_H = 36
GATES = (
    ("tertiary", "cyrusgreatpowerful/reno-short-multireward-gate-v1", ROOT / "artifacts/kaggle_cyrus_gate_download"),
    ("quaternary", "meysamaghili425354/reno-short-multireward-gate-v1", ROOT / "artifacts/kaggle_meysam_gate_download"),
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
    text = "\n".join(ln for ln in ((p.stdout or "") + (p.stderr or "")).splitlines() if "outdated" not in ln.lower())
    return p.returncode, text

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
    _, text = run_as(slot, "kernels", "status", "-k", kid, timeout=120)
    for token in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "CANCELLED"):
        if token in text:
            return token
    if "403" in text or "Forbidden" in text:
        return "FORBIDDEN"
    if "404" in text or "denied" in text.lower() or "Cannot access" in text:
        return "MISSING"
    return f"UNKNOWN:{text[-120:]}"

def gate_ok(dest: Path) -> bool:
    """Require scores.json + PNGs + latent tensors (fail-closed)."""
    from verify_short_reno_gate_download import gate_download_ok

    return gate_download_ok(dest)

def download(slot, kid, dest):
    dest.mkdir(parents=True, exist_ok=True)
    run_as(slot, "kernels", "output", "-k", kid, "-p", str(dest), timeout=1800)

def push_on_error(slot, kid):
    push = ROOT / (
        "notebooks/kaggle_short_reno_gate_selfcontained_cyrus"
        if slot == "tertiary"
        else "notebooks/kaggle_short_reno_gate_selfcontained_meysam"
    )
    _, text = run_as(slot, "kernels", "push", "-p", str(push), timeout=300)
    log(f"repush {slot} {kid}: {text[-300:]}")
    return "successfully pushed" in text.lower()

def main():
    log("sniff_start goal=steps_2_3")
    # Cooldown after a successful push so we do not thrash while QUEUED/RUNNING.
    # IMPORTANT: do NOT treat QUEUED as "already pushed forever" — that blocked
    # re-push after the queued job later ERRORed.
    last_push_ts: dict[str, float] = {}
    push_cooldown_s = 20 * 60
    end = time.time() + MAX_H * 3600
    while time.time() < end:
        snap = {"gate": {}, "done": False}
        for slot, kid, dest in GATES:
            st = status(slot, kid)
            snap["gate"][slot] = st
            log(f"{slot} {kid} -> {st}")
            if st == "COMPLETE":
                download(slot, kid, dest)
                ok = gate_ok(dest)
                snap["download_ok"] = ok
                snap["winner"] = slot
                STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
                if ok:
                    log(f"GOAL_STEPS_2_3_COMPLETE slot={slot} dest={dest}")
                    return 0
                log(f"COMPLETE but verify failed dest={dest}")
                # COMPLETE but empty/bad artifacts — treat like ERROR and repush
                now = time.time()
                if now - last_push_ts.get(slot, 0) >= push_cooldown_s:
                    if push_on_error(slot, kid):
                        last_push_ts[slot] = now
            elif st == "ERROR":
                now = time.time()
                if now - last_push_ts.get(slot, 0) >= push_cooldown_s:
                    if push_on_error(slot, kid):
                        last_push_ts[slot] = now
            elif st in ("RUNNING", "QUEUED"):
                pass  # stay; do not mark as permanently pushed
        STATUS.write_text(json.dumps({"ts": ts(), **snap}, indent=2) + "\n")
        log(f"sleep {INTERVAL}s")
        time.sleep(INTERVAL)
    log("sniff_end without verified download")
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
