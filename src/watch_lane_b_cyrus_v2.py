#!/usr/bin/env python3
"""Poll cyrus Lane-B v2; on COMPLETE download clear_feat_longrun/*; on ERROR pull logs."""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kaggle_en0_api import kernel_status, _curl_json
LOG = ROOT / "artifacts/kaggle_accounts/logs/watch_lane_b_cyrus_v2.log"
STATUS = ROOT / "artifacts/reports/lane_b_cyrus_v2_2026-12-04/status.json"
DEST = ROOT / "artifacts/kaggle_cyrus_longrun_v2_download"
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as_en0.sh"
OWNER, SLUG, SLOT = "cyrusgreatpowerful", "riml-clear-feat-longrun-10h-v2", "tertiary"
INTERVAL = 180
MAX_H = 14

def ts():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{ts()} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")

def main():
    log("watch_start")
    end = time.time() + MAX_H * 3600
    while time.time() < end:
        st = kernel_status(SLOT, OWNER, SLUG)
        code, text = _curl_json(SLOT, f"/kernels/output?userName={OWNER}&kernelSlug={SLUG}", timeout=60)
        try:
            out = json.loads(text)
            nfiles = len(out.get("files") or [])
            log_len = len(out.get("log") or "")
        except Exception:
            nfiles, log_len = -1, -1
        snap = {"ts": ts(), "status": st, "n_files": nfiles, "log_len": log_len, "url": f"https://www.kaggle.com/code/{OWNER}/{SLUG}"}
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        STATUS.write_text(json.dumps(snap, indent=2) + "\n")
        log(f"{OWNER}/{SLUG} -> {st} files={nfiles} log_len={log_len}")
        if st == "COMPLETE":
            DEST.mkdir(parents=True, exist_ok=True)
            p = subprocess.run(["bash", str(AS), SLOT, "kernels", "output", f"{OWNER}/{SLUG}", "-p", str(DEST), "-o", "--file-pattern", r"clear_feat_longrun/.*"], capture_output=True, text=True, timeout=3600, cwd=str(ROOT))
            log("download: " + ((p.stdout or "") + (p.stderr or ""))[-500:])
            # also pull tb if present
            subprocess.run(["bash", str(AS), SLOT, "kernels", "output", f"{OWNER}/{SLUG}", "-p", str(DEST), "-o", "--file-pattern", r".*tb.*"], capture_output=True, text=True, timeout=1800, cwd=str(ROOT))
            snap["done"] = True
            STATUS.write_text(json.dumps(snap, indent=2) + "\n")
            return 0
        if st == "ERROR":
            DEST.mkdir(parents=True, exist_ok=True)
            subprocess.run(["bash", str(AS), SLOT, "kernels", "output", f"{OWNER}/{SLUG}", "-p", str(DEST), "-o"], capture_output=True, text=True, timeout=3600, cwd=str(ROOT))
            log("ERROR downloaded for autopsy")
            snap["done"] = False
            snap["error"] = True
            STATUS.write_text(json.dumps(snap, indent=2) + "\n")
            return 1
        time.sleep(INTERVAL)
    log("watch_timeout")
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
