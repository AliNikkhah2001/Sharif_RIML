#!/usr/bin/env python3
"""Tight early poll for Lane-B; alert+download on ERROR."""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kaggle_en0_api import kernel_status, _curl_json
LOG = ROOT / "artifacts/kaggle_accounts/logs/lane_b_early_smoke.log"
STATUS = ROOT / "artifacts/reports/lane_b_cyrus_v2_2026-12-04/early_smoke_status.json"
OWNER, SLUG, SLOT = "cyrusgreatpowerful", "riml-clear-feat-longrun-10h-v2", "tertiary"
BAD = (
    "SyntaxError",
    "prompt index out of range",
    "PapermillExecutionError",
    "Errno 28",
    "unexpected source for RewardStableDiffusion",
    "failure budget exhausted",
    "load_failed",
)
GOOD = (
    "dtype_smoke_apply_backward_ok",
    "baseline_finished",
    "shape_val:83",
    "color_val:136",
    "reuse_loaded_models",
    "reuse_or_fresh",
    "work_dir /kaggle/working",
    "cached_loaded_models",
)

def ts():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{ts()} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")

def main() -> int:
    log("early_smoke_start")
    end = time.time() + 45 * 60
    while time.time() < end:
        try:
            st = kernel_status(SLOT, OWNER, SLUG)
        except Exception as exc:
            log(f"status_fail {type(exc).__name__}: {exc}")
            time.sleep(30)
            continue
        markers, snip, nfiles, blob = [], "", 0, ""
        try:
            _, text = _curl_json(SLOT, f"/kernels/output?userName={OWNER}&kernelSlug={SLUG}", timeout=90)
            d = json.loads(text)
            nfiles = len(d.get("files") or [])
            raw = d.get("log") or ""
            if raw.strip().startswith("["):
                ev = json.loads(raw)
                blob = "\n".join((e.get("data") or "") for e in ev)
                for e in reversed(ev):
                    data = (e.get("data") or "").strip()
                    if data:
                        snip = data.splitlines()[-1][:140]
                        break
            else:
                blob = raw
        except Exception as exc:
            log(f"output_fail {type(exc).__name__}")
        for g in GOOD:
            if g in blob:
                markers.append(g)
        bads = [b for b in BAD if b in blob]
        snap = {"ts": ts(), "status": st, "n_files": nfiles, "markers": markers, "bads": bads, "snip": snip}
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        STATUS.write_text(json.dumps(snap, indent=2) + "\n")
        log(f"{st} files={nfiles} good={markers} bad={bads} snip={snip!r}")
        if st == "ERROR" or bads:
            dest = ROOT / "artifacts/kaggle_cyrus_longrun_v2_err_early"
            dest.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["python3", "src/run_kaggle_via_en0.py", SLOT, "kernels", "output",
                 f"{OWNER}/{SLUG}", "-p", str(dest), "-o"],
                cwd=str(ROOT), timeout=1800,
            )
            log("ALERT downloaded ERROR outputs")
            return 1
        if st == "COMPLETE":
            log("COMPLETE during early window")
            return 0
        if "baseline_finished" in markers and not bads:
            log("HEALTHY past baseline_finished")
        if "shape_val:83" in markers and "prompt index out of range" not in blob:
            log("HEALTHY past tin seed (old crash site)")
        time.sleep(45)
    log("early_window_elapsed status_last_ok")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
