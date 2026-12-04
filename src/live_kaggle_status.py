#!/usr/bin/env python3
"""Live CLI progress for a Kaggle kernel (tqdm bar + status).

Example (Lane-B cyrus v2):
  python3 src/live_kaggle_status.py \\
    --slot tertiary \\
    --kernel cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 \\
    --wall-hours 10

Polls en0 REST so VPN 403 does not blank the bar. Not Equal-cat.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kaggle_en0_api import _curl_json, kernel_status  # noqa: E402
from tqdm import tqdm  # noqa: E402


def parse_kernel(s: str) -> tuple[str, str]:
    if "/" not in s:
        raise argparse.ArgumentTypeError("kernel must be owner/slug")
    owner, slug = s.split("/", 1)
    return owner, slug


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%SZ")


def fetch_snapshot(slot: str, owner: str, slug: str) -> dict:
    st = kernel_status(slot, owner, slug)
    code, text = _curl_json(slot, f"/kernels/output?userName={owner}&kernelSlug={slug}", timeout=45)
    nfiles = 0
    log_len = 0
    last_line = ""
    try:
        out = json.loads(text)
        files = out.get("files") or []
        nfiles = len(files)
        log = out.get("log") or out.get("logNullable") or ""
        log_len = len(log)
        # log may be JSONL of stream events
        if log.strip().startswith("["):
            try:
                events = json.loads(log)
                for ev in reversed(events):
                    data = ev.get("data") or ""
                    if data.strip():
                        last_line = data.strip().splitlines()[-1][:80]
                        break
            except json.JSONDecodeError:
                last_line = log.strip().splitlines()[-1][:80] if log.strip() else ""
        elif log.strip():
            last_line = log.strip().splitlines()[-1][:80]
    except Exception:
        pass
    # quota reserved / remaining
    rem_h = None
    try:
        q = json.loads(_curl_json(slot, "/kernels/quota", timeout=30)[1])
        g = q["gpuQuota"]
        used = g["timeUsed"]["seconds"] / 3600
        total = g["totalTimeAllowed"]["seconds"] / 3600
        rem_h = total - used
    except Exception:
        pass
    return {
        "status": st,
        "n_files": nfiles,
        "log_len": log_len,
        "last_line": last_line,
        "quota_rem_h": rem_h,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slot", default="tertiary", help="kaggle account slot (tertiary=cyrus)")
    ap.add_argument(
        "--kernel",
        default="cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2",
        type=str,
        help="owner/slug",
    )
    ap.add_argument("--wall-hours", type=float, default=10.0, help="expected wall for the bar")
    ap.add_argument("--poll-seconds", type=float, default=30.0, help="status poll interval")
    ap.add_argument(
        "--status-json",
        default=str(ROOT / "artifacts/reports/lane_b_cyrus_v2_2026-12-04/live_cli_status.json"),
        help="write latest snapshot here",
    )
    args = ap.parse_args()
    owner, slug = parse_kernel(args.kernel)
    wall_s = max(60.0, args.wall_hours * 3600)
    status_path = Path(args.status_json)
    status_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"live → {owner}/{slug}  slot={args.slot}  wall={args.wall_hours}h  poll={args.poll_seconds}s")
    print(f"url  → https://www.kaggle.com/code/{owner}/{slug}")
    print("Ctrl-C to stop watching (Kaggle job keeps running).\n")

    t0 = time.monotonic()
    bar = tqdm(
        total=wall_s,
        unit="s",
        unit_scale=False,
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
        desc="Lane-B",
    )
    terminal = {"COMPLETE", "ERROR", "CANCELLED"}
    last_st = ""
    try:
        while True:
            try:
                snap = fetch_snapshot(args.slot, owner, slug)
            except Exception as exc:  # noqa: BLE001
                snap = {
                    "status": f"POLL_FAIL:{type(exc).__name__}",
                    "n_files": 0,
                    "log_len": 0,
                    "last_line": "",
                    "quota_rem_h": None,
                }
            elapsed = time.monotonic() - t0
            bar.n = min(wall_s, elapsed)
            st = str(snap["status"])
            rem_q = snap.get("quota_rem_h")
            postfix = {
                "status": st,
                "files": snap["n_files"],
                "logB": snap["log_len"],
                "utc": utc_now(),
            }
            if rem_q is not None:
                postfix["gpu_left"] = f"{rem_q:.1f}h"
            if snap.get("last_line"):
                # tqdm postfix must stay short
                clean = re.sub(r"\s+", " ", snap["last_line"])[:48]
                postfix["log"] = clean
            bar.set_postfix(postfix, refresh=False)
            bar.refresh()
            payload = {
                "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "kernel": f"{owner}/{slug}",
                "elapsed_s": round(elapsed, 1),
                "wall_s": wall_s,
                **snap,
            }
            status_path.write_text(json.dumps(payload, indent=2) + "\n")
            if st != last_st:
                tqdm.write(f"[{utc_now()}] status → {st}")
                last_st = st
            if st in terminal:
                bar.n = wall_s if st == "COMPLETE" else bar.n
                bar.refresh()
                tqdm.write(f"finished with {st}. snapshot → {status_path}")
                return 0 if st == "COMPLETE" else 1
            time.sleep(max(5.0, args.poll_seconds))
    except KeyboardInterrupt:
        tqdm.write("\nstopped watching (remote job unaffected)")
        return 130
    finally:
        bar.close()


if __name__ == "__main__":
    raise SystemExit(main())
