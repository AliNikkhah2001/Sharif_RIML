#!/usr/bin/env python3
"""Poll short-TTO run.log + Kaggle expscale-0; land zip when COMPLETE."""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TTO_LOG = ROOT / "artifacts/short_tto_mps_v1/run.log"
TTO_SUMMARY = ROOT / "artifacts/short_tto_mps_v1/summary.json"
STATUS_OUT = ROOT / "artifacts/kaggle_monitor_logs/tto_kaggle_live.json"
SLUG = "alinikkhah2001/reno-teacher-expscale-0-of-2"
ACCOUNT = "primary"


def kaggle_status() -> str:
    try:
        r = subprocess.run(
            ["bash", str(ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"), ACCOUNT, "kernels", "status", SLUG],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    text = r.stdout + "\n" + r.stderr
    if "KernelWorkerStatus." in text:
        return text.split("KernelWorkerStatus.")[-1].strip().split()[0].strip('"')
    if "Authentication" in text or "SSL" in text:
        return "AUTH_OR_SSL"
    return "UNKNOWN"


def land_zip() -> dict:
    dest = ROOT / "artifacts/kaggle_teacher_downloads" / SLUG.replace("/", "__")
    dest.mkdir(parents=True, exist_ok=True)
    helper = ROOT / "src/kaggle_kernel_output_zip.py"
    token = ROOT / "artifacts/kaggle_accounts/primary/access_token"
    if not token.exists():
        token = Path.home() / ".kaggle" / "access_token"
    if helper.exists() and token.exists():
        try:
            r = subprocess.run(
                [
                    str(ROOT / ".venv/bin/python"),
                    str(helper),
                    "--owner",
                    "alinikkhah2001",
                    "--slug",
                    "reno-teacher-expscale-0-of-2",
                    "--token-file",
                    str(token),
                    "--dest",
                    str(dest),
                    "--report",
                    str(dest / "zip_report.json"),
                ],
                capture_output=True,
                text=True,
                timeout=1800,
            )
            return {"method": "zip_helper", "code": r.returncode, "out": (r.stdout + r.stderr)[-800:], "dest": str(dest)}
        except Exception as e:
            return {"method": "zip_helper", "error": str(e)}
    r = subprocess.run(
        ["bash", str(ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"), ACCOUNT, "kernels", "output", SLUG, "-p", str(dest)],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    return {"method": "kernels_output", "code": r.returncode, "out": (r.stdout + r.stderr)[-800:], "dest": str(dest)}


def tto_tail() -> dict:
    info = {"log_exists": TTO_LOG.exists(), "summary_exists": TTO_SUMMARY.exists()}
    if TTO_LOG.exists():
        lines = TTO_LOG.read_text(errors="replace").splitlines()
        info["n_lines"] = len(lines)
        info["tail"] = lines[-8:]
        info["n_step_lines"] = sum(1 for L in lines if L.strip().startswith("step ") or " step " in L)
        info["n_prompt_done"] = sum(1 for L in lines if "IR score" in L and "->" in L)
    if TTO_SUMMARY.exists():
        try:
            s = json.loads(TTO_SUMMARY.read_text())
            info["summary"] = {k: s[k] for k in s if k != "results"}
        except Exception as e:
            info["summary_error"] = str(e)
    return info


def main():
    landed = False
    print("monitor_start", flush=True)
    while True:
        now = datetime.now(timezone.utc).isoformat()
        st = kaggle_status()
        tto = tto_tail()
        row = {"ts": now, "expscale0": st, "tto": tto, "landed": landed}
        STATUS_OUT.write_text(json.dumps(row, indent=2) + "\n")
        print(now, "expscale0=", st, "tto_prompts=", tto.get("n_prompt_done"), "steps=", tto.get("n_step_lines"), flush=True)
        if st == "COMPLETE" and not landed:
            print("LANDING", SLUG, flush=True)
            res = land_zip()
            row["land_result"] = res
            STATUS_OUT.write_text(json.dumps(row, indent=2) + "\n")
            print("land_result", res.get("code"), res.get("method"), flush=True)
            landed = True
        if tto.get("summary_exists") and landed:
            print("both_done", flush=True)
            break
        if tto.get("summary_exists") and st in {"COMPLETE", "ERROR", "CANCELLED"}:
            # TTO done and kaggle terminal; keep looping only if still need land
            if landed or st != "COMPLETE":
                print("tto_done_kaggle_terminal", st, flush=True)
                break
        time.sleep(120)


if __name__ == "__main__":
    main()
