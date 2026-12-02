#!/usr/bin/env python3
import json, time, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
TAG = "vqav2"
KERNEL = "alinikkhah2001/heldout-vqa-followup-vqav2"
OUT = ROOT / "artifacts" / f"kaggle_vqa_v2_primary"
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"

def run(cmd, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

def status():
    r = run(["bash", str(AS), "primary", "kernels", "status", KERNEL], timeout=60)
    line = (r.stdout or r.stderr or "").strip().splitlines()
    for L in reversed(line):
        if "status" in L.lower() or "KernelWorkerStatus" in L:
            return L
    return (r.stdout or r.stderr or "").strip()[-200:]

def download():
    OUT.mkdir(parents=True, exist_ok=True)
    r = run(["bash", str(AS), "primary", "kernels", "output", KERNEL, "-p", str(OUT)], timeout=300)
    return r.returncode, (r.stdout or "")[-500:], (r.stderr or "")[-500:]

print("monitor start", KERNEL, flush=True)
for i in range(120):
    st = status()
    print(time.strftime("%H:%M:%S"), st, flush=True)
    if "COMPLETE" in st.upper():
        print("COMPLETE -> download", flush=True)
        rc, so, se = download()
        print("download rc", rc, so, se, flush=True)
        break
    if "ERROR" in st.upper() or "CANCEL" in st.upper():
        print("FAILED -> download anyway", flush=True)
        rc, so, se = download()
        print("download rc", rc, so, se, flush=True)
        break
    time.sleep(45)
else:
    print("timeout watching", flush=True)
