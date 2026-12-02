#!/usr/bin/env python3
import json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"
STATUS = ROOT / "artifacts/kaggle_accounts/logs/vqa_v1_status.json"
KERNELS = {
  "primary": "alinikkhah2001/heldout-vqa-followup-vqav1",
  "secondary": "alinikkhahiyan/heldout-vqa-followup-vqav1",
}
TERM = {"COMPLETE","ERROR","CANCELLED","CANCEL_REQUESTED"}
def status(acc, ker):
  p=subprocess.run(["bash",str(AS),acc,"kernels","status",ker],capture_output=True,text=True,cwd=str(ROOT),timeout=90)
  out=(p.stdout or "")+(p.stderr or "")
  st="UNKNOWN"
  for line in out.splitlines():
    if "has status" not in line: continue
    for k in ("COMPLETE","ERROR","CANCELLED","RUNNING","QUEUED","PENDING"):
      if k in line: st=k; break
  if "Permission" in out: st="AUTH_DENIED"
  return st, out.strip()
STATUS.parent.mkdir(parents=True, exist_ok=True)
deadline=time.time()+12*3600
states={}
while time.time()<deadline:
  ts=time.strftime("%Y-%m-%dT%H:%M:%S")
  snap={"ts":ts,"kernels":{}}
  done=True
  for acc,ker in KERNELS.items():
    try: st,raw=status(acc,ker)
    except Exception as e: st,raw="UNKNOWN",str(e)
    states[acc]=st
    snap["kernels"][acc]={"kernel":ker,"status":st,"raw":raw[-300:]}
    print(f"[{ts}] {acc}: {st}", flush=True)
    if st not in TERM: done=False
  STATUS.write_text(json.dumps(snap, indent=2))
  if done:
    print("[monitor] terminal", states, flush=True)
    raise SystemExit(0 if any(s=="COMPLETE" for s in states.values()) else 1)
  time.sleep(300)
print("[monitor] deadline", states); raise SystemExit(2)
