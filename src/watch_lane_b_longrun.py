#!/usr/bin/env python3
"""Watch Lane-B clear-feat longrun on meysam/cyrus; download on COMPLETE; re-push on ERROR."""
from __future__ import annotations
import json, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"
LOG = ROOT / "artifacts/kaggle_accounts/logs/lane_b_longrun_watch.log"
EVENTS = ROOT / "artifacts/kaggle_accounts/logs/lane_b_longrun_events.jsonl"
ACCOUNTS = (
    {"slot":"tertiary","kid":"cyrusgreatpowerful/riml-clear-feat-longrun-10h-v1","push":ROOT/"notebooks/kaggle_clear_feat_longrun_cyrus","dl":ROOT/"artifacts/kaggle_cyrus_longrun_download"},
    {"slot":"quaternary","kid":"meysamaghili425354/riml-clear-feat-longrun-10h-v1","push":ROOT/"notebooks/kaggle_clear_feat_longrun","dl":ROOT/"artifacts/kaggle_meysam_longrun_download"},
)

def ts():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line=f"{ts()} {msg}"; print(line, flush=True)
    LOG.open("a").write(line+"\n")

def run_as(slot,*args,timeout=600):
    p=subprocess.run(["bash",str(AS),slot,*args],capture_output=True,text=True,timeout=timeout,cwd=str(ROOT))
    text="\n".join(ln for ln in ((p.stdout or "")+(p.stderr or "")).splitlines() if "outdated" not in ln.lower())
    return p.returncode, text

def status(slot,kid):
    _,text=run_as(slot,"kernels","status","-k",kid,timeout=120)
    for t in ("COMPLETE","ERROR","RUNNING","QUEUED","CANCELLED"):
        if t in text: return t
    return f"UNKNOWN:{text[-120:]}"

def main():
    log("watch_start_lane_b")
    done=set(); pushed_err=set()
    for _ in range(240):  # up to ~8h at 120s
        for acc in ACCOUNTS:
            st=status(acc["slot"], acc["kid"])
            log(f"{acc['slot']} {acc['kid']} -> {st}")
            EVENTS.open("a").write(json.dumps({"ts":ts(),"slot":acc["slot"],"kid":acc["kid"],"status":st})+"\n")
            if st=="ERROR" and acc["slot"] not in pushed_err:
                code,text=run_as(acc["slot"],"kernels","push","-p",str(acc["push"]),timeout=300)
                log(f"repush {acc['slot']} code={code} {text[-300:]}")
                pushed_err.add(acc["slot"])
            if st in ("COMPLETE","ERROR") and acc["slot"] not in done:
                acc["dl"].mkdir(parents=True, exist_ok=True)
                run_as(acc["slot"],"kernels","output","-k",acc["kid"],"-p",str(acc["dl"]),timeout=1200)
                if st=="COMPLETE":
                    done.add(acc["slot"])
        if len(done)==len(ACCOUNTS):
            break
        time.sleep(120)
    log("watch_end")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
