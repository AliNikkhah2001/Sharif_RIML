#!/usr/bin/env python3
"""Resume BLIP-rr mouse N=32 until summary.json exists."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PY = ROOT / ".venv-tto" / "bin" / "python"
LOG = OUT / "run.log"
RESUME_LOG = OUT / "resume.log"


def main() -> None:
    cmd = [
        str(PY),
        "-u",
        "src/blip_rerank_bon_candidates.py",
        "--prompt-id",
        "shape_val:297",
        "--text",
        "The big elephant and the small mouse made an unlikely pair.",
        "--n",
        "32",
        "--shortlist",
        "8",
        "--out",
        str(OUT),
    ]
    for t in range(20):
        if (OUT / "summary.json").exists():
            msg = f"DONE try={t}"
            RESUME_LOG.open("a").write(msg + "\n")
            print(msg, flush=True)
            return
        ns = len(list((OUT / "samples").glob("k*.png")))
        msg = f"RESUME try={t+1} samples={ns} {time.strftime('%H:%M:%S', time.gmtime())}"
        RESUME_LOG.open("a").write(msg + "\n")
        print(msg, flush=True)
        with LOG.open("a") as f:
            subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, check=False)
        time.sleep(2)
    print("FAIL after retries", flush=True)


if __name__ == "__main__":
    main()
