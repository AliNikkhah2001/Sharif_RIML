#!/usr/bin/env python3
"""Wait for in-flight stoplights BLIP-rr, then run wave2 sequentially."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOG = Path(__file__).resolve().parent / "wave2.log"
PY = ROOT / ".venv-tto" / "bin" / "python"
WAVE2 = Path(__file__).resolve().parent / "run_wave2.sh"
STOP = ROOT / "artifacts/reports/blip_rerank_stoplights_2026-12-02"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(msg.rstrip() + "\n")
    print(msg, flush=True)


def alive(needle: str) -> bool:
    r = subprocess.run(["pgrep", "-f", needle], capture_output=True, text=True)
    return r.returncode == 0


def main() -> None:
    needle = "blip_rerank_bon_candidates.py --prompt-id color_val:281"
    log(f"watch_chain_start {time.strftime('%H:%M:%S', time.gmtime())}")
    for i in range(240):
        if not alive(needle):
            log(f"stoplights_proc_gone iter={i}")
            break
        time.sleep(10)
    else:
        log("stoplights_wait_timeout")

    if not (STOP / "summary.json").exists():
        log("stoplights_resume")
        with (STOP / "run.log").open("a") as out:
            subprocess.run(
                [
                    str(PY),
                    "-u",
                    "src/blip_rerank_bon_candidates.py",
                    "--prompt-id",
                    "color_val:281",
                    "--text",
                    "Many stoplights flash yellow on a snow covered street.",
                    "--n",
                    "16",
                    "--shortlist",
                    "6",
                    "--out",
                    str(STOP),
                ],
                cwd=str(ROOT),
                stdout=out,
                stderr=subprocess.STDOUT,
                check=False,
            )

    log("wave2_start")
    subprocess.run(["zsh", str(WAVE2)], cwd=str(ROOT), check=False)
    log("watch_chain_done")


if __name__ == "__main__":
    main()
