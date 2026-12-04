#!/usr/bin/env python3
"""Chunked decomp re-rank driver: 2 images per process to survive macOS jetsam."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
py = root / ".venv-tto/bin/python"
log = Path(__file__).with_suffix(".log")
MAX_NEW = 2

jobs = [
    dict(
        samples="artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples",
        out="artifacts/reports/blip_decomp_rerank_cricket_n32_2026-12-02",
        pid="shape_val:96",
        text="a big elephant and a small cricket",
        qs=["a cricket?", "an insect?", "a small insect?", "is there a cricket?"],
    ),
    dict(
        samples="artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples",
        out="artifacts/reports/blip_decomp_rerank_volcano_n32_2026-12-02",
        pid="shape_val:181",
        text="a pyramidal mountain and a conical volcano",
        qs=["a volcano?", "a conical volcano?", "a cone-shaped mountain?", "is the volcano conical?"],
    ),
]


def say(m: str) -> None:
    with log.open("a") as f:
        f.write(m + "\n")
    print(m, flush=True)


for j in jobs:
    out = root / j["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        say(f"skip {j['out']}")
        continue
    for t in range(40):
        if (out / "summary.json").exists():
            break
        say(f"RUN {j['out']} chunk{t+1} max_new={MAX_NEW}")
        cmd = [
            str(py),
            "-u",
            "src/blip_decomp_rerank_existing.py",
            "--samples",
            j["samples"],
            "--out",
            j["out"],
            "--prompt-id",
            j["pid"],
            "--text",
            j["text"],
            "--questions",
            *j["qs"],
            "--max-new",
            str(MAX_NEW),
        ]
        with (out / "run.log").open("a") as f:
            rc = subprocess.run(cmd, cwd=str(root), stdout=f, stderr=subprocess.STDOUT).returncode
        say(f"  rc={rc}")
        time.sleep(1)
    say(f"status {j['out']} {(out / 'summary.json').exists()}")

say("DRIVER_DONE")
