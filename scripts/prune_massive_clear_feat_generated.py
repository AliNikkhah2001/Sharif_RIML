#!/usr/bin/env python3
"""Delete stale generated PNGs (>10 minutes old) under the 5k campaign out dir."""
from __future__ import annotations

import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03/generated"
MAX_AGE_S = 600


def main() -> None:
    now = time.time()
    removed = 0
    if not GEN.is_dir():
        print("no generated dir")
        return
    for d in GEN.iterdir():
        if not d.is_dir():
            continue
        if now - d.stat().st_mtime < MAX_AGE_S:
            continue
        for png in d.rglob("*.png"):
            try:
                png.unlink()
                removed += 1
            except OSError:
                pass
    print(f"pruned_pngs={removed}")


if __name__ == "__main__":
    main()
