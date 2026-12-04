#!/usr/bin/env python3
"""Fail-closed verifier for short_reno_gate download artifacts.

Requires real run outputs: scores.json (non-empty list/dict with rows),
>=2 PNGs, and >=1 *_latents.pt. Planning-only summary.json is not enough.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def gate_download_ok(dest: Path) -> bool:
    root = dest / "short_reno_gate"
    if not root.is_dir():
        return False
    scores = root / "scores.json"
    if not scores.is_file() or scores.stat().st_size < 32:
        return False
    try:
        data = json.loads(scores.read_text())
    except json.JSONDecodeError:
        return False
    if isinstance(data, list):
        if len(data) < 1:
            return False
    elif isinstance(data, dict):
        # Accept either a rows list or per-prompt map with content.
        rows = data.get("rows") or data.get("scores") or data.get("results")
        if isinstance(rows, list):
            if len(rows) < 1:
                return False
        elif not data:
            return False
    else:
        return False
    imgs_dir = root / "images"
    imgs = list(imgs_dir.glob("*.png")) if imgs_dir.is_dir() else []
    if len(imgs) < 2:
        imgs = list(root.glob("*.png"))
    latents = list(imgs_dir.glob("*_latents.pt")) if imgs_dir.is_dir() else []
    if not latents:
        latents = list(root.glob("**/*_latents.pt"))
    return len(imgs) >= 2 and len(latents) >= 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: verify_short_reno_gate_download.py <download_dir>", file=sys.stderr)
        return 2
    dest = Path(args[0])
    ok = gate_download_ok(dest)
    print(json.dumps({"dest": str(dest), "ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
