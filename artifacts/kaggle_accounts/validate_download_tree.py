#!/usr/bin/env python3
"""Fail-closed integrity check for Kaggle output downloads.

Detects common auth failures where files are HTML error pages (403/401) saved
under expected names such as .json, .pt, .npy, .zip, or .png.
"""
from __future__ import annotations

import argparse
from pathlib import Path


SUSPECT_EXTENSIONS = {".json", ".jsonl", ".pt", ".pth", ".ckpt", ".npy", ".npz", ".zip", ".png", ".jpg", ".jpeg", ".log"}


def looks_like_html_error(prefix: bytes) -> bool:
    text = prefix.decode("utf-8", errors="ignore").lower()
    return ("<html" in text and ("forbidden" in text or "error" in text or "permission" in text))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Downloaded output directory to validate")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.exists():
        raise SystemExit(f"missing path: {root}")
    bad = []
    checked = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUSPECT_EXTENSIONS:
            continue
        checked += 1
        prefix = path.read_bytes()[:4096]
        if looks_like_html_error(prefix):
            bad.append(path)
    print(f"validated files: {checked}")
    if bad:
        print("invalid downloads detected (HTML error payloads):")
        for path in bad:
            print(path)
        return 2
    print("no HTML error payloads detected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

