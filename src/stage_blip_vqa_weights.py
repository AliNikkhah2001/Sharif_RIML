#!/usr/bin/env python3
"""Stage the official T2I-CompBench BLIP-VQA checkpoint on disk.

This process only writes bytes. It does not import torch, construct BLIP, or
move anything onto MPS. The evaluator at
data/external/T2I-CompBench/BLIPvqa_eval/BLIP_vqa.py still sends the score
tensor to CUDA and loads spaCy ``en_core_web_sm``. A downloaded file is not
an Equal-cat score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth"
# Size and MD5 from the GCS object headers on 2026-12-01 (etag / x-goog-hash).
EXPECTED_BYTES = 1446244375
EXPECTED_MD5 = "b9f70c47b9d18477a31fd65f5fa364a1"
DEST = ROOT / "data/external/blip/model_base_vqa_capfilt_large.pth"
PARTIAL = DEST.with_name(DEST.name + ".partial")
MANIFEST = ROOT / "artifacts/blip_vqa_weight_stage/manifest.json"


def curl_running() -> bool:
    try:
        listing = subprocess.check_output(["ps", "-ax", "-o", "command="], text=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return "model_base_vqa_capfilt_large.pth" in listing and "curl " in listing


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download() -> None:
    if curl_running() and not DEST.is_file():
        raise SystemExit("curl is already writing the partial file; not starting a second download")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    existing = PARTIAL.stat().st_size if PARTIAL.is_file() else 0
    request = urllib.request.Request(URL, headers={"User-Agent": "riml-blip-stage"})
    if existing:
        request.add_header("Range", f"bytes={existing}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        status = getattr(response, "status", None)
        if existing and status == 206:
            mode = "ab"
        else:
            mode = "wb"
            existing = 0
        written = existing
        with PARTIAL.open(mode) as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                if written % (50 << 20) < (1 << 20):
                    print(f"bytes={written}", flush=True)
    if PARTIAL.stat().st_size != EXPECTED_BYTES:
        raise SystemExit(f"size {PARTIAL.stat().st_size} != {EXPECTED_BYTES}")
    digest = md5_file(PARTIAL)
    if digest != EXPECTED_MD5:
        raise SystemExit(f"md5 {digest} != {EXPECTED_MD5}")
    PARTIAL.replace(DEST)


def write_manifest(status: str) -> dict:
    partial_bytes = PARTIAL.stat().st_size if PARTIAL.is_file() else 0
    final_bytes = DEST.stat().st_size if DEST.is_file() else 0
    payload = {
        "schema": "blip-vqa-weight-stage-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "url": URL,
        "dest": str(DEST.relative_to(ROOT)),
        "expected_bytes": EXPECTED_BYTES,
        "expected_md5": EXPECTED_MD5,
        "bytes_on_disk": final_bytes or partial_bytes,
        "complete": DEST.is_file() and final_bytes == EXPECTED_BYTES,
        "status": status,
        "loads_model": False,
        "uses_mps": False,
        "official_script": "data/external/T2I-CompBench/BLIPvqa_eval/BLIP_vqa.py",
        "official_script_device": "cuda",
        "spacy_model": "en_core_web_sm",
        "spacy_installed_in_venv_tto": False,
        "config_pretrained": "data/external/T2I-CompBench/BLIPvqa_eval/configs/vqa.yaml",
        "not_a_vqa_score": True,
        "held_out_vqa": False,
        "clears_random_0_6135": False,
    }
    if DEST.is_file() and final_bytes == EXPECTED_BYTES:
        payload["md5"] = md5_file(DEST)
        payload["md5_matches"] = payload["md5"] == EXPECTED_MD5
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in ("status", "bytes_on_disk", "complete", "clears_random_0_6135")}, indent=2), flush=True)
    return payload


def finalize_partial() -> bool:
    """Rename a finished curl partial after the GCS MD5 matches. Does not load weights."""
    if DEST.is_file() and DEST.stat().st_size == EXPECTED_BYTES:
        return True
    if curl_running() or not PARTIAL.is_file() or PARTIAL.stat().st_size != EXPECTED_BYTES:
        return False
    digest = md5_file(PARTIAL)
    if digest != EXPECTED_MD5:
        raise SystemExit(f"md5 {digest} != {EXPECTED_MD5}")
    PARTIAL.replace(DEST)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    finalized = finalize_partial()
    if DEST.is_file() and DEST.stat().st_size == EXPECTED_BYTES:
        status = "verified" if args.verify or args.download or finalized else "present"
    elif curl_running() or PARTIAL.is_file():
        status = "downloading"
    else:
        status = "not_started"
    write_manifest(status)


if __name__ == "__main__":
    main()
