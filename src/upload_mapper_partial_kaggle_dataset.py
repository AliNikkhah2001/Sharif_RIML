#!/usr/bin/env python3
"""Stage + optionally upload private mapper-expscale-partial-v1 Kaggle dataset.

Never prints secrets. Writes commands + status JSON when upload is skipped.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"
EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
STAGE = ROOT / "artifacts/kaggle_mapper_partial_dataset_stage"
OUT = ROOT / "artifacts/kaggle_mapper_partial_dataset_upload_2026-12-01"
SLUG = "mapper-expscale-partial-v1"
DATASET_REF = f"alinikkhah2001/{SLUG}"


def stage_files() -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    for name in ("train.safetensors", "validation.safetensors", "summary.json"):
        src = EXPORT / name
        if not src.is_file():
            raise SystemExit(f"missing {src}")
        shutil.copy2(src, STAGE / name)
    meta = {
        "title": SLUG,
        "id": DATASET_REF,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (STAGE / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def try_upload() -> dict:
    stage_files()
    status = {
        "schema": "kaggle-dataset-upload-status-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "dataset_ref": DATASET_REF,
        "stage_dir": str(STAGE.relative_to(ROOT)),
        "uploaded": False,
        "auth_ok": None,
        "message": None,
        "manual_commands": [
            f"bash {KAGGLE_AS.relative_to(ROOT)} primary datasets create -p {STAGE.relative_to(ROOT)} -r zip",
            f"bash {KAGGLE_AS.relative_to(ROOT)} primary datasets version -p {STAGE.relative_to(ROOT)} -m 'partial joint export 720/151' -r zip",
        ],
    }
    if not KAGGLE_AS.is_file():
        status["message"] = "kaggle_as.sh missing"
        return status
    probe = subprocess.run(
        ["bash", str(KAGGLE_AS), "primary", "quota"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    auth_ok = probe.returncode == 0 and "Authentication" not in (probe.stdout + probe.stderr)
    status["auth_ok"] = auth_ok
    if not auth_ok:
        status["message"] = "primary CLI auth failed; staged files only"
        return status
    meta = STAGE / "dataset-metadata.json"
    if not meta.is_file() or "INSERT_SLUG_HERE" in meta.read_text():
        stage_files()
    list_probe = subprocess.run(
        ["bash", str(KAGGLE_AS), "primary", "datasets", "list", "-m", "200"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    slug_exists = SLUG in (list_probe.stdout + list_probe.stderr)
    if slug_exists:
        ver = subprocess.run(
            [
                "bash",
                str(KAGGLE_AS),
                "primary",
                "datasets",
                "version",
                "-p",
                str(STAGE),
                "-m",
                "partial joint export 720/151",
                "-r",
                "zip",
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        ok = ver.returncode == 0
        status["uploaded"] = ok
        status["message"] = ver.stdout.strip() or ver.stderr.strip() or ("version created" if ok else "version failed")
    else:
        cre = subprocess.run(
            ["bash", str(KAGGLE_AS), "primary", "datasets", "create", "-p", str(STAGE), "-r", "zip"],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        ok = cre.returncode == 0
        status["uploaded"] = ok
        status["cli_used"] = "datasets create"
        status["message"] = cre.stdout.strip() or cre.stderr.strip() or ("dataset created" if ok else "create failed")
    return status


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    status = try_upload()
    (OUT / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()