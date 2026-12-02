#!/usr/bin/env python3
"""Build unsubmitted Kaggle notebook: M2 on partial joint teacher safetensors.

Mounts a dataset that contains `train.safetensors` and `validation.safetensors`
from `mapper_export_expscale_partial_v1` (upload as private Kaggle dataset after Dec 5 gate).
No network install; not submitted by this script.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "teacher_joint_m2_partial_train.py",
    "mapper_training.py",
    "production_mappers.py",
    "token_routing.py",
)


def cell(kind, source, identity):
    obj = {"cell_type": kind, "id": identity, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        obj.update(execution_count=None, outputs=[])
    return obj


def build(
    destination: Path,
    *,
    owner: str,
    run_tag: str,
    dataset_source: str,
    export_mount: str,
    epochs: int = 60,
    batch_size: int = 16,
    device: str = "cuda",
):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", owner) or not re.fullmatch(r"[a-z0-9-]{1,30}", run_tag):
        raise ValueError("invalid owner or run tag")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", dataset_source):
        raise ValueError("dataset source must be owner/slug")
    mount = Path(export_mount)
    if not mount.is_absolute() or ".." in mount.parts:
        raise ValueError("export mount must be absolute")
    inputs = {"src/" + name: (ROOT / "src" / name).read_bytes() for name in MODULES}
    files = {
        name: {"data": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in inputs.items()
    }
    intro = """# Teacher-joint M2 partial export — unsubmitted

Trains production `LatentMapper` M2 (CVAE) on pre-exported joint ReNO teacher latents.
**Not** Equal-cat BLIP-VQA. Upload partial export as a private dataset (safetensors only).
"""
    setup = (
        "RUN_TAG = "
        + repr(run_tag)
        + "\nFILES = "
        + repr(files)
        + "\nEXPORT_MOUNT = "
        + repr(str(mount))
        + "\nEPOCHS = "
        + repr(epochs)
        + "\nBATCH = "
        + repr(batch_size)
        + "\nDEVICE = "
        + repr(device)
        + "\n"
    )
    runner = r'''import base64, hashlib, json, os, shutil, sys, traceback
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
root = Path('/kaggle/working') / 'teacher-joint-m2-' + RUN_TAG
root.mkdir(exist_ok=True)
code = root / 'code'
code.mkdir(exist_ok=True)
for name, item in FILES.items():
    rel = Path(name)
    rel.parent.mkdir(parents=True, exist_ok=True)
    blob = base64.b64decode(item['data'])
    if hashlib.sha256(blob).hexdigest() != item['sha256']:
        raise ValueError('embedded file hash mismatch: ' + name)
    rel_path = root / name if name.startswith('src/') else code / name
    rel_path.parent.mkdir(parents=True, exist_ok=True)
    with open(root / name, 'wb') as stream:
        stream.write(blob)
export = Path(EXPORT_MOUNT)
for candidate in (export, export / 'mapper_export_expscale_partial_v1'):
    if (candidate / 'train.safetensors').is_file():
        export = candidate
        break
if not (export / 'train.safetensors').is_file():
    raise FileNotFoundError('train.safetensors not under ' + str(EXPORT_MOUNT))
os.environ['PYTHONPATH'] = str(root / 'src')
os.symlink(export, root / 'partial_export', target_is_directory=True) if export.is_dir() else None
# Script resolves EXPORT relative to repo root; patch via cwd
partial = root / 'artifacts' / 'mapper_export_expscale_partial_v1'
partial.mkdir(parents=True, exist_ok=True)
for name in ('train.safetensors', 'validation.safetensors'):
    src = export / name
    if not src.is_file():
        raise FileNotFoundError(name)
    dest = partial / name
    if not dest.exists():
        shutil.copy2(src, dest)
out = root / 'm2_out'
try:
    import subprocess
    cmd = [sys.executable, '-u', str(root / 'src' / 'teacher_joint_m2_partial_train.py'),
           '--device', DEVICE, '--epochs', str(EPOCHS), '--batch-size', str(BATCH), '--out', str(out)]
    subprocess.check_call(cmd, cwd=str(root))
except BaseException:
    (root / 'traceback.txt').write_text(traceback.format_exc())
    raise
print('Done. Summary:', out / 'summary.json', flush=True)
'''
    notebook = {
        "cells": [cell("markdown", intro, "overview"), cell("code", setup, "inputs"), cell("code", runner, "run")],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    meta = {
        "id": f"{owner}/teacher-joint-m2-partial-{run_tag}",
        "title": f"Teacher joint M2 partial {run_tag}",
        "code_file": "m2.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": device == "cuda",
        "enable_internet": False,
        "dataset_sources": [dataset_source],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "m2.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
    (destination / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"embedded_sha256": {k: v["sha256"] for k, v in files.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--owner", default="alinikkhah2001")
    p.add_argument("--run-tag", default="dec5-v1")
    p.add_argument("--dataset-source", default="alinikkhah2001/mapper-expscale-partial-v1")
    p.add_argument(
        "--export-mount",
        default="/kaggle/input/mapper-expscale-partial-v1",
    )
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    print(json.dumps(build(args.destination, owner=args.owner, run_tag=args.run_tag,
                          dataset_source=args.dataset_source, export_mount=args.export_mount,
                          epochs=args.epochs, batch_size=args.batch_size, device=args.device), indent=2))


if __name__ == "__main__":
    main()