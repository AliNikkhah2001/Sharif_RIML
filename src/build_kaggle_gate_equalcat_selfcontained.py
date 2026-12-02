#!/usr/bin/env python3
"""Emit self-contained Kaggle notebooks for short_reno_gate and equal_cat_180."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

IPYNB_RULE = """
## Kaggle upload rule (hard)

`kaggle kernels push` uploads **only** the `.ipynb`. Sibling `.py` files in this folder are **not** on the remote kernel unless embedded below.
This notebook materializes every required source file under `/kaggle/working` before `runpy` executes the entry script.
""".strip()

GATE_PY = (
    "short_reno_gate_entry.py",
    "reno_teacher.py",
    "sequential_reward_grad.py",
    "requirements-kaggle.txt",
)

EQUAL_CAT_REL = (
    "notebooks/kaggle_equal_cat_180/equal_cat_180_entry.py",
    "notebooks/kaggle_equal_cat_180/vendor/reno_teacher.py",
    "notebooks/kaggle_equal_cat_180/vendor/sequential_reward_grad.py",
    "notebooks/kaggle_equal_cat_180/vendor/requirements-kaggle.txt",
    "notebooks/kaggle_equal_cat_180/vendor/short_reno_gate_entry.py",
    "notebooks/kaggle_short_reno_gate/short_reno_gate_entry.py",
    "notebooks/kaggle_short_reno_gate/reno_teacher.py",
    "notebooks/kaggle_short_reno_gate/sequential_reward_grad.py",
    "src/equal_cat_blip_vqa_followon.py",
    "src/t2i_blip_vqa_adapter.py",
    "artifacts/mapper_real_export_v1/manifest.json",
)


def _cell(kind: str, source: str, name: str) -> dict:
    value: dict = {
        "cell_type": kind,
        "id": name,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        value["execution_count"] = None
        value["outputs"] = []
    return value


def _embed_map(files: dict[str, Path]) -> dict[str, str]:
    return {name: base64.b64encode(path.read_bytes()).decode() for name, path in files.items()}


def _nbformat(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _kernel_meta(
    *,
    owner: str,
    slug: str,
    title: str,
    code_file: str,
    is_private: bool = False,
) -> dict:
    return {
        "id": f"{owner}/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": is_private,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def build_gate_notebook(*, overview_md: str) -> tuple[dict, list[str]]:
    gate_dir = ROOT / "notebooks/kaggle_short_reno_gate"
    files = {name: gate_dir / name for name in GATE_PY}
    embedded = _embed_map(files)
    embed_json = json.dumps(embedded, separators=(",", ":"))
    materialize = f'''import base64, json, os
from pathlib import Path

WORKDIR = Path("/kaggle/working")
WORKDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("RIML_GATE_MULTISEED_K", "4")

EMBEDDED = json.loads(r"""{embed_json}""")
for name, b64 in EMBEDDED.items():
    data = base64.b64decode(b64)
    dest = WORKDIR / name
    dest.write_bytes(data)
    print("wrote", name, len(data))
# Sibling kernel-metadata.json is not uploaded with notebook pushes; synthesize it.
meta_path = WORKDIR / "kernel-metadata.json"
if not meta_path.is_file():
    meta = {{
        "id": "runtime/reno-short-multireward-gate-v1",
        "title": "Reno Short Multireward Gate V1",
        "code_file": "short_reno_gate.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }}
    meta_path.write_text(json.dumps(meta, indent=2) + "\\n")
    print("wrote kernel-metadata.json synthesized", flush=True)
print("n_embedded", len(EMBEDDED))
'''
    run = '''import runpy
from pathlib import Path

entry = Path("/kaggle/working/short_reno_gate_entry.py")
if not entry.is_file():
    raise FileNotFoundError("missing materialized short_reno_gate_entry.py")
runpy.run_path(str(entry), run_name="__main__")
'''
    overview = overview_md.strip() + "\n\n" + IPYNB_RULE + "\n"
    nb = _nbformat(
        [
            _cell("markdown", overview, "overview"),
            _cell("markdown", "## 1. Materialize embedded sources", "mat-md"),
            _cell("code", materialize, "materialize"),
            _cell("markdown", "## 2. Run Phase A entry", "run-md"),
            _cell("code", run, "run-entry"),
        ]
    )
    return nb, list(embedded)


def build_equal_cat_notebook(*, overview_md: str) -> tuple[dict, list[str]]:
    files = {rel: ROOT / rel for rel in EQUAL_CAT_REL}
    for rel, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(path)
    embedded = _embed_map(files)
    embed_json = json.dumps(embedded, separators=(",", ":"))
    materialize = f'''import base64, json
from pathlib import Path

RIML_ROOT = Path("/kaggle/working/riml")
RIML_ROOT.mkdir(parents=True, exist_ok=True)

EMBEDDED = json.loads(r"""{embed_json}""")
for relpath, b64 in EMBEDDED.items():
    data = base64.b64decode(b64)
    dest = RIML_ROOT / relpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print("wrote", relpath, len(data))
print("n_embedded", len(EMBEDDED))
'''
    run = '''import os
import runpy
from pathlib import Path

entry = Path("/kaggle/working/riml/notebooks/kaggle_equal_cat_180/equal_cat_180_entry.py")
if not entry.is_file():
    raise FileNotFoundError("missing materialized equal_cat_180_entry.py")
os.chdir(entry.parent)
runpy.run_path(str(entry), run_name="__main__")
'''
    overview = overview_md.strip() + "\n\n" + IPYNB_RULE + "\n"
    nb = _nbformat(
        [
            _cell("markdown", overview, "overview"),
            _cell("markdown", "## 1. Materialize embedded sources", "mat-md"),
            _cell("code", materialize, "materialize"),
            _cell("markdown", "## 2. Run equal-cat 180 entry", "run-md"),
            _cell("code", run, "run-entry"),
        ]
    )
    return nb, list(embedded)


GATE_OVERVIEW = """# Short joint ReNO on the 15 vqav9 gate prompts (self-contained)

**Public notebook** for fresh-quota accounts. Machine shape `NvidiaTeslaT4`. `dataset_sources` is empty: the 15 prompts are embedded in the entry script.

Phase A is one seed per prompt by default, plus **`RIML_GATE_MULTISEED_K=4`**: after the baseline 15, (K−1) extra joint seeds run for `REQUIRED_NOUN_IDS` (bird / tin / volcano). Joint ReNO, 50 points (49 SGD updates). Fifteen images are **not** Equal-cat BLIP-VQA and cannot clear **0.6135**.

Without CUDA the entry writes `plan.json` and stops before clone or download. With CUDA it writes PNGs, latent checkpoints, and `scores.json` under `/kaggle/working/short_reno_gate/`."""

EQUAL_OVERVIEW = """# 180-image joint ReNO (equal-cat grid) — self-contained

**Public notebook** for fresh-quota accounts. Machine shape `NvidiaTeslaT4`. Sources and the validation manifest are embedded; nothing is read from this git folder on Kaggle.

**12 manifest seeds × 15 gate prompts = 180 images**, same joint 50-point recipe as Phase A. CUDA generation runs only when `noun_gate_pass.json` in the entry directory says the three-noun read passed. This notebook does **not** score BLIP-VQA and does **not** claim **0.6135** until a later official eval says so.

Without CUDA the entry writes `plan.json` / `layout.json` and stops. Without the noun-gate file on CUDA it writes `refused_noun_gate`."""


def write_bundle(dest: Path, *, nb_name: str, nb: dict, meta: dict) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / nb_name).write_text(json.dumps(nb, indent=1) + "\n")
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()

    gate_nb, gate_embedded = build_gate_notebook(overview_md=GATE_OVERVIEW)
    eq_nb, eq_embedded = build_equal_cat_notebook(overview_md=EQUAL_OVERVIEW)

    gate_name = "short_reno_gate.ipynb"
    eq_name = "equal_cat_180.ipynb"

    bundles = [
        (
            ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_cyrus",
            _kernel_meta(
                owner="cyrusgreatpowerful",
                slug="reno-short-multireward-gate-v1",
                title="Reno Short Multireward Gate V1",
                code_file=gate_name,
            ),
            gate_name,
            gate_nb,
            gate_embedded,
        ),
        (
            ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_meysam",
            _kernel_meta(
                owner="meysamaghili425354",
                slug="reno-short-multireward-gate-v1",
                title="Reno Short Multireward Gate V1",
                code_file=gate_name,
            ),
            gate_name,
            gate_nb,
            gate_embedded,
        ),
        (
            ROOT / "notebooks/kaggle_equal_cat_180",
            _kernel_meta(
                owner="meysamaghili425354",
                slug="reno-equal-cat-180-v1",
                title="Reno Equal Cat 180 V1",
                code_file=eq_name,
            ),
            eq_name,
            eq_nb,
            eq_embedded,
        ),
    ]

    orig_gate = ROOT / "notebooks/kaggle_short_reno_gate/short_reno_gate.ipynb"
    bak = ROOT / "notebooks/kaggle_short_reno_gate/short_reno_gate.ipynb.bak-pre-selfcontained-2026-12-02"
    if orig_gate.is_file() and not bak.is_file():
        bak.write_bytes(orig_gate.read_bytes())

    orig_eq = ROOT / "notebooks/kaggle_equal_cat_180/equal_cat_180.ipynb"
    eq_bak = ROOT / "notebooks/kaggle_equal_cat_180/equal_cat_180.ipynb.bak-pre-selfcontained-2026-12-02"
    if orig_eq.is_file() and not eq_bak.is_file():
        eq_bak.write_bytes(orig_eq.read_bytes())

    report = {}
    for dest, meta, nb_name, nb, embedded in bundles:
        write_bundle(dest, nb_name=nb_name, nb=nb, meta=meta)
        report[str(dest.relative_to(ROOT))] = {
            "kernel_id": meta["id"],
            "embedded": embedded,
            "notebook": nb_name,
        }

    gate_main = ROOT / "notebooks/kaggle_short_reno_gate"
    (gate_main / gate_name).write_text(json.dumps(gate_nb, indent=1) + "\n")
    report[str(gate_main.relative_to(ROOT))] = {
        "kernel_id": json.loads((gate_main / "kernel-metadata.json").read_text())["id"],
        "embedded": gate_embedded,
        "notebook": gate_name,
        "note": "notebook only; kernel-metadata unchanged",
    }

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()