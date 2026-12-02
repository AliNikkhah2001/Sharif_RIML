"""Notebook embed integrity for Kaggle gate / equal-cat self-contained kernels."""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

EMBEDDED_RE = re.compile(r"EMBEDDED = json\.loads\(r\"\"\"(.+?)\"\"\"\)", re.DOTALL)


def _extract_embedded(nb_path: Path) -> dict[str, str]:
    nb = json.loads(nb_path.read_text())
    blob = None
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        match = EMBEDDED_RE.search(src)
        if match:
            blob = match.group(1)
            break
    assert blob is not None, f"no EMBEDDED block in {nb_path}"
    return json.loads(blob)


def test_gate_notebooks_embed_matching_sources():
    gate_dir = ROOT / "notebooks/kaggle_short_reno_gate"
    paths = [
        gate_dir / "short_reno_gate.ipynb",
        ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_cyrus/short_reno_gate.ipynb",
        ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_meysam/short_reno_gate.ipynb",
    ]
    for nb_path in paths:
        embedded = _extract_embedded(nb_path)
        assert set(embedded) == {
            "short_reno_gate_entry.py",
            "reno_teacher.py",
            "sequential_reward_grad.py",
            "requirements-kaggle.txt",
        }
        for name, b64 in embedded.items():
            raw = base64.b64decode(b64)
            assert raw == (gate_dir / name).read_bytes()


def test_equal_cat_embed_paths_and_hashes():
    nb_path = ROOT / "notebooks/kaggle_equal_cat_180/equal_cat_180.ipynb"
    embedded = _extract_embedded(nb_path)
    expected = {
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
    }
    assert set(embedded) == expected
    for relpath, b64 in embedded.items():
        assert base64.b64decode(b64) == (ROOT / relpath).read_bytes()


@pytest.mark.parametrize(
    "meta_path,owner,is_private",
    [
        (
            ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_cyrus/kernel-metadata.json",
            "cyrusgreatpowerful",
            False,
        ),
        (
            ROOT / "notebooks/kaggle_short_reno_gate_selfcontained_meysam/kernel-metadata.json",
            "meysamaghili425354",
            False,
        ),
        (
            ROOT / "notebooks/kaggle_equal_cat_180/kernel-metadata.json",
            "meysamaghili425354",
            False,
        ),
    ],
)
def test_fresh_account_kernel_metadata(meta_path, owner, is_private):
    meta = json.loads(meta_path.read_text())
    assert meta["id"].startswith(f"{owner}/")
    assert meta["is_private"] is is_private
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"