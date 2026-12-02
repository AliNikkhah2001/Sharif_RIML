from pathlib import Path

from src import synthetic_prompt_expansion as synth
from src import t2i_prompt_manifest as base


def _write_source(root: Path) -> None:
    (root / "examples/dataset").mkdir(parents=True)
    files = {
        "color_train.txt": [
            "a blue envelope and a white stamp",
            "a green apple and a red mug",
        ],
        "color_val.txt": [
            "a yellow lemon and a blue bowl",
        ],
        "shape_train.txt": [
            "a round plate and a square napkin",
            "a triangular sign and a circular coin",
        ],
        "shape_val.txt": [
            "a rectangular box and a round button",
        ],
        "texture_train.txt": [
            "a rubber tire and a metallic key",
            "a wooden table and a glass cup",
        ],
        "texture_val.txt": [
            "a plastic bottle and a ceramic mug",
        ],
    }
    for name, lines in files.items():
        (root / "examples/dataset" / name).write_text("\n".join(lines) + "\n")
    (root / "License.txt").write_text("Synthetic test license\n")
    base.LICENSE_SHA256 = base.sha((root / "License.txt").read_bytes())
    base.SOURCE_HASHES = {
        key.replace(".txt", ""): base.sha((root / "examples/dataset" / key).read_bytes())
        for key in files
    }


def test_parse_pair_prompt():
    parts = synth.parse_pair_prompt("a blue envelope and a white stamp")
    assert parts is not None
    assert parts.left == "blue envelope"
    assert parts.right == "white stamp"


def test_generate_template_candidates(tmp_path):
    _write_source(tmp_path)
    records = synth.generate_template_candidates(tmp_path, per_category=2, seed=7)
    assert len(records) == 6
    assert {row["category"] for row in records} == {"color", "shape", "texture"}
    assert all(synth.parse_pair_prompt(row["prompt"]) is not None for row in records)


def test_build_pool(tmp_path):
    _write_source(tmp_path)
    records = synth.generate_template_candidates(tmp_path, per_category=1, seed=11)
    pool = synth.build_pool(records, source_root=tmp_path, mode="template", seed=11)
    assert pool["schema"] == "synthetic-prompt-pool-v1"
    assert pool["counts"] == {"color": 1, "shape": 1, "texture": 1}
