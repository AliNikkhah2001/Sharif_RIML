"""Static checks only: never execute notebook cells, load weights or use CUDA."""
import ast
from pathlib import Path

import nbformat


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/kaggle_sd_turbo_baseline_diagnostic.ipynb"


def test_notebook_structure_and_unexecuted_cells():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    assert notebook.nbformat == 4
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert len(code) == 2
    for cell in code:
        assert cell.execution_count is None
        assert not cell.outputs
        ast.parse(cell.source)


def test_notebook_scope_and_safety_contract_are_explicit():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    content = "\n".join(cell.source for cell in notebook.cells)
    for required in (
        "exploratory_baseline_only_not_reno_teacher",
        "A red cube beside a blue sphere.",
        "b261bac6fd2cf515557d5d0707481eafa0485ec2",
        "APPROVED_STAGE = None", "APPROVED_SESSION_SECONDS = None",
        "APPROVED_GPU_HOURS_CAP = None", "MODEL_DIR = None",
        "MODEL_INVENTORY = None", "RIGHTS_AND_ACQUISITION_REVIEWED = False",
        "WATCHDOG_ACCOUNTING_RETENTION_VERIFIED = False",
        "CUDA GPU required; CPU fallback is forbidden.",
        "local_files_only=True", "use_safetensors=True",
        "num_inference_steps=1", "guidance_scale=0.0", "manual_seed(2718)",
        "peak_allocated", "peak_reserved", "nvidia-smi", "sha256.json",
        "not a network sandbox", "independent operator/watchdog",
    ):
        assert required in content
    assert "!pip" not in content
    assert "snapshot_download" not in content
