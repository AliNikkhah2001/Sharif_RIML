"""Synthetic CPU orchestration checks only; no evaluator, model or remote job."""
import ast
import json
from pathlib import Path
import sys

import nbformat
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import kaggle_vqa_diagnostic as diagnostic
import t2i_blip_vqa_adapter as adapter
from test_t2i_blip_vqa_adapter import synthetic_official


@pytest.fixture
def setup_inputs(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "evaluator.py").write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(adapter, "SOURCE_HASHES", {"evaluator.py": diagnostic.sha256(source / "evaluator.py")})
    monkeypatch.setattr(diagnostic, "verify_checkout", lambda root: adapter.verify_source(root))
    monkeypatch.setattr(diagnostic, "gpu_info", lambda: {"name": "synthetic"})
    image = tmp_path / "baseline.png"
    Image.new("RGB", (2, 2)).save(image)
    monkeypatch.setattr(diagnostic, "BASELINE_SHA256", diagnostic.sha256(image))
    report = tmp_path / "report.json"
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"synthetic checkpoint")
    bert = tmp_path / "bert"
    bert.mkdir()
    (bert / "vocab.txt").write_text("synthetic")
    work = source / "BLIPvqa_eval"
    (work / "models").mkdir(parents=True)
    (work / "configs").mkdir()
    (work / "models/blip.py").write_text("tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')\ncheckpoint = torch.load(url_or_filename, map_location='cpu')\ncheckpoint = torch.load(cached_file, map_location='cpu')\n")
    (work / "models/vit.py").write_text("from fairscale.nn.checkpoint.checkpoint_activations import checkpoint_wrapper\n")
    (work / "models/blip_vqa.py").write_text("model, msg = load_checkpoint(model, pretrained)\n    #         assert(len(msg.missing_keys)==0)\n")
    (work / "models/med.py").write_text(
        "from transformers.modeling_utils import (\n"
        "    PreTrainedModel,\n"
        "    apply_chunking_to_forward,\n"
        "    find_pruneable_heads_and_indices,\n"
        "    prune_linear_layer,\n"
        ")\n"
        "# end\n"
    )
    (work / "BLIP").mkdir(parents=True, exist_ok=True)
    (work / "BLIP/train_vqa_func.py").write_text(
        "    config = yaml.load(open(config, 'r'), Loader=yaml.Loader)\n"
        "    yaml.dump(config, open(os.path.join(output_dir, 'config.yaml'), 'w'))\n"
    )
    (work / "configs/vqa.yaml").write_text("pretrained: 'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth'\nvit_grad_ckpt: False\n")
    report.write_text(json.dumps({"experiment": "exploratory_sd_turbo_baseline", "status": "completed",
        "prompt": diagnostic.PROMPT, "model": diagnostic.MODEL, "revision": diagnostic.MODEL_REVISION,
        "seed": 1729, "image_sha256": diagnostic.sha256(image)}))
    return {"source_root": source, "baseline_image": image, "baseline_report": report,
            "output_root": tmp_path, "run_id": "trial", "evaluator_timeout_seconds": 5,
            "checkpoint_path": checkpoint, "trusted_checkpoint_sha256": diagnostic.sha256(checkpoint),
            "bert_dir": bert}


def test_fake_subprocess_roundtrip(setup_inputs, monkeypatch):
    def fake_execute(command, cwd, env, log, timeout):
        assert command[1:] == ["BLIP_vqa.py", "--out_dir", str(Path(setup_inputs["output_root"]) / "trial/official_run"), "--np_num", "8"]
        root = Path(command[3])
        manifest = json.loads((root / "adapter_manifest.json").read_text())
        synthetic_official(root, manifest, [["red cube?"]] + [[""]] * 7, [[.5]] * 8)
        assert "weights_only=True" in (Path(cwd) / "models/blip.py").read_text()
        assert env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "1"
        assert env["HF_HUB_OFFLINE"] == "1"
        Path(log).write_text("synthetic invocation\n" + "CHECKPOINT_MISSING_KEYS: [] UNEXPECTED_KEYS: []\n" * 8)
        return 0
    monkeypatch.setattr(diagnostic, "_execute", fake_execute)
    out = diagnostic.run_diagnostic(**setup_inputs)
    record = json.loads((out / "diagnostic.json").read_text())
    result = json.loads((out / "audited_results.json").read_text())
    assert record["status"] == "completed_output_audited_compatibility_equivalence_unverified"
    assert record["checkpoint_sha256"] == __import__("hashlib").sha256(b"synthetic checkpoint").hexdigest()
    assert result["rows"][0]["official_answer"] == "0.5000"
    assert result["rows"][0]["questions"][0] == "red cube?"
    assert not (out / "runtime_cache").exists()
    inventory = json.loads((out / "artifact_inventory.json").read_text())
    assert inventory["files"]["diagnostic.json"]["sha256"] == diagnostic.sha256(out / "diagnostic.json")
    assert "official_run/annotation_blip/vqa_result.json" in inventory["files"]
    with pytest.raises(FileExistsError):
        diagnostic.run_diagnostic(**setup_inputs)


def test_reject_missing_checkpoint_reports(setup_inputs, monkeypatch):
    def incomplete(command, cwd, env, log, timeout):
        Path(log).write_text('synthetic missing reports\n')
        return 0
    monkeypatch.setattr(diagnostic, '_execute', incomplete)
    with pytest.raises(ValueError, match='checkpoint load reports'):
        diagnostic.run_diagnostic(**setup_inputs)
    out = Path(setup_inputs['output_root']) / 'trial'
    assert json.loads((out / 'diagnostic.json').read_text())['status'] == 'failed'
    assert not (out / 'audited_results.json').exists()


def test_failure_and_incomplete_artifacts_retained(setup_inputs, monkeypatch):
    def fail(command, cwd, env, log, timeout):
        Path(log).write_text("synthetic failure")
        return 1
    monkeypatch.setattr(diagnostic, "_execute", fail)
    with pytest.raises(RuntimeError, match="evaluator failed"):
        diagnostic.run_diagnostic(**setup_inputs)
    out = Path(setup_inputs["output_root"]) / "trial"
    record = json.loads((out / "diagnostic.json").read_text())
    assert record["status"] == "failed" and record["evaluator_exit_code"] == 1
    assert (out / "official_run/adapter_manifest.json").exists()
    assert (out / "evaluator.log").exists()
    assert not (out / "audited_results.json").exists()
    assert (out / "artifact_inventory.json").exists()


@pytest.mark.parametrize("field,value", [("seed", 2718), ("prompt", "another prompt"),
    ("image_sha256", "0" * 64), ("status", "failed")])
def test_baseline_invalid_rejected_without_run(setup_inputs, field, value):
    path = setup_inputs["baseline_report"]
    report = json.loads(path.read_text()); report[field] = value
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="baseline"):
        diagnostic.run_diagnostic(**setup_inputs)
    assert not (Path(setup_inputs["output_root"]) / "trial").exists()


def test_gate_and_input_checks(setup_inputs):
    for key, value in [("trusted_checkpoint_sha256", "0" * 64), ("run_id", "../bad"),
                       ("evaluator_timeout_seconds", True), ("evaluator_timeout_seconds", 3601)]:
        with pytest.raises(ValueError):
            diagnostic.run_diagnostic(**dict(setup_inputs, **{key: value}))
    assert not (Path(setup_inputs["output_root"]) / "trial").exists()


def test_unsafe_torch_environment_rejected(setup_inputs, monkeypatch):
    monkeypatch.setenv('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
    with pytest.raises(ValueError, match='unsafe torch-load override'):
        diagnostic.run_diagnostic(**setup_inputs)


def test_image_and_report_cannot_be_swapped_together(setup_inputs):
    path = setup_inputs["baseline_image"]
    Image.new("RGB", (2, 2), (255, 0, 0)).save(path)
    report_path = setup_inputs["baseline_report"]
    report = json.loads(report_path.read_text())
    report["image_sha256"] = diagnostic.sha256(path)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="baseline image hash mismatch"):
        diagnostic.run_diagnostic(**setup_inputs)


def test_subprocess_timeout_kills_process(tmp_path):
    import os
    with pytest.raises(TimeoutError):
        diagnostic._execute([sys.executable, "-c", "import time; time.sleep(10)"], tmp_path,
                            os.environ.copy(), tmp_path / "log", 0.1)


def test_actual_checkout_if_available():
    source = Path('/tmp/riml-t2i-compbench-prompt-source')
    if not source.is_dir():
        pytest.skip('checkout not available')
    assert diagnostic.verify_checkout(source)["git_head_verified"]


def test_notebook_is_unexecuted_and_split_safe():
    path = Path(__file__).resolve().parents[1] / "notebooks/kaggle_official_vqa_diagnostic.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is None and not cell.outputs
            ast.parse(cell.source)
    content = "\n".join(cell.source for cell in notebook.cells)
    for term in ("failed candidate split remains blocked", "EVALUATOR_TIMEOUT_SECONDS = None",
                 "CHECKPOINT_DOWNLOAD_AND_PICKLE_RISK_REVIEWED = False", "not a provider hard stop"):
        assert term in content
    assert "!pip" not in content
