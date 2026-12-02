"""End-to-end synthetic fixtures only; outputs are not research results."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from src import main_results as main
from src import t2i_blip_vqa_adapter as vqa


def ref(path, base):
    return {"path": str(path.relative_to(base)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


@pytest.fixture
def study(tmp_path, monkeypatch):
    # Exercise the exact same code on a tiny fixture, not an assignment-sized set.
    monkeypatch.setattr(main, "TEST_PROMPTS_PER_CATEGORY", 1)
    monkeypatch.setattr(main, "SEEDS_PER_PROMPT", 2)
    source = tmp_path / "source"
    source.mkdir()
    (source / "evaluator.py").write_text("synthetic")
    monkeypatch.setattr(vqa, "SOURCE_HASHES", {"evaluator.py": hashlib.sha256(b"synthetic").hexdigest()})
    prompts = [{"id": c, "text": f"a {c} cube", "category": c, "split": "test", "group_id": c,
                "noise_seeds": ["1", "2"]} for c in main.CATEGORIES]
    manifest = tmp_path / "manifest.json"
    dump(manifest, {"schema": "t2i-prompt-manifest-v2", "status": "synthetic", "prompts": prompts})
    evidence_path = tmp_path / "evidence.txt"
    evidence_path.write_text("synthetic evidence, not a real execution")
    evidence = {key: ref(evidence_path, tmp_path) for key in main.EVIDENCE}
    receipt = tmp_path / "receipt.json"
    dump(receipt, {"schema": "t2i-semantic-review-v1", "status": "FROZEN", "manifest_sha256": ref(manifest, tmp_path)["sha256"],
                   "packet_sha256": "1" * 64, "reviews_sha256": "2" * 64, "registry_sha256": "3" * 64})
    evidence["semantic_review"] = ref(receipt, tmp_path)
    initial, teacher = tmp_path / "initial.npy", tmp_path / "teacher.npy"
    np.save(initial, np.array([0., 0.]))
    np.save(teacher, np.array([2., 0.]))
    records, runs = [], []
    for mi, method in enumerate(main.METHODS):
        output = tmp_path / f"{method}.npy"
        np.save(output, np.array([0. if method == "random" else 2. if method == "teacher" else 1., 0.]))
        for prompt in prompts:
            entries = []
            for seed in prompt["noise_seeds"]:
                image = tmp_path / f"{method}-{prompt['id']}-{seed}.png"
                Image.new("RGB", (2, 2), (mi, int(seed), 0)).save(image)
                entries.append(vqa.ImageEntry(prompt["id"], prompt["text"], seed, image.name, str(image), method, prompt["category"], prompt["group_id"]))
                records.append({"prompt_id": prompt["id"], "seed": seed, "method": method,
                                "image_sha256": ref(image, tmp_path)["sha256"], "initial": ref(initial, tmp_path),
                                "teacher": ref(teacher, tmp_path), "output": ref(output, tmp_path),
                                "seconds": float(mi + 1), "timing_evidence": ref(evidence_path, tmp_path)})
            out = tmp_path / f"run-{method}-{prompt['id']}"
            staged = vqa.prepare_run(entries, out, source)
            annotations, answers, final = [], [], []
            score = 0.2 if method == "random" else 0.6 if method == "teacher" else 0.4
            for i, record in enumerate(staged["records"]):
                annotations.append({"question_id": i, "image": str(out / "samples" / record["filename"]),
                                    "question": prompt["text"] + "?", "dataset": "color"})
                answers.append({"question_id": i, "answer": f"{score:.4f}"})
                final.append({"question_id": i, "answer": f"{score:.4f}"})
            dump(out / "annotation1_blip/vqa_test.json", annotations)
            dump(out / "annotation1_blip/VQA/result/vqa_result.json", answers)
            dump(out / "annotation_blip/vqa_result.json", final)
            (out / "annotation_blip/blip_vqa_score.txt").write_text(f"BLIP-VQA score:{score}")
            runs.append({"path": str(out.relative_to(tmp_path)), "np_num": 1})
    records_path = tmp_path / "records.json"
    dump(records_path, records)
    config = {"analysis_kind": "synthetic_fixture", "records_kind": "synthetic_fixture", "manifest": ref(manifest, tmp_path), "evidence": evidence, "records": ref(records_path, tmp_path),
              "vqa_runs": runs, "bootstrap": {"seed": 5, "n_resamples": 30, "confidence": 0.95, "recovery_threshold": 0.1}}
    return tmp_path, config, records


def test_complete_synthetic_aggregation(study):
    base, config, _ = study
    result = main.aggregate(config, base)
    assert [r["method"] for r in result["table"]] == list(main.METHODS)
    assert result["counts"]["pairs"] == 6
    student = result["table"][2]
    assert student["noise_mse"] == .5
    assert student["vqa_color"] == pytest.approx(.4)
    assert student["end_to_end_seconds"] == 3
    assert student["fid"] is None and student["fid_status"] == "pending"
    assert result["fid"]["status"] == "pending"
    assert student["analysis_kind"] == "synthetic_fixture"
    assert result["split_audit"]["type"] == "frozen_receipt"
    assert result["table"][0]["cosine_undefined_count"] == 6
    comparison = result["paired_vqa"]["overall"]["comparisons"]["m1"]
    assert comparison["difference"] == pytest.approx(.2)
    assert comparison["recovery"]["percent"] == pytest.approx(50)
    assert len(result["prompt_vqa_differences"]) == 21
    assert len(result["provenance"]["vqa_runs"]) == 24
    assert result == main.aggregate(config, base)


@pytest.mark.parametrize("mutation,match", [
    ("missing", "incomplete join"), ("duplicate", "duplicate generation"),
    ("wrong_image", "VQA image differs"), ("bad_mse", "random output"),
    ("changed_teacher", "differs across methods"), ("nan_time", "seconds"),
    ("missing_sweep", "incomplete VQA"), ("missing_evidence", "provenance evidence"),
    ("checksum", "SHA-256 mismatch"), ("wrong_prompt", "prompt differs"),
    ("unfrozen", "semantic review receipt"),
])
def test_reject_incomplete_or_unproven_inputs(study, mutation, match):
    base, config, records = study
    config = copy.deepcopy(config)
    if mutation == "missing": records.pop()
    if mutation == "duplicate": records.append(copy.deepcopy(records[0]))
    if mutation == "wrong_image": records[0]["image_sha256"] = "0" * 64
    if mutation == "bad_mse": records[0]["output"] = records[-1]["output"]
    if mutation == "changed_teacher": records[1]["teacher"] = records[1]["initial"]
    if mutation == "nan_time": records[0]["seconds"] = -1
    if mutation == "missing_sweep": config["vqa_runs"].pop()
    if mutation == "missing_evidence": config["evidence"].pop("generator")
    if mutation == "checksum": config["manifest"]["sha256"] = "0" * 64
    if mutation == "unfrozen":
        path = base / config["evidence"]["semantic_review"]["path"]
        receipt = json.loads(path.read_text())
        receipt["status"] = "DRAFT"
        dump(path, receipt)
        config["evidence"]["semantic_review"] = ref(path, base)
    if mutation == "wrong_prompt":
        path = base / config["manifest"]["path"]
        manifest = json.loads(path.read_text())
        manifest["prompts"][0]["text"] = "another prompt"
        dump(path, manifest)
        config["manifest"] = ref(path, base)
        receipt = base / config["evidence"]["semantic_review"]["path"]
        receipt_data = json.loads(receipt.read_text())
        receipt_data["manifest_sha256"] = config["manifest"]["sha256"]
        dump(receipt, receipt_data)
        config["evidence"]["semantic_review"] = ref(receipt, base)
    path = base / config["records"]["path"]
    dump(path, records)
    config["records"] = ref(path, base)
    with pytest.raises(ValueError, match=match):
        main.aggregate(config, base)


def bounded_audit(base, config):
    return {"schema": "t2i-bounded-split-audit-v1", "status": "COMPLETED",
            "manifest_sha256": config["manifest"]["sha256"], "audit_type": "bounded_automated",
            "methodology": "Deterministic lexical comparisons", "scope": "Selected prompts only",
            "findings": "One unresolved pair", "limitations": "No semantic completeness or human review",
            "unresolved_high_risk_count": 1, "synthetic": True,
            "artifacts": [config["evidence"]["protocol"]]}


def test_bounded_audit_is_explicitly_weaker_and_fid_pending(study):
    base, config, _ = study
    path = base / "bounded.json"
    audit = bounded_audit(base, config)
    dump(path, audit)
    config["evidence"]["semantic_review"] = ref(path, base)
    result = main.aggregate(config, base)
    info = result["split_audit"]
    assert info["type"] == "bounded_automated" and info["scope"] == "Selected prompts only"
    assert info["unresolved_high_risk_count"] == 1
    assert "not exhaustive" in info["verification"] and "sealed test" in info["verification"]
    assert result["table"][0]["split_audit_type"] == "bounded_automated"
    assert result["fid"]["status"] == "pending"
    assert all(row["fid"] is None for row in result["table"])
    assert result["m3_sweep"]["steps"] == [1, 2, 4, 8]
    assert "project proposal" in result["m3_sweep"]["origin"]


@pytest.mark.parametrize("change,match", [("design_only", "incomplete bounded"),
    ("wrong_manifest", "bound to manifest"), ("missing_scope", "requires scope"),
    ("missing_artifacts", "supporting artifacts"), ("bad_artifact", "SHA-256 mismatch"),
    ("bad_type", "audit type"), ("bad_count", "audit status"), ("synthetic_research", "synthetic audit")])
def test_bounded_audit_validation(study, change, match):
    base, config, _ = study
    audit = bounded_audit(base, config)
    kind = "synthetic_fixture"
    if change == "design_only": audit["status"] = "DESIGN_ONLY_NO_REVIEWS_NO_RELEASE"
    if change == "wrong_manifest": audit["manifest_sha256"] = "0" * 64
    if change == "missing_scope": audit["scope"] = " "
    if change == "missing_artifacts": audit["artifacts"] = []
    if change == "bad_artifact": audit["artifacts"] = [{"path": "evidence.txt", "sha256": "0" * 64}]
    if change == "bad_type": audit["audit_type"] = "exhaustive"
    if change == "bad_count": audit["unresolved_high_risk_count"] = True
    if change == "synthetic_research": kind = "research"
    with pytest.raises(ValueError, match=match):
        main._split_audit(json.dumps(audit), config["manifest"]["sha256"], base, kind)


def test_automated_split_schema_preserves_audit_and_does_not_claim_freeze(study):
    base, config, _ = study
    manifest_path = base / config["manifest"]["path"]
    manifest = json.loads(manifest_path.read_text())
    manifest["schema"] = "t2i-automated-bounded-design-v1"
    manifest["audit"] = {"semantic_components_spanning_selected_splits": 2,
                         "limitations": ["unselected bridge risk"]}
    dump(manifest_path, manifest)
    config["manifest"] = ref(manifest_path, base)
    audit = bounded_audit(base, config)
    audit["artifacts"].append(config["manifest"])
    path = base / "bounded.json"
    dump(path, audit)
    config["evidence"]["semantic_review"] = ref(path, base)
    result = main.aggregate(config, base)
    assert result["split_audit"]["automated_manifest_audit"]["semantic_components_spanning_selected_splits"] == 2
    assert result["split_audit"]["overall_status"] == "unresolved_risk"


def test_research_rejects_explicit_synthetic_records(study):
    base, config, _ = study
    config["analysis_kind"] = "research"
    with pytest.raises(ValueError, match="records_kind"):
        main.aggregate(config, base)


def test_research_rejects_explicit_synthetic_manifest(study):
    base, config, _ = study
    config["analysis_kind"] = "research"
    config["records_kind"] = "research"
    with pytest.raises(ValueError, match="synthetic manifest"):
        main.aggregate(config, base)


def test_empty_or_unverified_files_are_rejected(study):
    base, config, _ = study
    file = base / config["evidence"]["protocol"]["path"]
    file.write_text("")
    config["evidence"]["protocol"] = ref(file, base)
    with pytest.raises(ValueError, match="empty artifact"):
        main.aggregate(config, base)


def test_duplicate_json_keys_and_invalid_manifest():
    with pytest.raises(ValueError, match="duplicate JSON"):
        main._json('{"x":1,"x":2}')
    with pytest.raises(ValueError, match="all three categories"):
        main._expected({"schema": "t2i-prompt-manifest-v2", "prompts": [{"id": "a", "text": "a", "split": "test", "category": "color", "group_id": "a", "noise_seeds": ["1"]}]})


def test_cli_writes_new_json_and_csv(study, monkeypatch):
    base, config, _ = study
    config_path = base / "config.json"
    dump(config_path, config)
    output = base / "main-results.json"
    monkeypatch.setattr(sys, "argv", ["main_results", "--config", str(config_path), "--output", str(output)])
    main.main()
    assert json.loads(output.read_text())["schema"] == "main-results-v1"
    assert "vqa_color" in output.with_suffix(".csv").read_text()
    with pytest.raises(ValueError, match="not already exist"):
        main.main()


def test_cli_missing_artifacts_creates_no_outputs(tmp_path):
    config = tmp_path / "config.json"
    dump(config, {})
    output = tmp_path / "result.json"
    run = subprocess.run([sys.executable, "-m", "src.main_results", "--config", str(config), "--output", str(output)], capture_output=True, text=True)
    assert run.returncode != 0
    assert not output.exists() and not output.with_suffix(".csv").exists()
