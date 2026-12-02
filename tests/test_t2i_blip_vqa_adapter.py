"""CPU-only synthetic output audits; no BLIP, spaCy, checkpoint or GPU run."""
import json
import sys
from dataclasses import replace
from pathlib import Path

from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import t2i_blip_vqa_adapter as vqa
from paired_evaluation import Pair, validate_join

SOURCE = Path('/tmp/riml-t2i-compbench-prompt-source')


@pytest.fixture
def source(tmp_path, monkeypatch):
    # Synthetic source pin for portable unit tests; no upstream source distributed.
    root = tmp_path / "source"
    root.mkdir()
    (root / "evaluator.py").write_text("synthetic", encoding="utf8")
    import hashlib
    monkeypatch.setattr(vqa, "SOURCE_HASHES", {"evaluator.py": hashlib.sha256(b"synthetic").hexdigest()})
    return root


@pytest.fixture
def entries(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"source-{i}.png"
        Image.new("RGB", (2, 2), (i, 0, 0)).save(path)
        paths.append(str(path))
    return [vqa.ImageEntry("prompt:10", "a red car and a blue dog", "10", "image/one", paths[0], "base", "color", "g"),
            vqa.ImageEntry("prompt:10", "a red car and a blue dog", "2", "image_two", paths[1], "base", "color", "g"),
            vqa.ImageEntry("prompt:2", "a yellow cup", "1", "third", paths[2], "base", "color", "h")]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


def synthetic_official(out, manifest, questions, probabilities):
    """Mirror the upstream torch float32 product and two rounding stages on CPU."""
    n = len(manifest["records"])
    np_num = len(questions)
    reward = torch.zeros((n, np_num), dtype=torch.float32)
    for j in range(np_num):
        annotations, results = [], []
        for i, r in enumerate(manifest["records"]):
            q = questions[j][i]
            annotations.append({"question_id": i, "image": str(out / "samples" / r["filename"]),
                                "question": q, "dataset": "color"})
            # Official model's four-decimal probability is already serialized.
            answer = f"{probabilities[j][i]:.4f}"
            results.append({"question_id": i, "answer": answer})
            reward[i, j] = float(answer) if q else 1
        dump(out / f"annotation{j+1}_blip/vqa_test.json", annotations)
        dump(out / f"annotation{j+1}_blip/VQA/result/vqa_result.json", results)
    final = reward[:, 0]
    for j in range(1, np_num):
        final *= reward[:, j]
    answers = [{"question_id": i, "answer": f"{final[i].item():.4f}"} for i in range(n)]
    dump(out / "annotation_blip/vqa_result.json", answers)
    mean = sum(float(r["answer"]) for r in answers) / n
    (out / "annotation_blip/blip_vqa_score.txt").write_text("BLIP-VQA score:" + str(mean), encoding="utf8")
    return answers, mean


def test_roundtrip_and_official_precision(source, entries, tmp_path):
    out = tmp_path / "run"
    manifest = vqa.prepare_run(entries, out, source)
    assert [r["seed"] for r in manifest["records"]] == ["2", "10", "1"]
    assert [r["filename"] for r in manifest["records"]] == ["a red car and a blue dog_0.png", "a red car and a blue dog_1.png", "a yellow cup_2.png"]
    questions = [["a red car?", "", "a yellow cup?"], ["a blue dog?", "", ""]]
    answers, mean = synthetic_official(out, manifest, questions, [[.06, .9, .00015], [.1225, .8, .9]])
    result = vqa.read_run(out, np_num=2)
    assert [r["official_answer"] for r in result["rows"]] == [r["answer"] for r in answers]
    assert result["official_mean"] == mean
    assert answers[0]["answer"] == "0.0074"  # float64 product would round to 0.0073
    assert result["empty_extraction_count"] == 1
    assert result["rows"][1]["value"] == 1.0 and result["rows"][1]["empty_extraction"]
    assert result["possibly_truncated_count"] == 1
    pairs = [Pair(e.prompt_id, e.seed, e.category, e.group_id) for e in entries]
    assert len(validate_join(result["rows"], pairs, ["base"])) == 3
    with pytest.raises(ValueError, match="incomplete join"):
        validate_join(result["rows"], pairs, ["base", "missing_method"])
    assert "unverified" in result["verification_limit"]


@pytest.mark.parametrize("change,match", [
    (lambda e: replace(e, prompt="a_bad prompt"), "unsupported prompt"),
    (lambda e: replace(e, prompt="../bad"), "unsupported prompt"),
    (lambda e: replace(e, prompt="café"), "unsupported prompt"),
    (lambda e: replace(e, seed="01"), "seed"),
    (lambda e: replace(e, seed=str(1 << 64)), "seed"),
    (lambda e: replace(e, image_path="relative.png"), "image path"),
    (lambda e: replace(e, category="shape"), "category and method"),
    (lambda e: replace(e, method="other"), "category and method"),
    (lambda e: replace(e, group_id="different"), "metadata"),
])
def test_reject_bad_entries(source, entries, tmp_path, change, match):
    entries[1] = change(entries[1])
    with pytest.raises(ValueError, match=match):
        vqa.prepare_run(entries, tmp_path / "run", source)
    assert not (tmp_path / "run").exists()


def test_collision_image_and_existing_output(source, entries, tmp_path):
    for bad, match in [(entries + [entries[0]], "duplicate prompt/seed"),
                       ([entries[0], replace(entries[1], image_id=entries[0].image_id)], "image ID"),
                       ([entries[0], replace(entries[1], image_path=entries[0].image_path)], "duplicate image path")]:
        with pytest.raises(ValueError, match=match):
            vqa.prepare_run(bad, tmp_path / "run", source)
    not_png = tmp_path / "not.png"
    not_png.write_text("invalid", encoding="utf8")
    with pytest.raises(ValueError, match="invalid PNG"):
        vqa.prepare_run([replace(entries[0], image_path=str(not_png))], tmp_path / "run", source)
    vqa.prepare_run(entries, tmp_path / "run", source)
    with pytest.raises(FileExistsError):
        vqa.prepare_run(entries, tmp_path / "run", source)


@pytest.mark.parametrize("case", ["missing", "extra", "wrong_id", "bad_score", "wrong_product", "wrong_mean", "wrong_image", "question_gap", "changed_image", "wrong_category"])
def test_reject_corrupt_outputs(source, entries, tmp_path, case):
    out = tmp_path / "run"
    manifest = vqa.prepare_run(entries, out, source)
    synthetic_official(out, manifest, [["red?", "", "cup?"], ["blue?", "", ""]], [[.5, .2, .3], [.4, .7, .8]])
    phrase = out / "annotation1_blip/VQA/result/vqa_result.json"
    final = out / "annotation_blip/vqa_result.json"
    annotation = out / "annotation1_blip/vqa_test.json"
    if case in {"missing", "extra", "wrong_id", "bad_score"}:
        rows = json.loads(phrase.read_text())
        if case == "missing": rows.pop()
        if case == "extra": rows.append(rows[0])
        if case == "wrong_id": rows[0]["question_id"] = 1
        if case == "bad_score": rows[0]["answer"] = "NaN"
        dump(phrase, rows)
    if case == "wrong_product":
        rows = json.loads(final.read_text()); rows[0]["answer"] = "0.2001"; dump(final, rows)
    if case == "wrong_mean": (out / "annotation_blip/blip_vqa_score.txt").write_text("BLIP-VQA score:0.6")
    if case in {"wrong_image", "wrong_category"}:
        rows = json.loads(annotation.read_text())
        rows[0]["image" if case == "wrong_image" else "dataset"] = "wrong"
        dump(annotation, rows)
    if case == "question_gap":
        rows = json.loads(annotation.read_text()); rows[0]["question"] = ""; dump(annotation, rows)
    if case == "changed_image": (out / "samples" / manifest["records"][0]["filename"]).write_bytes(b"bad")
    with pytest.raises(ValueError):
        vqa.read_run(out, np_num=2)


def test_retrieved_run_is_auditable_without_original_paths(source, entries, tmp_path):
    import shutil
    original = tmp_path / "remote" / "run"
    original.parent.mkdir()
    manifest = vqa.prepare_run(entries, original, source)
    answers, mean = synthetic_official(original, manifest, [["red?", "", "cup?"]], [[.5, .2, .3]])
    retrieved = tmp_path / "downloaded"
    shutil.copytree(original, retrieved)
    shutil.rmtree(original.parent)
    for entry in entries:
        Path(entry.image_path).unlink()
    result = vqa.read_run(retrieved, np_num=1)
    assert result["official_mean"] == mean
    assert [r["official_answer"] for r in result["rows"]] == [r["answer"] for r in answers]
    annotation = retrieved / "annotation1_blip/vqa_test.json"
    data = json.loads(annotation.read_text())
    data[0]["image"] = str(retrieved / "samples" / manifest["records"][0]["filename"])
    dump(annotation, data)
    with pytest.raises(ValueError, match="annotation image"):
        vqa.read_run(retrieved, np_num=1)


def test_pin_actual_checkout_when_available():
    if not SOURCE.is_dir():
        pytest.skip("pinned source checkout not available")
    provenance = vqa.verify_source(SOURCE)
    assert provenance["revision"] == "4aa404212eb5d06e5adbcd9cee696c750d0d25a5"
    assert not provenance["full_checkout_verified"]


def test_modified_source_rejected(source):
    (source / "evaluator.py").write_text("changed")
    with pytest.raises(ValueError, match="source hash mismatch"):
        vqa.verify_source(source)
