"""File interchange for the unmodified official T2I-CompBench BLIP-VQA.

Source: https://github.com/Karine-Huang/T2I-CompBench, revision
4aa404212eb5d06e5adbcd9cee696c750d0d25a5. Verify the checkout with
``verify_source`` before staging. This module does not invoke BLIP or spaCy,
download checkpoints, or establish the model/environment versions. Local CPU
checks used Python 3.11, Pillow 11.3.0, torch 2.11.0 and pytest 9.2.0; these
are observed test versions, not a lockfile or an official model environment.
After retrieval, the staged samples are verified by checksum; the original
absolute staging path is recorded for checking official annotation paths.

For each category AND method, call ``prepare_run`` with ImageEntry records and
a new absolute output directory. It writes samples/<literal prompt>_<index>.png
and a reversible manifest; the integer suffix is an adapter-local image ID,
NOT the generation seed. The source prompt must survive the official first-
underscore parsing unchanged; unsupported prompts are rejected, never rewritten.
Then, only after separately approving compute and verifying the environment,
run from the pinned checkout's BLIPvqa_eval directory:
    python BLIP_vqa.py --out_dir /absolute/new/run --np_num 8
Finally call ``read_run`` with that directory and np_num=8. Its rows are directly
compatible with paired_evaluation.validate_join after building independent Pair
records from the study manifest. They retain official four-decimal scores on the
0..1 scale and include extraction flags. Join all runs against that independent
manifest and the complete method list; this module cannot detect omitted runs.

The upstream model rounds each phrase probability to four decimals, stores it
in float32, multiplies sequentially in float32, and rounds the final product
to four decimals. The displayed mean averages those rounded final answers. This
adapter audits those outputs rather than replacing the metric. Empty extraction
is reported, not filtered; eight nonempty questions signals possible truncation,
not proof that additional chunks exist. A successful audit does not validate
semantic phrase extraction, checkpoint provenance, actual model execution,
CUDA floating-point behavior, or equivalence with all CompBench variants.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
from typing import Iterable

from PIL import Image, UnidentifiedImageError

REPOSITORY = "https://github.com/Karine-Huang/T2I-CompBench"
REVISION = "4aa404212eb5d06e5adbcd9cee696c750d0d25a5"
SOURCE_HASHES = {
    "BLIPvqa_eval/BLIP_vqa.py": "ae9685431d20542cf7b3bf0883736c91fdf2bd648b23b8d38c3a4dbc8696a8a4",
    "BLIPvqa_eval/BLIP/train_vqa_func.py": "6c908a4bbb296dcf7535a39822f79ad04751e5360bad31f82a7fff89511c904b",
    "BLIPvqa_eval/models/blip_vqa.py": "4e1ecea6b1adde183193b0a27b74c9d12827c6e0b0ef066bfd70a68e243a604f",
    "BLIPvqa_eval/data/vqa_dataset.py": "64b568579d1ae29b9c9071069be590c0c01a11341567755d6ac42dd889cc5197",
    "BLIPvqa_eval/data/utils.py": "302e642338ac2174a70b152e734401bdce443712da7faad25e8b9c84587a6f8a",
    "BLIPvqa_eval/configs/vqa.yaml": "e156aca60365aceccae0e0b7831ea5bfb2cda5802286baab342369c985ce74c2",
}
SCHEMA = "t2i-compbench-blip-vqa-interchange-v1"
_CATEGORIES = {"color", "shape", "texture"}
_PROMPT = re.compile(r"[A-Za-z0-9 .,!?\x27()\-]+\Z", re.ASCII)
_SEED = re.compile(r"(?:0|[1-9][0-9]*)\Z", re.ASCII)
_SCORE = re.compile(r"(?:0\.[0-9]{4}|1\.0000)\Z", re.ASCII)


@dataclass(frozen=True)
class ImageEntry:
    prompt_id: str
    prompt: str
    seed: str
    image_id: str
    image_path: str
    method: str
    category: str
    group_id: str


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"invalid {name}")
    return value


def verify_source(root: str | Path) -> dict:
    """Verify the audited files byte-for-byte; this is not a full tree audit."""
    root = Path(root)
    for relative, digest in SOURCE_HASHES.items():
        try:
            actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"cannot read source {relative}") from exc
        if actual != digest:
            raise ValueError(f"source hash mismatch: {relative}")
    return {"repository": REPOSITORY, "revision": REVISION, "verified_files_sha256": dict(SOURCE_HASHES),
            "full_checkout_verified": False, "model_checkpoint_version": "unverified",
            "spacy_model_version": "unverified", "model_invocation": "unverified"}


def _validate_entries(entries: Iterable[ImageEntry], *, check_source_images: bool = True) -> list[ImageEntry]:
    entries = list(entries)
    if not entries:
        raise ValueError("empty run")
    keys, image_ids, image_paths, prompt_metadata, text_ids = set(), set(), set(), {}, {}
    run_identity = None
    for e in entries:
        if not isinstance(e, ImageEntry):
            raise ValueError("entries must be ImageEntry records")
        for name in ("prompt_id", "prompt", "image_id", "image_path", "method", "category", "group_id"):
            _text(getattr(e, name), name)
        if not _PROMPT.fullmatch(e.prompt) or not any(c.isalnum() for c in e.prompt):
            raise ValueError("unsupported prompt characters (including underscore or path separators)")
        if not isinstance(e.seed, str) or not _SEED.fullmatch(e.seed) or int(e.seed) > (1 << 64) - 1:
            raise ValueError("seed must be a canonical uint64 decimal string")
        if e.category not in _CATEGORIES:
            raise ValueError("unsupported category")
        if run_identity is None:
            run_identity = (e.category, e.method)
        if run_identity != (e.category, e.method):
            raise ValueError("each run must contain exactly one category and method")
        key = (e.prompt_id, e.seed)
        if key in keys or e.image_id in image_ids:
            raise ValueError("duplicate prompt/seed or image ID")
        metadata = (e.prompt, e.category, e.group_id)
        if e.prompt_id in prompt_metadata and prompt_metadata[e.prompt_id] != metadata:
            raise ValueError("inconsistent prompt metadata")
        prompt_metadata[e.prompt_id] = metadata
        if e.prompt in text_ids and text_ids[e.prompt] != e.prompt_id:
            raise ValueError("same prompt text assigned multiple prompt IDs")
        text_ids[e.prompt] = e.prompt_id
        path = Path(e.image_path)
        if not path.is_absolute() or (check_source_images and not path.is_file()):
            raise ValueError("image path must be an absolute existing file when staging")
        resolved = path.resolve()
        if resolved in image_paths:
            raise ValueError("duplicate image path")
        if check_source_images:
            try:
                with Image.open(resolved) as image:
                    if image.format != "PNG":
                        raise ValueError("image must be PNG")
                    image.verify()
            except (OSError, UnidentifiedImageError) as exc:
                raise ValueError("invalid PNG image") from exc
        keys.add(key)
        image_ids.add(e.image_id)
        image_paths.add(resolved)
    return sorted(entries, key=lambda e: (e.prompt_id, int(e.seed)))


def prepare_run(entries: Iterable[ImageEntry], out_dir: str | Path, source_root: str | Path) -> dict:
    """Validate and stage one category/method run. Never overwrite a run."""
    provenance = verify_source(source_root)
    entries = _validate_entries(entries)
    out = Path(out_dir)
    if not out.is_absolute():
        raise ValueError("out_dir must be absolute")
    out = out.resolve()
    filenames = [f"{e.prompt}_{i}.png" for i, e in enumerate(entries)]
    if any(len(name.encode("utf-8")) > 255 for name in filenames) or len(set(filenames)) != len(filenames):
        raise ValueError("filename collision or too long")
    # No side effects until all inputs have passed validation.
    out.mkdir(parents=False, exist_ok=False)
    try:
        samples = out / "samples"
        samples.mkdir()
        records = []
        for i, (entry, name) in enumerate(zip(entries, filenames)):
            target = samples / name
            shutil.copyfile(entry.image_path, target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            records.append({**asdict(entry), "filename": name, "question_id": i, "image_sha256": digest})
        manifest = {"schema": SCHEMA, "out_dir": str(out), "category": entries[0].category,
                    "method": entries[0].method, "source": provenance, "records": records}
        with (out / "adapter_manifest.json").open("x", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=True, indent=2, allow_nan=False)
            f.write("\n")
    except Exception:
        shutil.rmtree(out)
        raise
    return manifest


def _load_json(path):
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"invalid JSON constant {x}")))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON: {path}") from exc


def _score(value):
    if not isinstance(value, str) or not _SCORE.fullmatch(value):
        raise ValueError("malformed official four-decimal probability")
    return float(value)


def _f32(value):
    return struct.unpack("=f", struct.pack("=f", value))[0]


def _ordered_rows(data, count, label):
    if not isinstance(data, list) or len(data) != count:
        raise ValueError(f"{label}: wrong row count")
    for i, row in enumerate(data):
        if not isinstance(row, dict) or type(row.get("question_id")) is not int or row["question_id"] != i:
            raise ValueError(f"{label}: question_id order/uniqueness mismatch")
    return data


def read_run(out_dir: str | Path, *, np_num: int = 8) -> dict:
    """Audit official annotations/results; return complete scores and warnings.

    Exact comparison is intentionally fail-closed: a precision disagreement is
    an audit failure, not justification to replace or alter an official score.
    """
    if type(np_num) is not int or np_num < 1:
        raise ValueError("np_num must be positive")
    out = Path(out_dir)
    if not out.is_absolute():
        raise ValueError("out_dir must be absolute")
    out = out.resolve()
    manifest = _load_json(out / "adapter_manifest.json")
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("manifest schema mismatch")
    original_out = manifest.get("out_dir")
    if not isinstance(original_out, str) or not Path(original_out).is_absolute():
        raise ValueError("invalid original staging path")
    expected_source = {"repository": REPOSITORY, "revision": REVISION, "verified_files_sha256": dict(SOURCE_HASHES),
                       "full_checkout_verified": False, "model_checkpoint_version": "unverified",
                       "spacy_model_version": "unverified", "model_invocation": "unverified"}
    if manifest.get("source") != expected_source:
        raise ValueError("manifest provenance mismatch")
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("invalid manifest records")
    try:
        entries = [ImageEntry(**{field: r[field] for field in ImageEntry.__dataclass_fields__}) for r in records]
        ordered = _validate_entries(entries, check_source_images=False)
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid manifest record") from exc
    if entries != ordered or manifest.get("category") != entries[0].category or manifest.get("method") != entries[0].method:
        raise ValueError("manifest ordering/category/method mismatch")
    names = []
    for i, (record, entry) in enumerate(zip(records, entries)):
        name = f"{entry.prompt}_{i}.png"
        if type(record.get("question_id")) is not int or record["question_id"] != i or record.get("filename") != name:
            raise ValueError("manifest filename or question ID mismatch")
        names.append(name)
    samples = out / "samples"
    if not samples.is_dir() or {p.name for p in samples.iterdir()} != set(names):
        raise ValueError("sample directory does not match manifest")
    for record, name in zip(records, names):
        path = samples / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record.get("image_sha256"):
            raise ValueError("staged image mismatch")
    questions = [[] for _ in records]
    products = [_f32(1.0) for _ in records]
    for index in range(1, np_num + 1):
        base = out / f"annotation{index}_blip"
        annotations = _ordered_rows(_load_json(base / "vqa_test.json"), len(records), "annotations")
        answers = _ordered_rows(_load_json(base / "VQA/result/vqa_result.json"), len(records), "phrase results")
        for i, (annotation, answer) in enumerate(zip(annotations, answers)):
            # Upstream forms image paths by concatenation, including the /samples/ suffix.
            if annotation.get("image") != str(Path(original_out) / "samples" / names[i]) or annotation.get("dataset") != "color":
                raise ValueError("annotation image path or dataset mismatch")
            q = annotation.get("question")
            if not isinstance(q, str) or (q and (not q.endswith("?") or len(q) == 1 or q[:-1] not in entries[i].prompt)):
                raise ValueError("malformed annotation question or phrase not in prompt")
            if q and questions[i] and questions[i][-1] == "":
                raise ValueError("nonempty question after missing phrase")
            questions[i].append(q)
            probability = _score(answer.get("answer"))  # validate even when upstream ignores it
            factor = _f32(probability if q else 1.0)
            products[i] = _f32(products[i] * factor)
    final = _ordered_rows(_load_json(out / "annotation_blip/vqa_result.json"), len(records), "final results")
    rows = []
    for i, (record, result) in enumerate(zip(records, final)):
        value = _score(result.get("answer"))
        expected = f"{products[i]:.4f}"
        if result["answer"] != expected:
            raise ValueError(f"official final score/float32 rounding mismatch for question_id {i}: expected {expected}")
        count = sum(bool(q) for q in questions[i])
        rows.append({"prompt_id": record["prompt_id"], "seed": record["seed"],
                     "method": record["method"], "category": record["category"],
                     "group_id": record["group_id"], "image_id": record["image_id"],
                     "value": value, "official_answer": result["answer"],
                     "questions": questions[i], "empty_extraction": count == 0,
                     "possibly_truncated": count == np_num})
    mean = sum(r["value"] for r in rows) / len(rows)
    try:
        score_text = (out / "annotation_blip/blip_vqa_score.txt").read_text(encoding="utf-8").strip()
        prefix = "BLIP-VQA score:"
        if not score_text.startswith(prefix):
            raise ValueError("invalid official mean")
        official_mean = float(score_text[len(prefix):].strip())
        # Exact equality is brittle across CUDA/CPU float32 product means; require close match.
        if not math.isfinite(official_mean) or not math.isclose(official_mean, mean, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"official mean/rounding mismatch: file={official_mean!r} rows={mean!r}")
    except OSError as exc:
        raise ValueError("cannot read official mean") from exc
    return {"rows": rows, "official_mean": official_mean, "np_num": np_num,
            "empty_extraction_count": sum(r["empty_extraction"] for r in rows),
            "possibly_truncated_count": sum(r["possibly_truncated"] for r in rows),
            "provenance": manifest["source"],
            "verification_limit": "Output audit only; model invocation, checkpoint, spaCy and environment versions unverified."}
