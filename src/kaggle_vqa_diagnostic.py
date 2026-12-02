"""One-image exploratory official BLIP-VQA runner; not a study evaluator.

Accepts only the previously used synthetic baseline prompt and its reported PNG.
It deliberately cannot ingest study manifests, benchmark splits, or arbitrary
prompts. No network or GPU work occurs until run_diagnostic is explicitly called.
A verified checkout is copied and adapted for offline local checkpoint loading.
This compatibility variant is not verified equivalent to upstream. A separately
checkpoint hash and explicit restricted deserialization are required.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import time
try:
    from . import t2i_blip_vqa_adapter as adapter
except ImportError:
    import t2i_blip_vqa_adapter as adapter

PROMPT = "A red cube beside a blue sphere."
MODEL = "stabilityai/sd-turbo"
MODEL_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
BASELINE_SHA256 = "2af8794ee5251fdce26003081afbb9688b8c4ea437b383a2a8af3ffc074edb35"
CHECKPOINT_NAME = "model_base_vqa_capfilt_large.pth"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_checkout(source):
    source = Path(source).resolve(strict=True)
    info = adapter.verify_source(source)
    def git(*args):
        return subprocess.run(["git", "-C", str(source), *args], check=True,
                              capture_output=True, text=True, timeout=30).stdout.strip()
    if Path(git("rev-parse", "--show-toplevel")).resolve() != source:
        raise ValueError("source must be the checkout root")
    if git("rev-parse", "HEAD") != adapter.REVISION:
        raise ValueError("checkout revision mismatch")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("checkout must be clean, including untracked files")
    return {**info, "git_head_verified": True, "git_clean_observed_before_run": True,
            "limitation": "Git status is not a supply-chain security audit; ignored files and runtime dependencies are not verified."}


def verify_baseline(image, report_path):
    image = Path(image).resolve(strict=True)
    report_path = Path(report_path).resolve(strict=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    required = {"experiment": "exploratory_sd_turbo_baseline", "status": "completed",
                "prompt": PROMPT, "model": MODEL, "revision": MODEL_REVISION, "seed": 1729}
    if any(report.get(k) != value or type(report.get(k)) is not type(value) for k, value in required.items()):
        raise ValueError("baseline report identity mismatch")
    digest = sha256(image)
    if report.get("image_sha256") != digest or digest != BASELINE_SHA256:
        raise ValueError("baseline image hash mismatch")
    return {"report_sha256": sha256(report_path), "image_sha256": digest,
            "model": MODEL, "revision": MODEL_REVISION, "seed": "1729",
            "limitation": "Self-reported baseline metadata and hashes do not prove origin."}


def gpu_info():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA GPU required; no CPU fallback")
    p = torch.cuda.get_device_properties(0)
    return {"name": p.name, "physical_vram_bytes": int(p.total_memory),
            "visible_device_count": torch.cuda.device_count(),
            "uuid": str(getattr(p, "uuid", "unavailable")),
            "torch": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
            "physical_capacity_over_14_gib": int(p.total_memory) > 14 * 1024**3}


def observed_environment():
    versions = {}
    for name in ("torch", "torchvision", "transformers", "timm", "fairscale", "spacy", "en-core-web-sm", "ruamel.yaml", "numpy", "Pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    resolved = sorted(f"{dist.metadata.get('Name', 'unknown')}=={dist.version}" for dist in importlib.metadata.distributions())
    return {"python": platform.python_version(), "packages": versions, "installed_distributions": resolved}


def _adapt_source(work, checkpoint, bert_dir):
    """Apply narrowly scoped, fail-closed changes to a temporary pinned copy."""
    edits = {
        "models/blip.py": [
            ("tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')",
             f"tokenizer = BertTokenizer.from_pretrained({str(bert_dir)!r}, local_files_only=True)"),
            ("checkpoint = torch.load(url_or_filename, map_location='cpu')",
             "checkpoint = torch.load(url_or_filename, map_location='cpu', weights_only=True)"),
            ("checkpoint = torch.load(cached_file, map_location='cpu')",
             "raise RuntimeError('Network checkpoint loading is disabled')"),
        ],
        "models/blip_vqa.py": [
            ("model, msg = load_checkpoint(model, pretrained)\n    #         assert(len(msg.missing_keys)==0)",
             "model, msg = load_checkpoint(model, pretrained)\n        print('CHECKPOINT_MISSING_KEYS:', msg.missing_keys, 'UNEXPECTED_KEYS:', msg.unexpected_keys)\n    #         assert(len(msg.missing_keys)==0)"),
        ],
        "models/vit.py": [
            ("from fairscale.nn.checkpoint.checkpoint_activations import checkpoint_wrapper",
             "def checkpoint_wrapper(*args, **kwargs):\n    raise RuntimeError('Gradient checkpointing unsupported by diagnostic')"),
        ],
        # CompBench imports ruamel.yaml then calls yaml.load/dump with PyYAML APIs.
        # Use ruamel safe loader/dumper; coerce lr fields to float.
        "BLIP/train_vqa_func.py": [
            (
                "    config = yaml.load(open(config, 'r'), Loader=yaml.Loader)\n",
                "    from ruamel.yaml import YAML as _RuamelYAML\n"
                "    _ry = _RuamelYAML(typ='safe')\n"
                "    config = _ry.load(Path(config).read_text())\n"
                "    for _k in ('init_lr', 'min_lr', 'weight_decay'):\n"
                "        if _k in config:\n"
                "            config[_k] = float(config[_k])\n",
            ),
            (
                "    yaml.dump(config, open(os.path.join(output_dir, 'config.yaml'), 'w'))\n",
                "    _ry.dump(config, Path(os.path.join(output_dir, 'config.yaml')))\n",
            ),
        ],
        # Kaggle's newer transformers moved several helpers out of modeling_utils.
        "models/med.py": [
            (
                "from transformers.modeling_utils import (\n"
                "    PreTrainedModel,\n"
                "    apply_chunking_to_forward,\n"
                "    find_pruneable_heads_and_indices,\n"
                "    prune_linear_layer,\n"
                ")",
                "from transformers.modeling_utils import PreTrainedModel\n"
                "try:\n"
                "    from transformers.modeling_utils import (\n"
                "        apply_chunking_to_forward,\n"
                "        find_pruneable_heads_and_indices,\n"
                "        prune_linear_layer,\n"
                "    )\n"
                "except ImportError:\n"
                "    from transformers.pytorch_utils import (\n"
                "        apply_chunking_to_forward,\n"
                "        find_pruneable_heads_and_indices,\n"
                "        prune_linear_layer,\n"
                "    )\n",
            ),
        ],
        "configs/vqa.yaml": [
            ("'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth'",
             json.dumps(str(checkpoint))),
        ],
    }
    result = {}
    for relative, replacements in edits.items():
        path = work / relative
        original = path.read_text(encoding="utf-8")
        text = original
        for old, new in replacements:
            if text.count(old) != 1:
                raise ValueError(f"unexpected upstream source in {relative}")
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")
        result[relative] = {"original_sha256": hashlib.sha256(original.encode()).hexdigest(),
                            "modified_sha256": sha256(path)}
    return {"description": "Local checkpoint, explicit weights_only, disable checkpoint URL, local tokenizer, fail-closed gradient-checkpoint shim, transformers chunking import shim, log missing/unexpected keys; scoring unchanged but equivalence unverified.",
            "files": result}


def _write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _execute(command, cwd, env, log_path, timeout):
    with log_path.open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise TimeoutError("evaluator process exceeded timeout")


def run_diagnostic(*, source_root, baseline_image, baseline_report, output_root,
                   run_id, evaluator_timeout_seconds, checkpoint_path, trusted_checkpoint_sha256,
                   bert_dir):
    """Run once in a fresh output directory. Caller must provide external GPU watchdog.

    The subprocess timeout does not cap allocation time or GPU quota. The
    expected digest must be obtained independently of the runtime download;
    weights_only reduces but does not eliminate risks. Incomplete artifacts are retained.
    """
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("invalid run ID")
    if type(evaluator_timeout_seconds) is not int or not 1 <= evaluator_timeout_seconds <= 3600:
        raise ValueError("timeout must be 1..3600 seconds")
    if not isinstance(trusted_checkpoint_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", trusted_checkpoint_sha256):
        raise ValueError("independently trusted checkpoint SHA-256 is required")
    if any(not isinstance(p, (str, Path)) for p in (output_root, source_root, baseline_image, baseline_report, checkpoint_path, bert_dir)):
        raise ValueError("source, baseline, checkpoint, tokenizer and output paths are required")
    checkpoint = Path(checkpoint_path).resolve(strict=True)
    if not checkpoint.is_file() or sha256(checkpoint) != trusted_checkpoint_sha256:
        raise ValueError("checkpoint hash mismatch")
    if os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "0") not in ("0", ""):
        raise ValueError("unsafe torch-load override is set")
    bert_dir = Path(bert_dir).resolve(strict=True)
    if not bert_dir.is_dir() or not (bert_dir / "vocab.txt").is_file():
        raise ValueError("local BERT tokenizer directory with vocab.txt required")
    output_root = Path(output_root)
    if not output_root.is_absolute() or not output_root.is_dir():
        raise ValueError("output_root must be an existing absolute directory")
    # Do not create a run or call CUDA until input/source identity checks pass.
    source = Path(source_root).resolve(strict=True)
    source_info = verify_checkout(source)
    baseline_info = verify_baseline(baseline_image, baseline_report)
    if "vit_grad_ckpt: False" not in (source / "BLIPvqa_eval/configs/vqa.yaml").read_text():
        raise ValueError("compatibility shim requires disabled gradient checkpointing")
    device = gpu_info()
    out = output_root.resolve() / run_id
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    record = {"schema": "synthetic-official-blip-vqa-diagnostic-v1", "status": "started",
              "scope": "one synthetic SD-Turbo baseline image; not a study split or benchmark result",
              "started_utc": datetime.now(timezone.utc).isoformat(), "source": source_info,
              "baseline": baseline_info, "device": device, "environment": observed_environment(),
              "np_num": 8, "evaluator_timeout_seconds": evaluator_timeout_seconds,
              "checkpoint_sha256": trusted_checkpoint_sha256, "expected_official_checkpoint_url": "https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth",
              "tokenizer_files_sha256": {p.relative_to(bert_dir).as_posix(): sha256(p) for p in bert_dir.rglob('*') if p.is_file()},
              "limitations": ["No provider quota or session hard stop; external watchdog required.",
                  "Operator-supplied checkpoint hash trust is not independently authenticated by this program; restricted loading is not a sandbox.",
                  "Evaluator uses modified compatibility code and newer spaCy; official numerical equivalence unverified.",
                  "No evaluator model equivalence, security, split safety, or reproducibility is established.",
                  "GPU-wide memory peaks and accelerator allocation time are not measured."]}
    record_path = out / "diagnostic.json"
    _write(record_path, record)
    cache = None
    try:
        cache = Path(tempfile.mkdtemp(prefix="riml_vqa_cache_"))
        # Copy into a private directory and verify the exact bytes the subprocess will load.
        checkpoint_copy = cache / CHECKPOINT_NAME
        shutil.copyfile(checkpoint, checkpoint_copy)
        if sha256(checkpoint_copy) != trusted_checkpoint_sha256:
            raise ValueError("checkpoint copy hash mismatch")
        work = cache / "evaluator"
        shutil.copytree(source / "BLIPvqa_eval", work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        patch = _adapt_source(work, checkpoint_copy, bert_dir)
        record["compatibility_patch"] = patch
        record["cache_policy"] = "temporary evaluator copy deleted on exit; weights not exported"
        run = out / "official_run"
        entry = adapter.ImageEntry("synthetic-baseline", PROMPT, "1729", "synthetic-baseline-image",
                                   str(Path(baseline_image).resolve()), "sd_turbo_baseline", "color", "synthetic")
        adapter.prepare_run([entry], run, source)
        env = os.environ.copy()
        env["TORCH_HOME"] = str(cache / "torch")
        env["HF_HOME"] = str(cache / "huggingface")
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        command = [sys.executable, "BLIP_vqa.py", "--out_dir", str(run), "--np_num", "8"]
        t = time.monotonic()
        code = _execute(command, work, env, out / "evaluator.log", evaluator_timeout_seconds)
        record["evaluator_seconds"] = time.monotonic() - t
        record["evaluator_exit_code"] = code
        if code:
            raise RuntimeError("official evaluator failed; inspect retained log")
        reports = [line.strip() for line in (out / 'evaluator.log').read_text(errors='replace').splitlines()
                   if 'CHECKPOINT_MISSING_KEYS:' in line]
        record['checkpoint_load_reports'] = reports
        if len(reports) != 8 or any(line != 'CHECKPOINT_MISSING_KEYS: [] UNEXPECTED_KEYS: []' for line in reports):
            raise ValueError('unexpected checkpoint load reports')
        result = adapter.read_run(run, np_num=8)
        _write(out / "audited_results.json", result)
        if sha256(checkpoint_copy) != trusted_checkpoint_sha256:
            raise ValueError("checkpoint copy changed during execution")
        record["status"] = "completed_output_audited_compatibility_equivalence_unverified"
    except BaseException as exc:
        record["status"] = "failed"
        record["error_type"] = type(exc).__name__
        raise
    finally:
        if cache is not None:
            shutil.rmtree(cache, ignore_errors=True)
        record["elapsed_code_seconds"] = time.monotonic() - started
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write(record_path, record)
        files = {}
        for path in sorted(out.rglob("*")):
            if path.is_symlink():
                raise ValueError("symlink in output; artifact inventory not written")
            if path.is_file() and path.name != "artifact_inventory.json":
                files[path.relative_to(out).as_posix()] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        _write(out / "artifact_inventory.json", {"files": files, "limitation": "Hashes do not prove provenance, completeness, or authenticity."})
    return out
