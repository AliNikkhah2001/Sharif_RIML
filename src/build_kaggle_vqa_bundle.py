"""Build an unexecuted Kaggle notebook embedding local VQA modules.

Run `python src/build_kaggle_vqa_bundle.py`. No network, submission, datasets,
weights, or credentials are included. Generated notebook must be reviewed before
any parent-coordinated Kaggle run; environment compatibility is not certified.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks" / "kaggle_official_vqa"
MODULES = ("t2i_blip_vqa_adapter.py", "kaggle_vqa_diagnostic.py")


def _cell(kind, ident, text):
    base = {"cell_type": kind, "id": ident, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


def build():
    modules = {name: (ROOT / "src" / name).read_text(encoding="utf-8") for name in MODULES}
    hashes = {name: hashlib.sha256(data.encode()).hexdigest() for name, data in modules.items()}
    embedded = "MODULES = " + repr(modules) + "\nMODULE_SHA256 = " + repr(hashes) + "\n"
    baseline_dir = ROOT / 'artifacts' / 'kaggle_sd_turbo_smoke_v2' / 'output' / 'sd_turbo_smoke'
    baseline = (baseline_dir / 'baseline.png').read_bytes()
    baseline_report = (baseline_dir / 'report.json').read_bytes()
    if hashlib.sha256(baseline).hexdigest() != '2af8794ee5251fdce26003081afbb9688b8c4ea437b383a2a8af3ffc074edb35':
        raise ValueError('smoke baseline image hash mismatch')
    baseline_data = "BASELINE_PNG_B64 = " + repr(base64.b64encode(baseline).decode('ascii')) + "\n"
    baseline_data += "BASELINE_REPORT_B64 = " + repr(base64.b64encode(baseline_report).decode('ascii')) + "\n"
    overview = """# One-image BLIP-VQA compatibility diagnostic

One existing synthetic image only; the failed study split is not used. No study/test manifest is accepted. This is not an official benchmark score. This notebook uses a *modified copy* of the pinned evaluator for a local checkpoint, restricted `torch.load(weights_only=True)` and offline BERT tokenizer. Scoring code is unchanged but equivalence with the official environment is unverified. Newer spaCy model versions can change noun-phrase extraction.

The previously retrieved SD-Turbo smoke image and report are embedded; image SHA-256 and report identity are checked. The checkpoint is downloaded from the HTTPS URL referenced in the pinned evaluator configuration and verified against SHA-256 `7a7d546209f1ccfa8b3cd3a0138c53e0d1e95e4a4bc280bef8f67e20fe4925ae`, independently calculated on 2026-11-19 from that URL; its MD5 also matched the object server's header and its SHA-256 matched a third-party mirror. This is an observed digest, not an independently published signed Salesforce checksum; it verifies byte consistency, not security or historical model identity. The [Salesforce HF safetensors conversion](https://huggingface.co/Salesforce/blip-vqa-capfilt-large/discussions/14) is a large-architecture model, not established equivalent to the base architecture in the [official config](https://github.com/salesforce/BLIP/blob/main/configs/vqa.yaml).

Setup uses a provisional environment (Python 3.13, Torch 2.11, transformers 4.49, timm 0.4.12, ruamel.yaml 0.17.40, spaCy 3.8.7/model 3.8.0); not a solved lock or tested Kaggle execution. CPU imports succeeded on macOS Python 3.11 with NumPy 1.26.4 and a mocked checkpoint wrapper; this is not a Kaggle environment validation. A narrow fairscale checkpointing shim fails if enabled, which the pinned VQA config disables. Setup downloads packages, source, tokenizer and checkpoint; checkpoint hash verification occurs before `torch.load`. `weights_only` is not a sandbox, and digests do not prove safety. HF offline flags are not a network sandbox.

The operator must independently review compute, quota, platform timeout and shutdown. Notebook subprocess timeouts cannot stop setup, billing or the session itself. Stage files, including the downloaded checkpoint, are retained under /kaggle/working; retrieve only permitted artifacts, independently verify hashes, and consider storage and sensitive paths. A hard kill can lose local files or prevent inventory creation. No remote action is performed by creating this bundle.
"""
    config = """RUN_ID = 'vqa_synthetic_001'
CHECKPOINT_URL = 'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth'
CHECKPOINT_SHA256 = '7a7d546209f1ccfa8b3cd3a0138c53e0d1e95e4a4bc280bef8f67e20fe4925ae'  # observed from official URL; not publisher-signed
EVALUATOR_TIMEOUT_SECONDS = 1200  # subprocess only; platform timeout/watchdog required
"""
    setup = r'''import base64, hashlib, json, os, pathlib, subprocess, sys, tempfile
from pathlib import Path
# Stage logs and downloads under provider output; hard kills can still lose them.
work = Path('/kaggle/working') / (RUN_ID + '-stage')
work.mkdir(parents=True, exist_ok=False)
stage_created = True
print('Staging in', work, flush=True)
BASELINE_PNG = str(work / 'baseline.png')
BASELINE_REPORT = str(work / 'baseline-report.json')
Path(BASELINE_PNG).write_bytes(base64.b64decode(BASELINE_PNG_B64, validate=True))
Path(BASELINE_REPORT).write_bytes(base64.b64decode(BASELINE_REPORT_B64, validate=True))
if hashlib.sha256(Path(BASELINE_PNG).read_bytes()).hexdigest() != '2af8794ee5251fdce26003081afbb9688b8c4ea437b383a2a8af3ffc074edb35':
    raise RuntimeError('Embedded baseline hash mismatch.')
# Retrieve the exact configured upstream object and verify before deserialization.
import urllib.request
checkpoint = work / 'model_base_vqa_capfilt_large.pth'
h = hashlib.sha256()
with urllib.request.urlopen(CHECKPOINT_URL, timeout=120) as response, checkpoint.open('xb') as output:
    while True:
        block = response.read(1024 * 1024)
        if not block:
            break
        output.write(block)
        h.update(block)
if h.hexdigest() != CHECKPOINT_SHA256:
    raise RuntimeError('Checkpoint SHA-256 mismatch.')
CHECKPOINT_PATH = str(checkpoint)
project = work / 'project'; project.mkdir()
for name, content in MODULES.items():
    if hashlib.sha256(content.encode()).hexdigest() != MODULE_SHA256[name]:
        raise RuntimeError('Embedded module SHA-256 mismatch.')
    (project / name).write_text(content, encoding='utf-8')
source = work / 'T2I-CompBench'
subprocess.run(['git', 'clone', '--no-checkout', 'https://github.com/Karine-Huang/T2I-CompBench.git', str(source)], check=True, timeout=180)
subprocess.run(['git', '-C', str(source), 'checkout', '--detach', '4aa404212eb5d06e5adbcd9cee696c750d0d25a5'], check=True, timeout=60)
# Candidate versions, not a verified lock; no Torch reinstall or dependency resolution.
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', 'transformers==4.49.0', 'tokenizers==0.21.1', 'huggingface-hub==0.29.3', 'timm==0.4.12', 'ruamel.yaml==0.17.40'], check=True, timeout=300)
# Resolve spaCy's compiled dependency family together rather than mixing ABI builds.
subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=:all:', 'spacy==3.8.7', 'thinc>=8.3.4,<8.4.0'], check=True, timeout=300)
# Official spaCy model wheel is validated against the publisher's release checksum.
wheel = work / 'en_core_web_sm-3.8.0-py3-none-any.whl'
import urllib.request
url = 'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
urllib.request.urlretrieve(url, wheel)
if hashlib.sha256(wheel.read_bytes()).hexdigest() != '1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85':
    raise RuntimeError('spaCy model wheel digest mismatch')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', str(wheel)], check=True, timeout=90)
# The runner patches the unused gradient checkpoint wrapper to fail closed.
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
# Local BERT files from an immutable source revision; no model weights downloaded.
bert = work / 'bert'; bert.mkdir()
base = 'https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/'
for name in ('vocab.txt', 'tokenizer_config.json', 'config.json'):
    urllib.request.urlretrieve(base + name, bert / name)
import importlib.metadata
versions = {name: importlib.metadata.version(name) for name in
            ('torch', 'torchvision', 'transformers', 'tokenizers', 'huggingface-hub', 'timm',
             'ruamel.yaml', 'spacy', 'en-core-web-sm', 'numpy', 'Pillow')}
(work / 'package-versions.json').write_text(json.dumps(versions, indent=2, sort_keys=True) + '\n')
# Missing dependencies, incompatible wheel requirements and broken binary imports fail before evaluation.
with (work / 'pip-check.log').open('x') as log:
    subprocess.run([sys.executable, '-m', 'pip', 'check'], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
import torch, torchvision, transformers, timm, spacy, ruamel.yaml
spacy.load('en_core_web_sm')
print('Environment staged; evaluator source and tokenizer hashes are retained by the runner.', flush=True)
'''
    # Persist ordinary setup failures as well as evaluator failures; a provider
    # hard kill may still prevent these writes and can discard the working disk.
    import textwrap
    setup = ("import json, os, traceback\nfrom pathlib import Path\n"
             "stage_path = Path('/kaggle/working') / (RUN_ID + '-stage')\n"
             "stage_created = False\n"
             "try:\n" + textwrap.indent(setup, '    ') +
             "    (work / 'stage-status.json').write_text(json.dumps({'status': 'completed'}) + '\\n')\n"
             "except BaseException as exc:\n"
             "    if stage_created:\n"
             "        (stage_path / 'stage-traceback.txt').write_text(traceback.format_exc())\n"
             "        (stage_path / 'stage-status.json').write_text(json.dumps({'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)}) + '\\n')\n"
             "    raise\n")
    run = r'''sys.path.insert(0, str(project))
from kaggle_vqa_diagnostic import run_diagnostic
output = run_diagnostic(source_root=source, baseline_image=BASELINE_PNG, baseline_report=BASELINE_REPORT,
    output_root='/kaggle/working', run_id=RUN_ID, evaluator_timeout_seconds=EVALUATOR_TIMEOUT_SECONDS,
    checkpoint_path=CHECKPOINT_PATH, trusted_checkpoint_sha256=CHECKPOINT_SHA256, bert_dir=bert)
print('Artifacts:', output, '— retrieve, verify, and terminate independently.')
'''
    notebook = {"cells": [_cell("markdown", "overview", overview), _cell("code", "configuration", config),
                          _cell("code", "embedded-modules", embedded), _cell("code", "baseline-data", baseline_data), _cell("code", "stage", setup),
                          _cell("code", "evaluate", run)],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    metadata = {"id": "alinikkhah2001/official-vqa-synthetic-diagnostic", "title": "Official VQA Synthetic Diagnostic",
                "code_file": "official_vqa.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": True, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
                "kernel_sources": [], "model_sources": []}
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "official_vqa.ipynb").write_text(json.dumps(notebook, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    (DEST / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return hashes


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
