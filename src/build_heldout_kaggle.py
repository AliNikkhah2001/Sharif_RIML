"""Build, but do not submit, an offline Kaggle held-out execution notebook.

The configuration refers to mounted, separately provisioned data and checkpoints.
No study data, weights or credentials are embedded. Run locally with
python -m src.build_heldout_kaggle --help.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

from .heldout_kaggle_runner import validate_config

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, name, text):
    obj = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code':
        obj.update(execution_count=None, outputs=[])
    return obj


def build(destination, config_path, *, owner, run_tag, dataset_sources, watchdog_seconds=3600, release_test=False,
          resume_from=None):
    if type(release_test) is not bool:
        raise ValueError('release_test must be boolean')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,30}', run_tag):
        raise ValueError('invalid owner or run tag')
    if not dataset_sources or len(set(dataset_sources)) != len(dataset_sources) or any(
        not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+', s) for s in dataset_sources):
        raise ValueError('dataset sources must be distinct owner/slug names')
    if type(watchdog_seconds) is not int or not 1 <= watchdog_seconds <= 86400:
        raise ValueError('invalid watchdog')
    if resume_from is not None:
        p = Path(resume_from)
        if not p.is_absolute() or '..' in p.parts or p == Path('/kaggle/input') or not p.is_relative_to('/kaggle/input'):
            raise ValueError('trusted prior generated directory must be mounted under /kaggle/input')
    raw_config = Path(config_path).read_bytes()
    config = validate_config(json.loads(raw_config))
    for key in ('dataset', 'export', 'selection', 'inputs', 'vqa_source', 'vqa_checkpoint', 'bert_dir'):
        p = Path(config[key])
        if '..' in p.parts or p == Path('/kaggle/input') or not p.is_relative_to('/kaggle/input'):
            raise ValueError('staged paths must be under /kaggle/input: ' + key)
    # generation.json inventories every Python file in this package. Include all
    # local sources for provenance, including modules loaded lazily upstream.
    files = {'src/' + p.name: p.read_bytes() for p in sorted((ROOT / 'src').glob('*.py'))}
    files['config.json'] = raw_config
    encoded = {name: {'data': base64.b64encode(raw).decode('ascii'), 'sha256': hashlib.sha256(raw).hexdigest()}
               for name, raw in files.items()}
    intro = '''# Matched held-out generation and VQA — not submitted

Requires genuine teacher data, frozen validation-selected mapper checkpoints,
the matching export and input manifest, pinned source and separately staged model
and tokenizer. The execution configuration pins identities and exact package
versions; it does not authenticate them. The runtime must already contain compatible
packages and local model files. No package installation or network access occurs.
The modified compatibility evaluator was tested on one synthetic image only;
formal equivalence to upstream is unverified. A watchdog kills the process group,
not the platform session: set an independent provider timeout and monitor quota.
Outputs contain prompts, latents and images; retain and handle them appropriately.
Optional resume imports validated generation checkpoints from an explicitly mounted,
operator-trusted prior generated directory into a fresh output. VQA restarts.
Provider hard kills can lose even flushed local files and prevent final inventory.
Test release is an operator assertion after checkpoint selection, not proof of custody.
'''
    settings = ('FILES = ' + repr(encoded) + '\nRUN_TAG = ' + repr(run_tag) +
                '\nWATCHDOG_SECONDS = ' + repr(watchdog_seconds) +
                '\nRELEASE_TEST = ' + repr(release_test) + '  # operator assertion after validation freeze\n' +
                'RESUME_FROM = ' + repr(resume_from) + '  # trusted mounted generated directory or None\n')
    runner = r'''import base64, hashlib, json, os, pathlib, shutil, signal, subprocess, sys, time, traceback
from pathlib import Path
root = Path('/kaggle/working') / ('heldout-' + RUN_TAG)
root.mkdir(exist_ok=False)
code = root / 'code'; code.mkdir()
start = time.monotonic()
proc = None
try:
    if not RELEASE_TEST:
        raise PermissionError('Set RELEASE_TEST only after the validation checkpoint is fixed')
    for name, item in FILES.items():
        raw = base64.b64decode(item['data'], validate=True)
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('embedded hash mismatch: ' + name)
        path = code / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
    remaining = WATCHDOG_SECONDS - (time.monotonic() - start)
    if remaining <= 0:
        raise TimeoutError('deadline exceeded during staging')
    env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', USE_TF='0', USE_FLAX='0')
    command = [sys.executable, '-m', 'src.heldout_kaggle_runner', '--config', str(code / 'config.json'),
               '--output', str(root / 'output'), '--release-test']
    if RESUME_FROM is not None:
        prior = Path(RESUME_FROM)
        if not prior.is_absolute() or '..' in prior.parts or prior == Path('/kaggle/input') or not prior.is_relative_to('/kaggle/input'):
            raise ValueError('resume input must be mounted under /kaggle/input')
        command += ['--resume-from', str(prior)]
    with (root / 'workflow.log').open('x') as log, (root / 'resources.jsonl').open('x') as samples:
        proc = subprocess.Popen(command, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            elapsed = time.monotonic() - start
            if elapsed >= WATCHDOG_SECONDS:
                raise TimeoutError('workflow process-group deadline exceeded')
            sample = {'elapsed_seconds': elapsed, 'free_disk_bytes': shutil.disk_usage(root).free}
            try:
                info = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                       '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3)
                sample['nvidia_smi'] = info.stdout.strip() if info.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired):
                sample['nvidia_smi'] = None
            try:
                sample['host_meminfo'] = Path('/proc/meminfo').read_text()
            except OSError:
                sample['host_meminfo'] = None
            samples.write(json.dumps(sample) + '\n'); samples.flush()
            print(f"Running: {elapsed:.0f}s; free disk {sample['free_disk_bytes']} bytes; see workflow.log", flush=True)
            try:
                proc.wait(timeout=min(5, max(0.01, WATCHDOG_SECONDS - (time.monotonic() - start))))
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise RuntimeError('workflow failed; inspect retained log')
except BaseException:
    (root / 'notebook-traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    if proc is not None:
        # Kill remaining descendants even if their parent exited unexpectedly.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    inventory = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('refusing to archive symlink')
        if path.is_file() and path.name != 'artifact_inventory.json':
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
            inventory[path.relative_to(root).as_posix()] = {'sha256': h.hexdigest(), 'bytes': path.stat().st_size}
    (root / 'artifact_inventory.json').write_text(json.dumps({'files': inventory}, sort_keys=True, indent=2) + '\n')
    print('Preserved directory:', root, flush=True)
    print('Provider output retrieval must retain the complete directory and its inventory.', flush=True)
'''
    notebook = {'cells': [cell('markdown', 'overview', intro), cell('code', 'inputs', settings), cell('code', 'execute', runner)],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    metadata = {'id': owner + '/heldout-' + run_tag, 'title': 'Heldout generation ' + run_tag,
                'code_file': 'heldout.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
                'enable_gpu': True, 'enable_internet': False, 'dataset_sources': list(dataset_sources),
                'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / 'heldout.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return {name: item['sha256'] for name, item in encoded.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--owner', required=True)
    p.add_argument('--run-tag', required=True)
    p.add_argument('--dataset-source', action='append', required=True)
    p.add_argument('--watchdog-seconds', type=int, default=3600)
    p.add_argument('--release-test', action='store_true', help='operator assertion after validation selection is frozen')
    p.add_argument('--resume-from', help='trusted prior generated directory mounted under /kaggle/input')
    a = p.parse_args()
    print(json.dumps(build(a.destination, a.config, owner=a.owner, run_tag=a.run_tag,
                           dataset_sources=a.dataset_source, watchdog_seconds=a.watchdog_seconds,
                           release_test=a.release_test, resume_from=a.resume_from), indent=2))


if __name__ == '__main__':
    main()
