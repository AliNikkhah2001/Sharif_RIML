"""Build an unsubmitted Kaggle notebook for one deterministic teacher shard.

The manifest is mandatory and must be supplied by the split custodian; no draft
candidate is selected by default. A prior shard can be restored from an explicit
Kaggle dataset or kernel output mount containing its ``dataset/`` directory.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('real_teacher_dataset.py', 'teacher_dataset.py', 't2i_prompt_manifest.py', 't2i_approved_bounded.py',
           'reno_kaggle_bundle.py', 'reno_kaggle_diagnostic.py', 'reno_local_constructors.py',
           'reno_loader_preflight.py', 'reno_pilot.py', 'reno_teacher.py', 'reno_upstream_adapter.py',
           'sequential_reward_grad.py', 'stage_reno_inputs.py', 'teacher_timing.py')


def cell(kind, text, name):
    item = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code':
        item.update(execution_count=None, outputs=[])
    return item



def teacher_run_cell_source():
    """Notebook run cell: tee logs + poll status.json (keeps embedded .py hashes stable)."""
    return r'''import base64, hashlib, json, os, shutil, signal, subprocess, sys, tempfile, threading, time, traceback
from pathlib import Path
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None
root = Path('/kaggle/working') / f'teacher-{RUN_TAG}-shard-{SHARD_INDEX}-of-{SHARD_COUNT}'
root.mkdir(exist_ok=True)
code = root / 'code'; code.mkdir(exist_ok=True)
staging = Path(tempfile.mkdtemp(prefix='teacher-inputs-'))
start = time.monotonic()

def watched(cmd, timeout, *, log_path=None, status_path=None, progress_total=None, **kwargs):
    """Run subprocess; tee stdio to notebook + optional log; poll status.json for tqdm."""
    log_fh = open(log_path, 'a', buffering=1) if log_path else None
    process = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, **kwargs)
    stop = threading.Event()
    bar = None
    if status_path is not None and tqdm is not None:
        bar = tqdm(total=progress_total, desc='teacher-pairs', unit='pair', dynamic_ncols=True, mininterval=1.0)
        bar.set_postfix_str('starting')

    def pump_stdio():
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_fh is not None:
                log_fh.write(line)
                log_fh.flush()

    def poll_status():
        last_present = None
        while not stop.wait(5.0):
            try:
                report = json.loads(Path(status_path).read_text())
            except Exception:
                continue
            present = report.get('present')
            missing = report.get('missing')
            phase = report.get('phase')
            current = report.get('current') or {}
            point = report.get('current_point')
            elapsed = report.get('elapsed_seconds')
            msg = f"phase={phase} present={present} missing={missing} point={point} elapsed={elapsed}"
            if current:
                msg += f" current={current.get('prompt_id')}"
            print(f'[progress] {msg}', flush=True)
            if bar is not None and isinstance(present, int):
                if progress_total is None and isinstance(missing, int):
                    bar.total = present + missing
                if last_present is None:
                    bar.n = present
                    bar.refresh()
                elif present > last_present:
                    bar.update(present - last_present)
                last_present = present
                bar.set_postfix_str(f"missing={missing} point={point}")

    reader = threading.Thread(target=pump_stdio, name='tee-stdio', daemon=True)
    reader.start()
    poller = None
    if status_path is not None:
        poller = threading.Thread(target=poll_status, name='status-poll', daemon=True)
        poller.start()
    try:
        status = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise TimeoutError('process watchdog expired')
    finally:
        stop.set()
        reader.join(timeout=30)
        if poller is not None:
            poller.join(timeout=5)
        if bar is not None:
            bar.close()
        if log_fh is not None:
            log_fh.close()
    if status:
        raise RuntimeError(f'process failed with status {status}')

try:
    for name, item in FILES.items():
        data = base64.b64decode(item['data'], validate=True)
        if hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError('embedded digest mismatch: ' + name)
        (code / name).write_bytes(data)
    sys.path.insert(0, str(code))
    from real_teacher_dataset import restore_shard
    if RESUME_MOUNT:
        restored = restore_shard(RESUME_MOUNT, root / 'dataset', code / 'manifest.json',
                                 shard_index=SHARD_INDEX, shard_count=SHARD_COUNT, splits=SPLITS)
        print('Restored records:', restored, flush=True)
    remaining = WALL_SECONDS - (time.monotonic() - start)
    if remaining <= 0:
        raise TimeoutError('deadline expired before input staging')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    # Isolate staging and setup in a subprocess so the watchdog can stop a stuck download.
    prepare_script = """import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import stage_reno_inputs as stager
from reno_kaggle_bundle import prepare
from t2i_prompt_manifest import REPOSITORY, REVISION
code, staging, root = map(Path, sys.argv[1:])
plan = json.loads((code / 'plan.json').read_text())
stager.stage(staging, plan)
stager.create_manifest(staging, plan)
prepare(staging, root / 'setup', install=True)
stager.checkout(staging / 't2i-compbench', REPOSITORY + '.git', REVISION)
"""
    print('Staging inputs / model prep...', flush=True)
    watched([sys.executable, '-c', prepare_script, str(code), str(staging), str(root)],
            timeout=remaining, env=env, log_path=str(root / 'setup.log'))
    remaining = WALL_SECONDS - (time.monotonic() - start)
    if remaining <= 0:
        raise TimeoutError('deadline expired before generation')
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0', USE_FLAX='0')
    cmd = [sys.executable, str(code / 'real_teacher_dataset.py'), '--manifest', str(code / 'manifest.json'),
           '--source', str(staging / 't2i-compbench'), '--inputs', str(root / 'setup/runtime-manifest.json'),
           '--output', str(root / 'dataset'), '--mode', MODE, '--split-design', SPLIT_DESIGN, '--wall-seconds', str(remaining),
           '--shard-index', str(SHARD_INDEX), '--shard-count', str(SHARD_COUNT), '--splits', *SPLITS]
    if CAPTURE_TIMING:
        cmd.append('--capture-timing')
    status_file = root / 'dataset' / 'status.json'
    progress_total = None
    if status_file.exists():
        try:
            snap = json.loads(status_file.read_text())
            if isinstance(snap.get('present'), int) and isinstance(snap.get('missing'), int):
                progress_total = snap['present'] + snap['missing']
                print(f"Generation start: present={snap['present']} missing={snap['missing']} wall={remaining:.0f}s", flush=True)
        except Exception as exc:
            print('status preview failed:', exc, flush=True)
    # Allow teardown after the cooperative deadline; the watchdog is still
    # needed for blocked CUDA calls and can forcibly kill the subprocess.
    watched(cmd, timeout=remaining + 60, env=env, log_path=str(root / 'generation.log'),
            status_path=str(status_file), progress_total=progress_total)
except BaseException:
    (root / 'notebook-traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    shutil.rmtree(staging, ignore_errors=True)
    output = shutil.make_archive(str(root), 'zip', root_dir=root.parent, base_dir=root.name)
    print('Preserved output:', output, flush=True)
'''


def build(destination, manifest, plan, *, mode='joint', splits=('train', 'validation'), wall_seconds=3300,
          shard_index=0, shard_count=1, kernel_owner='alinikkhah2001', run_tag='run1', resume_mount=None,
          dataset_sources=(), kernel_sources=(), split_design='full-source', capture_timing=True):
    if type(capture_timing) is not bool:
        raise ValueError('capture_timing must be boolean')
    if mode not in ('joint', 'sequential') or not splits or len(set(splits)) != len(splits) or any(s not in ('train', 'validation', 'test') for s in splits):
        raise ValueError('invalid mode or splits')
    if type(shard_count) is not int or not 1 <= shard_count <= 4096 or type(shard_index) is not int or not 0 <= shard_index < shard_count:
        raise ValueError('invalid shard index/count')
    if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
        raise ValueError('wall_seconds must be positive and finite')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', kernel_owner) or not re.fullmatch(r'[a-z0-9-]{1,20}', run_tag):
        raise ValueError('invalid Kaggle owner or run tag')
    sources = [*dataset_sources, *kernel_sources]
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', s) for s in sources):
        raise ValueError('Kaggle source must be owner/slug')
    if resume_mount is not None:
        mount = Path(resume_mount)
        if not mount.is_absolute() or not mount.is_relative_to('/kaggle/input') or '..' in mount.parts:
            raise ValueError('resume mount must be an absolute path under /kaggle/input')
        if len(sources) != 1:
            raise ValueError('resume requires exactly one dataset or kernel source')
    elif sources:
        raise ValueError('attachment sources require --resume-mount')
    try:
        from . import teacher_dataset as td
        from .t2i_approved_bounded import SCHEMA as BOUNDED_SCHEMA, require_approved_bytes
    except ImportError:
        import teacher_dataset as td
        from t2i_approved_bounded import SCHEMA as BOUNDED_SCHEMA, require_approved_bytes
    manifest_raw = Path(manifest).read_bytes()
    manifest_data = td._parse(manifest_raw)
    if split_design not in ('full-source', 'approved-automated-bounded', 'exploratory-scale'):
        raise ValueError('unsupported split design')
    if split_design == 'approved-automated-bounded':
        require_approved_bytes(manifest_raw)
        if manifest_data.get('schema') != BOUNDED_SCHEMA:
            raise ValueError('unexpected bounded schema')
    elif split_design == 'exploratory-scale':
        if manifest_data.get('schema') != 't2i-exploratory-scale-v1':
            raise ValueError('exploratory-scale requires t2i-exploratory-scale-v1 schema')
    elif manifest_data.get('schema') == BOUNDED_SCHEMA:
        raise ValueError('approved bounded manifest requires explicit split design')
    if manifest_data.get('status') == 'DRAFT_REQUIRES_INDEPENDENT_SEMANTIC_REVIEW':
        raise ValueError('draft split is not a production manifest; await the corrected split')
    try:
        from .real_teacher_dataset import validate_partition
    except ImportError:
        from real_teacher_dataset import validate_partition
    validate_partition(manifest_data, splits, shard_count)
    files = {name: (ROOT / 'src' / name).read_bytes() for name in MODULES}
    files['manifest.json'] = manifest_raw
    if hashlib.sha256(files['manifest.json']).hexdigest() == '8e84cbc3dd6f8ebd440da00aa5326bbee1254d99165e4925964c5308ec469ade':
        raise ValueError('known failed candidate v2 is not a production split')
    files['plan.json'] = Path(plan).read_bytes()
    embedded = {name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
                for name, raw in files.items()}
    setup = 'FILES = ' + repr(embedded) + '\n'
    setup += 'MODE = ' + repr(mode) + '\nSPLIT_DESIGN = ' + repr(split_design) + '\nSPLITS = ' + repr(list(splits)) + '\nWALL_SECONDS = ' + repr(wall_seconds) + '\n'
    setup += 'CAPTURE_TIMING = ' + repr(capture_timing) + '\n'
    setup += 'SHARD_INDEX = ' + repr(shard_index) + '\nSHARD_COUNT = ' + repr(shard_count) + '\nRUN_TAG = ' + repr(run_tag) + '\nRESUME_MOUNT = ' + repr(resume_mount) + '\n'
    overview = '''# Exploratory ReNO teacher shard

The supplied manifest is not certified by this notebook: full-source hash checks
are not semantic review or protected test custody. Do not use a known failed
candidate as a production split. Test is excluded unless explicitly selected.
Model constructors and numerical equivalence are unverified. A watchdog covers
staging and generation, but provider hard termination can still prevent output
archiving. Restored output is rechecked; interrupted trajectories restart.
The approved automated bounded design is not exhaustive semantic review or a
sealed holdout. Public prompts and prior test text were exposed; unselected-row
semantic bridges and selection bias remain. The embedding audit is not rerun.
Timing-enabled runs are a new provenance identity; strict source and settings
checks prevent mixing them with legacy shards or resuming old embedded code.
Existing notebooks remain unchanged; resume those using their original code.
Timing excludes input preparation, model loading and artifact writes; first
trajectory means first in this process, not verified physical GPU coldness.
'''
    # Progress must live in this runner (not embedded teacher .py): changing
    # embedded sources alters provenance.source_sha256 and breaks resume.
    runner = teacher_run_cell_source()
    notebook = {'cells': [cell('markdown', overview, 'overview'), cell('code', setup, 'embedded'), cell('code', runner, 'run')],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'real_teacher.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    metadata = {'id': f'{kernel_owner}/reno-teacher-{run_tag}-{shard_index}-of-{shard_count}',
                'title': f'Reno Teacher {run_tag} {shard_index} of {shard_count}',
                'code_file': 'real_teacher.ipynb', 'language': 'python', 'kernel_type': 'notebook',
                'is_private': True, 'enable_gpu': True, 'enable_internet': True,
                'dataset_sources': list(dataset_sources), 'competition_sources': [],
                'kernel_sources': list(kernel_sources), 'model_sources': []}
    (dest / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return {name: item['sha256'] for name, item in embedded.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True, help='custodian-provided manifest; no draft default')
    parser.add_argument('--plan', type=Path, default=ROOT / 'data/raw/reno-staging/provenance.json')
    parser.add_argument('--split-design', choices=('full-source', 'approved-automated-bounded', 'exploratory-scale'), default='full-source')
    parser.add_argument('--mode', choices=('joint', 'sequential'), default='joint')
    parser.add_argument('--no-capture-timing', action='store_true', help='disable new pair timing for a fresh untimed run')
    parser.add_argument('--splits', nargs='+', choices=('train', 'validation', 'test'), default=['train', 'validation'])
    parser.add_argument('--wall-seconds', type=float, default=3300)
    parser.add_argument('--shard-index', type=int, required=True)
    parser.add_argument('--shard-count', type=int, required=True)
    parser.add_argument('--kernel-owner', required=True)
    parser.add_argument('--run-tag', required=True, help='unique version label; use a new label for resume')
    parser.add_argument('--resume-mount', help='exact mounted prior dataset directory under /kaggle/input')
    parser.add_argument('--dataset-source', action='append', default=[])
    parser.add_argument('--kernel-source', action='append', default=[])
    args = parser.parse_args()
    print(json.dumps(build(args.destination, args.manifest, args.plan, mode=args.mode, splits=tuple(args.splits),
                           wall_seconds=args.wall_seconds, shard_index=args.shard_index, shard_count=args.shard_count,
                           kernel_owner=args.kernel_owner, run_tag=args.run_tag, resume_mount=args.resume_mount,
                           dataset_sources=args.dataset_source, kernel_sources=args.kernel_source,
                           split_design=args.split_design, capture_timing=not args.no_capture_timing), indent=2))


if __name__ == '__main__':
    main()
