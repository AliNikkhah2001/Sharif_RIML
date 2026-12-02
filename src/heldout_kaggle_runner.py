"""Held-out generation and compatibility VQA orchestration; no downloads or submission.

All paths must refer to operator-staged inputs. Invoke only after freezing validation
selection; --release-test is the operator's explicit test-release assertion. VQA
uses the diagnostic's modified evaluator, not verified official equivalence.
The enclosing notebook must impose a process-group and provider-level deadline.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from . import heldout_images as heldout
from . import kaggle_vqa_diagnostic as diagnostic
from . import t2i_blip_vqa_adapter as adapter


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temp, path)


def file_inventory(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('invalid inventory directory')
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError('unsafe inventory entry')
        if path.is_file():
            result[path.relative_to(root).as_posix()] = diagnostic.sha256(path)
    return result


def validate_config(config):
    required = {'dataset', 'export', 'selection', 'inputs', 'vqa_source', 'vqa_checkpoint',
                'bert_dir', 'manifest_sha256', 'selection_sha256', 'inputs_sha256',
                'vqa_checkpoint_sha256', 'bert_sha256', 'package_versions', 'mapper_seed'}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError('invalid execution configuration keys')
    import re
    for name in ('manifest_sha256', 'selection_sha256', 'inputs_sha256', 'vqa_checkpoint_sha256'):
        if not isinstance(config[name], str) or not re.fullmatch('[0-9a-f]{64}', config[name]):
            raise ValueError('invalid digest: ' + name)
    if not isinstance(config['bert_sha256'], dict) or not config['bert_sha256'] or 'vocab.txt' not in config['bert_sha256']:
        raise ValueError('tokenizer inventory required')
    required_packages = {'torch', 'torchvision', 'diffusers', 'transformers', 'safetensors', 'Pillow',
                         'memsave-torch', 'spacy', 'en-core-web-sm', 'timm', 'ruamel.yaml', 'numpy'}
    if (not isinstance(config['package_versions'], dict) or
        not required_packages.issubset(config['package_versions']) or any(
            not isinstance(k, str) or not isinstance(v, str) or not k or not v
            for k, v in config['package_versions'].items())):
        raise ValueError('exact package versions required for generator and evaluator')
    if type(config['mapper_seed']) is not int or not 0 <= config['mapper_seed'] < 2**63:
        raise ValueError('invalid mapper seed')
    for key in ('dataset', 'export', 'selection', 'inputs', 'vqa_source', 'vqa_checkpoint', 'bert_dir'):
        if not isinstance(config[key], str) or not Path(config[key]).is_absolute():
            raise ValueError('absolute staged path required: ' + key)
    return config


def verify_inputs(config):
    validate_config(config)
    files = {'manifest_sha256': Path(config['dataset']) / 'manifest.json',
             'selection_sha256': Path(config['selection']), 'inputs_sha256': Path(config['inputs']),
             'vqa_checkpoint_sha256': Path(config['vqa_checkpoint'])}
    for key, path in files.items():
        if path.is_symlink() or not path.is_file() or diagnostic.sha256(path) != config[key]:
            raise ValueError('input identity mismatch: ' + key)
    if file_inventory(config['bert_dir']) != config['bert_sha256']:
        raise ValueError('tokenizer identity mismatch')
    if os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '0') not in ('0', ''):
        raise ValueError('unsafe torch-load override')
    versions = {}
    for name, expected in config['package_versions'].items():
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError('missing required package: ' + name) from exc
        if versions[name] != expected:
            raise ValueError('package version mismatch: ' + name)
    source = diagnostic.verify_checkout(config['vqa_source'])
    if 'vit_grad_ckpt: False' not in (Path(config['vqa_source']) / 'BLIPvqa_eval/configs/vqa.yaml').read_text():
        raise ValueError('compatibility shim requires disabled gradient checkpointing')
    return {'source': source, 'environment': diagnostic.observed_environment(), 'verified_versions': versions,
            'bert_sha256': config['bert_sha256'], 'vqa_checkpoint_sha256': config['vqa_checkpoint_sha256']}


def run(config, output, *, release_test, invoke=None, resume_from=None):
    if release_test is not True:
        raise PermissionError('explicit --release-test required')
    identity = verify_inputs(config)
    out = Path(output)
    if not out.is_absolute():
        raise ValueError('output must be absolute')
    out.mkdir(parents=True, exist_ok=False)
    state = {'schema': 'heldout-kaggle-orchestration-v1', 'status': 'started', 'identity': identity,
             'config': config, 'runs': [], 'limitations': [
                 'Modified compatibility evaluator; official numerical equivalence unverified.',
                 'Hashes and package versions do not prove authenticity, semantic split independence or execution.',
                 'External provider timeout and quota monitoring are required; hard termination may lose output.',
                 'Teacher optimization latency is unavailable; generation time excludes it.']}
    path = out / 'orchestration.json'
    write_json(path, state)
    started = time.monotonic()
    try:
        print('Starting held-out generation', flush=True)
        kwargs = {'release_test': True, 'mapper_seed': config['mapper_seed'], 'vqa_source': config['vqa_source'],
                  'execution_identity': {'config': config, 'verified_versions': identity['verified_versions']}}
        if resume_from is not None:
            kwargs['resume_from'] = resume_from
        heldout.run(config['dataset'], config['export'], config['selection'], config['inputs'], out / 'generated', **kwargs)
        source = Path(config['vqa_source'])
        work = out / 'evaluator-copy'
        shutil.copytree(source / 'BLIPvqa_eval', work, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        state['compatibility_patch'] = diagnostic._adapt_source(work, Path(config['vqa_checkpoint']), Path(config['bert_dir']))
        state['status'] = 'evaluating'
        write_json(path, state)
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0', USE_FLAX='0',
                   TORCH_FORCE_WEIGHTS_ONLY_LOAD='1', PYTHONDONTWRITEBYTECODE='1')
        env.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', None)
        vqa_dir = out / 'generated' / 'vqa'
        dirs = sorted(p for p in vqa_dir.iterdir() if p.is_dir())
        summary = json.loads((out / 'generated' / 'generation.json').read_text())
        records = summary['records']
        pairs = {(r['prompt_id'], r['seed']) for r in records}
        actual = [(r['prompt_id'], r['seed'], r['method']) for r in records]
        complete = {(prompt, seed, method) for prompt, seed in pairs for method in heldout.METHODS}
        if not pairs or len(actual) != len(set(actual)) or set(actual) != complete:
            raise ValueError('incomplete or duplicate matched method matrix')
        expected = {f"{r['category']}-{r['method']}" for r in records}
        if not dirs or {p.name for p in dirs} != expected:
            raise ValueError('incomplete staged VQA run set')
        for index, run_dir in enumerate(dirs, 1):
            print(f'VQA run {index}/{len(dirs)}: {run_dir.name}', flush=True)
            entry = {'run': run_dir.name, 'status': 'started'}
            state['runs'].append(entry)
            write_json(path, state)
            log_path = out / ('vqa-' + run_dir.name + '.log')
            t = time.monotonic()
            command = [sys.executable, 'BLIP_vqa.py', '--out_dir', str(run_dir), '--np_num', '8']
            with log_path.open('x') as log:
                if invoke is None:
                    code = subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                else:
                    code = invoke(command, work, env, log)
            entry.update(exit_code=code, evaluator_seconds=time.monotonic() - t)
            if code != 0:
                raise RuntimeError('evaluator failed: ' + run_dir.name)
            checkpoint_lines = [line.strip() for line in log_path.read_text(errors='replace').splitlines()
                                if 'CHECKPOINT_MISSING_KEYS:' in line]
            entry['checkpoint_load_reports'] = checkpoint_lines
            expected_report = 'CHECKPOINT_MISSING_KEYS: [] UNEXPECTED_KEYS: []'
            if len(checkpoint_lines) != 8 or any(line != expected_report for line in checkpoint_lines):
                raise ValueError('unexpected checkpoint load reports: ' + run_dir.name)
            audited = adapter.read_run(run_dir, np_num=8)
            write_json(run_dir / 'audited_results.json', audited)
            entry['status'] = 'audited'
            write_json(path, state)
        verify_inputs(config)
        state['status'] = 'completed_output_audited_compatibility_equivalence_unverified'
    except BaseException as exc:
        state['status'] = 'failed'
        state['error_type'] = type(exc).__name__
        state['error'] = str(exc)
        raise
    finally:
        state['elapsed_seconds'] = time.monotonic() - started
        write_json(path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--release-test', action='store_true')
    parser.add_argument('--resume-from', help='trusted previous generated directory; output must be new')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    run(config, args.output, release_test=args.release_test, resume_from=args.resume_from)


if __name__ == '__main__':
    main()
