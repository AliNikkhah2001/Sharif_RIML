"""Embedded offline runtime for research notebooks; no remote submission."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def make_fixture(root):
    import torch
    from safetensors.torch import save_file
    from . import mapper_sweep
    root.mkdir()
    rows = [dict(id='a', text='red cube', split='train', group_id='a', noise_seeds=['1', '2']),
            dict(id='b', text='blue tree', split='validation', group_id='b', noise_seeds=['3', '4']),
            dict(id='c', text='green hill', split='validation', group_id='c', noise_seeds=['5'])]
    files = {}
    for split, n in [('train', 2), ('validation', 3)]:
        g = torch.Generator().manual_seed(19 if split == 'train' else 20)
        z = torch.randn(n, 2, 8, 8, generator=g)
        save_file({'initial_latent': z, 'optimized_latent': z + .1, 'prompt_embedding': torch.ones(n, 3)}, str(root / f'{split}.safetensors'))
        files[split] = sha(root / f'{split}.safetensors')
    write(root / 'manifest.json', {'schema': 'mapper-synthetic-fixture-v1', 'prompts': rows, 'files': files})
    side = root.parent / 'synthetic-sidecar'; side.mkdir()
    _, provenance = mapper_sweep.load_fixture(root)
    hashes = {}
    for split, n in [('train', 2), ('validation', 3)]:
        g = torch.Generator().manual_seed(30 if split == 'train' else 31)
        save_file({'tokens': torch.randn(n, 4, 6, generator=g), 'mask': torch.ones(n, 4, dtype=torch.bool)}, str(side / f'{split}.safetensors'))
        hashes[split] = sha(side / f'{split}.safetensors')
    write(side / 'manifest.json', {'schema': 'mapper-token-sidecar-v1', 'mode': 'synthetic-fixture', 'provenance': provenance, 'files': hashes})
    return root, side


def smoke_config(path, config):
    # Explicitly distinct tiny software-only config; never used for real data.
    if path == 1:
        config['base_model'].update(channels=2, text_dim=3, width=4)
        config.update(token_dim=6, heads=2, epochs=1, wall_seconds_cap=120)
        config['training']['batch_size'] = 2
    elif path == 2:
        for t in config['trials']:
            t.update(channels=2, text_dim=3, width=4, batch_size=2, epochs=1, wall_seconds_cap=120)
    elif path == 3:
        for t in config['trials']:
            t.update(channels=2, text_dim=3, width=4, batch_size=2, epochs=1, wall_seconds_cap=120)
    elif path == 4:
        config['model'].update(channels=2, text_dim=3, width=4)
        config['training']['batch_size'] = 2
        config.update(epochs=1, wall_seconds_cap=120)
    elif path == 5:
        for t in config['trials']:
            t.update(width=4, batch_size=2, epochs=1)
            if t['kind'] in ('m2', 'm3'):
                t.update(latent_dim=2, diffusion_steps=4, sample_steps=2)
    return config


def command(settings, code, root):
    path, action, mode = settings['path'], settings['action'], settings['mode']
    device = settings['device']
    export, side = Path(settings['export_mount']), Path(settings['sidecar_mount'])
    if mode == 'synthetic':
        if action != 'trial' or device != 'cpu':
            raise ValueError('synthetic is a CPU-only trial software check')
        export, side = make_fixture(root / 'synthetic-export')
    if action == 'export':
        if mode != 'real': raise ValueError('export requires real teacher records')
        return ['src.export_teacher_mapper', '--dataset', settings['teacher_mount'], '--output', str(root / 'export')]
    if action == 'sidecar':
        if mode != 'real' or path != 1: raise ValueError('sidecar preparation requires real Path 1')
        return ['src.token_sidecar_runner', '--export', str(export), '--model-root', settings['snapshot_mount'], '--output', str(root / 'sidecar'), '--device', device]
    if action != 'trial': raise ValueError('unknown action')
    if settings['resume_mount'] and path not in (2, 3, 5):
        raise ValueError('resume is supported for Path 2, 3 and 5 trials')
    cfg = json.loads((code / 'configs' / {1:'path1_semantic_routing.json',2:'path2_sweep.json',3:'path3_sweep.json',4:'path4_geometry.json',5:'path5_sweep.json'}[path]).read_text())
    if mode == 'synthetic': cfg = smoke_config(path, cfg)
    cfgpath = root / 'effective-config.json'; write(cfgpath, cfg)
    trial = settings['trial']
    if path == 3 and mode == 'real' and trial == 0: raise ValueError('Path 3 trial 0 is synthetic only')
    if path in (2, 3, 5) and not 0 <= trial < len(cfg['trials']): raise ValueError('invalid trial')
    out = str(root / 'trial')
    if path == 1:
        if trial not in (0, 1, 2, 3): raise ValueError('Path 1 trial must be 0,1,2 or 3 (no-prompt)')
        from . import token_routing, mapper_sweep
        data, provenance = token_routing.load_sidecar(export, side, mode='synthetic-fixture' if mode == 'synthetic' else 'real')
        actual = (data['train'][0].shape[1], data['train'][1].shape[1], data['train'][3].shape[2])
        expected = (cfg['base_model']['channels'], cfg['base_model']['text_dim'], cfg['token_dim'])
        if actual != expected: raise ValueError(f'Path 1 dimensions {actual} do not match declared {expected}')
        matrix = token_routing.stage_a_matrix(cfg['base_model'], cfg['training'], epochs=cfg['epochs'], eval_seed=cfg['eval_seed'], sample_steps=cfg['sample_steps'], wall_seconds_cap=cfg['wall_seconds_cap'], token_dim=cfg['token_dim'], heads=cfg['heads'])
        matrix['dimension_source'] = {'kind': 'verified_export_and_sidecar', 'provenance': provenance}
        if trial == 3:
            first = matrix['trials'][0]
            matrix['trials'] = [{**first, 'model': {**first['model'], 'no_prompt': True}}]
        matrixfile = root / 'path1-matrix.json'; write(matrixfile, matrix)
        base = ['src.mapper_sweep' if trial == 3 else 'src.token_routing', '--mode', 'synthetic-fixture' if mode == 'synthetic' else 'real', '--data', str(export)]
        if trial != 3: base += ['--sidecar', str(side)]
        return base + ['--config', str(matrixfile), '--trial', str(0 if trial == 3 else trial), '--output', out, '--device', device] + (['--tensorboard', 'off'] if trial == 3 else [])
    if path == 4:
        options = [('baseline', None), ('radial', .1), ('radial', 1.)]
        if trial not in range(len(options)): raise ValueError('Path 4 trial must be 0,1,2')
        branch, weight = options[trial]
        args = ['src.path4_geometry', '--mode', 'synthetic-fixture' if mode == 'synthetic' else 'real', '--data', str(export), '--config', str(cfgpath), '--branch', branch, '--output', out, '--device', device]
        return args + (['--radial-weight', str(weight)] if weight is not None else [])
    args = [f'src.path{path}_' + {2:'experiment',3:'refinement',5:'experiment'}[path]]
    if path != 5: args += ['--mode', 'synthetic-fixture' if mode == 'synthetic' else 'real']
    args += ['--data', str(export), '--config', str(cfgpath), '--trial', str(trial), '--output', out, '--device', device]
    if path == 5 and mode == 'synthetic': args += ['--fixture']
    if path == 4:
        if settings['resume_mount']:
            args += ['--resume']
    elif settings['resume_mount']:
        args += ['--resume', settings['resume_mount']]
    return args


def run(settings, code, root):
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); status = 'failed'; process = None
    try:
        import torch
        versions = {}
        for name in ('torch', 'numpy', 'safetensors', 'transformers', 'tokenizers'):
            try: versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: versions[name] = None
        env = {'python': sys.version, 'platform': platform.platform(), 'packages': versions, 'cuda_runtime': torch.version.cuda,
               'cuda_available': torch.cuda.is_available(), 'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
               'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
               'code_revision_at_build': settings['revision'], 'settings': settings, 'external_gpu_peak': 'not measured',
               'embedded_file_sha256': {p.relative_to(code).as_posix(): sha(p) for folder in ('src', 'configs')
                                        for p in sorted((code / folder).glob('*')) if p.is_file()}}
        write(root / 'environment.json', env)
        if settings['device'] == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        args = command(settings, code, root)
        write(root / 'command.json', {'argv': [sys.executable, '-m', *args]})
        print('Starting:', ' '.join(args), flush=True)
        child_env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE='1')
        with (root / 'workflow.log').open('w') as log:
            process = subprocess.Popen([sys.executable, '-m', *args], cwd=code, env=child_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            previous = None
            while process.poll() is None:
                metric = root / 'trial' / 'metrics.json'
                if metric.exists():
                    current = metric.read_text()
                    if current != previous:
                        try:
                            obj = json.loads(current)
                            print('Progress:', obj.get('status'), 'epochs:', len(obj.get('epochs', [])), flush=True)
                            previous = current
                        except json.JSONDecodeError: pass
                if time.monotonic() - started > settings['watchdog_seconds']:
                    os.killpg(process.pid, signal.SIGTERM)
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: os.killpg(process.pid, signal.SIGKILL); process.wait()
                    raise TimeoutError('process watchdog exceeded; incomplete output')
                time.sleep(1)
        if process.returncode: raise RuntimeError('child failed; inspect workflow.log')
        metric = root / 'trial' / 'metrics.json'
        if metric.exists() and json.loads(metric.read_text()).get('status') != 'complete': raise RuntimeError('trial did not complete; inspect metrics.json')
        status = 'complete'
    except BaseException:
        (root / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        write(root / 'workflow-status.json', {'status': status, 'elapsed_seconds': time.monotonic()-started, 'synthetic_not_research': settings['mode'] == 'synthetic', 'provider_persistence': 'not guaranteed'})
        entries = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'checksums.json'}
        write(root / 'checksums.json', entries)
        archive = shutil.make_archive(str(root), 'zip', root_dir=root.parent, base_dir=root.name)
        print('Output archive:', archive, 'sha256:', sha(Path(archive)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--settings', required=True); parser.add_argument('--code', required=True); parser.add_argument('--output', required=True)
    a = parser.parse_args()
    run(json.loads(Path(a.settings).read_text()), Path(a.code), Path(a.output))

if __name__ == '__main__': main()
