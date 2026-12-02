"""Synthetic-only end-to-end harness for emitted mapper Kaggle notebook cells.

The caller supplies NOTEBOOKS and WORK_ROOT. Never use real data: teacher files
are deliberately fabricated to exercise the real export interface, and therefore
its supplier-declared label is NOT a provenance claim in this harness.
"""
import base64
import builtins
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
work = Path(WORK_ROOT)
work.mkdir(parents=True, exist_ok=True)
harness = work / 'synthetic-mapper-integration'
harness.mkdir(exist_ok=False)
result = {'schema': 'synthetic-mapper-integration-v1', 'scope': 'fabricated CPU software checks; not research results',
          'status': 'running', 'models': {}}

try:
    # Unpack exact embedded source for fixture generation, not a local checkout.
    first = json.loads(NOTEBOOKS['m1'])
    namespace = {}
    exec(''.join(first['cells'][1]['source']), namespace)
    fixture_code = harness / 'fixture-code'
    for name, item in namespace['FILES'].items():
        raw = base64.b64decode(item['data'], validate=True)
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('embedded checksum mismatch')
        path = fixture_code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    sys.path.insert(0, str(fixture_code))
    import torch
    from src import real_teacher_dataset
    from src.reno_teacher import REWARD_WEIGHTS, run_trajectory
    torch.set_num_threads(1)
    rows = [
        {'id': 'synthetic-train', 'text': 'synthetic training cube', 'split': 'train', 'group_id': 'a',
         'noise_seeds': [str(i) for i in range(1, 21)]},
        {'id': 'synthetic-val', 'text': 'synthetic validation ball', 'split': 'validation', 'group_id': 'b',
         'noise_seeds': ['101', '102']},
        {'id': 'synthetic-test', 'text': 'synthetic test cone', 'split': 'test', 'group_id': 'c',
         'noise_seeds': ['103']},
    ]
    manifest = {'schema': 'synthetic-not-research', 'prompts': rows, 'source': {'revision': 'synthetic'}}
    teacher = harness / 'fabricated-teacher'
    (teacher / 'records').mkdir(parents=True)
    raw = json.dumps(manifest).encode()
    (teacher / 'manifest.json').write_bytes(raw)
    prov = {'manifest_raw_sha256': hashlib.sha256(raw).hexdigest(),
            'model_revisions': {'sd_turbo': 'synthetic-only'}, 'settings': {'embedding': 'synthetic-only'}}
    (teacher / 'provenance.json').write_text(json.dumps(prov))
    rewards = {name: (lambda image, prompt: (image ** 2).mean()) for name, _ in REWARD_WEIGHTS}
    for row in rows[:2]:
        for seed in row['noise_seeds']:
            z = torch.full((1, 1, 4, 4), float(seed) / 20)
            trajectory = run_trajectory(z, row['text'], lambda x, prompt: x * .1, lambda x: x, rewards)
            real_teacher_dataset.create_record(teacher / 'records', manifest, (row['id'], seed), trajectory,
                                               torch.ones(1, 2), prov)

    def emitted_run(kind, stage, resume=None, interrupt=False):
        notebook = json.loads(NOTEBOOKS[kind])
        ns = {'WORK_ROOT': str(work)}
        exec(''.join(notebook['cells'][1]['source']), ns)
        # The test cannot mount Kaggle inputs: override only synthetic inputs and tag.
        ns.update(TEACHER_MOUNT=str(teacher), RUN_TAG='synthetic-' + kind + '-' + stage,
                  RESUME_MOUNT=str(resume) if resume else None)
        original_popen = subprocess.Popen
        process = {'training': None, 'sent': False}
        def capture(*args, **kwargs):
            proc = original_popen(*args, **kwargs)
            if 'src.mapper_sweep' in args[0]:
                process['training'] = proc
            return proc
        def print_and_interrupt(*args, **kwargs):
            builtins.print(*args, **kwargs)
            if interrupt and args and str(args[0]).startswith('train epoch=') and not process['sent']:
                proc = process['training']
                # Stop immediately after the first committed batch, rather than
                # relying on pipe scheduling or a platform-specific wall cap.
                os.kill(proc.pid, signal.SIGSTOP)
                try:
                    proc.send_signal(signal.SIGTERM)
                    process['sent'] = True
                finally:
                    os.kill(proc.pid, signal.SIGCONT)
        # Install only during this single-threaded runner invocation. The emitted
        # runner executes verbatim on Kaggle; only its inputs are overridden.
        ns['print'] = print_and_interrupt
        runner = ''.join(notebook['cells'][2]['source'])
        if str(work) != '/kaggle/working':
            runner = runner.replace("Path('/kaggle/working')", 'Path(WORK_ROOT)', 1)
        subprocess.Popen = capture
        try:
            exec(compile(runner, '<emitted-mapper-runner>', 'exec'), ns)
        finally:
            subprocess.Popen = original_popen
        if interrupt and not process['sent']:
            raise AssertionError('training interruption was not delivered')
        return work / ('mapper-synthetic-' + kind + '-' + stage)

    def compare(a, b, path='root'):
        if isinstance(a, torch.Tensor):
            assert isinstance(b, torch.Tensor) and torch.equal(a, b), path
        elif isinstance(a, dict):
            assert a.keys() == b.keys(), path
            for key in a:
                compare(a[key], b[key], path + '.' + str(key))
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, path + '.' + str(i))
        else:
            assert a == b, (path, a, b)

    def validate_inventory(root):
        manifest = json.loads((root / 'inventory.json').read_text())
        assert manifest['schema'] == 'mapper-output-inventory-v1'
        for item in manifest['files']:
            raw = (root / item['path']).read_bytes()
            assert len(raw) == item['bytes'] and hashlib.sha256(raw).hexdigest() == item['sha256']
        return len(manifest['files'])

    for kind in ('m1', 'm2', 'm3'):
        full = emitted_run(kind, 'full')
        partial = emitted_run(kind, 'partial', interrupt=True)
        partial_metrics = json.loads((partial / 'trial/metrics.json').read_text())
        assert partial_metrics['status'] == 'time_cap_reached', partial_metrics['status']
        resumed = emitted_run(kind, 'resumed', resume=partial / 'trial')
        full_metrics = json.loads((full / 'trial/metrics.json').read_text())
        resumed_metrics = json.loads((resumed / 'trial/metrics.json').read_text())
        assert full_metrics['status'] == resumed_metrics['status'] == 'complete'
        for a, b in zip(full_metrics['epochs'], resumed_metrics['epochs']):
            compare({k: v for k, v in a.items() if k != 'elapsed_seconds'},
                    {k: v for k, v in b.items() if k != 'elapsed_seconds'})
        assert len(full_metrics['epochs']) == len(resumed_metrics['epochs']) == 2
        a = torch.load(full / 'trial/last.pt', map_location='cpu', weights_only=True)
        b = torch.load(resumed / 'trial/last.pt', map_location='cpu', weights_only=True)
        for key in ('model', 'optimizer', 'shuffle_rng', 'loss_rng', 'step', 'epoch', 'cursor', 'permutation'):
            compare(a[key], b[key], key)
        for root in (full, resumed):
            assert (root / 'validation-inference.json').is_file()
            assert (root / 'trial/best.pt').is_file()
        counts = [validate_inventory(root) for root in (full, partial, resumed)]
        partial_checkpoint = torch.load(partial / 'trial/last.pt', map_location='cpu', weights_only=True)
        assert 0 < partial_checkpoint['step'] < a['step']
        result['models'][kind] = {'status': 'passed', 'partial_step': partial_checkpoint['step'],
                                  'final_step': a['step'], 'epochs': len(full_metrics['epochs']),
                                  'inventory_file_counts': counts}
        (harness / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    result['status'] = 'passed'
except BaseException:
    result['status'] = 'failed'
    (harness / 'traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    (harness / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('Synthetic-only integration result:', json.dumps(result, sort_keys=True), flush=True)
