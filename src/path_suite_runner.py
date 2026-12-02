"""Run a full research-path trial suite on one Kaggle session.

Trains every configured trial (skipping ones already complete under --resume-root),
writes checkpoints/metrics, runs latent validation already inside each trainer,
emits matplotlib plots and a suite_report.json. No invented metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def trial_complete(trial_dir: Path) -> bool:
    metrics = trial_dir / 'trial' / 'metrics.json'
    if not metrics.exists():
        # path5 writes metrics under trial/; also accept path5_results
        alt = trial_dir / 'trial' / 'path5_results.json'
        if not alt.exists():
            return False
        data = json.loads(alt.read_text())
        return bool(data.get('checkpoint_sha256') or data.get('validation'))
    data = json.loads(metrics.read_text())
    return data.get('status') == 'complete'


def path4_trial_count() -> int:
    return 3  # baseline, radial@0.1, radial@1.0 in research_kaggle_runtime


def configured_trials(code: Path, path: int) -> int:
    if path == 4:
        return path4_trial_count()
    if path == 1:
        return 4  # 0,1,2 routing + 3 no-prompt
    cfg_name = {
        2: 'path2_sweep.json',
        3: 'path3_sweep.json',
        5: 'path5_sweep.json',
    }[path]
    cfg = json.loads((code / 'configs' / cfg_name).read_text())
    return len(cfg['trials'])


def build_settings(base: dict, trial: int) -> dict:
    out = dict(base)
    out['trial'] = trial
    out['action'] = 'trial'
    return out


def extract_score(trial_dir: Path) -> dict:
    """Pull a few real scalars for the suite report; never invent."""
    info = {'trial_dir': str(trial_dir)}
    metrics = trial_dir / 'trial' / 'metrics.json'
    results = trial_dir / 'trial' / 'path5_results.json'
    validation = trial_dir / 'trial' / 'validation.json'
    if metrics.exists():
        m = json.loads(metrics.read_text())
        info['status'] = m.get('status')
        if 'best_validation_mse' in m:
            info['best_validation_mse'] = m['best_validation_mse']
        elif m.get('epochs'):
            best = None
            for e in m['epochs']:
                v = (e.get('validation') or {}).get('mse_record_mean')
                if isinstance(v, (int, float)) and (best is None or v < best):
                    best = v
            if best is not None:
                info['best_validation_mse'] = best
        info['elapsed_seconds'] = m.get('elapsed_seconds') or m.get('elapsed_seconds_training')
    if results.exists():
        r = json.loads(results.read_text())
        info['path5_training_seconds'] = r.get('training_seconds')
        info['path5_checkpoint_sha256'] = r.get('checkpoint_sha256')
        val = r.get('validation')
        if isinstance(val, list) and val:
            mse = (val[0].get('metrics') or {}).get('mse') or {}
            if 'group_mean' in mse:
                info['path5_val_mse_group_mean'] = mse['group_mean']
            idm = (val[0].get('metrics') or {}).get('identity_mse') or {}
            if 'group_mean' in idm:
                info['path5_identity_mse_group_mean'] = idm['group_mean']
    if validation.exists():
        info['has_validation_json'] = True
        info['validation_sha256'] = sha256(validation)
    for name in ('best.pt', 'last.pt', 'path5_model.pt'):
        p = trial_dir / 'trial' / name
        if p.exists():
            info[f'{name}_sha256'] = sha256(p)
    return info


def plot_suite(report: dict, plots: Path) -> list[str]:
    plots.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        write(plots / 'plot_error.json', {'error': str(exc)})
        return written

    trials = report.get('trials') or []
    xs, ys, labels = [], [], []
    for t in trials:
        score = t.get('score') or {}
        mse = score.get('best_validation_mse')
        if mse is None:
            mse = score.get('path5_val_mse_group_mean')
        if isinstance(mse, (int, float)):
            xs.append(t['trial'])
            ys.append(mse)
            labels.append(str(t['trial']))
    if xs:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(xs, ys, marker='o')
        ax.set_xlabel('trial index')
        ax.set_ylabel('validation latent MSE (recorded)')
        ax.set_title(f"Path {report.get('path')} suite validation MSE")
        ax.grid(True, alpha=0.3)
        out = plots / 'validation_mse_by_trial.png'
        fig.tight_layout()
        fig.savefig(out, dpi=140)
        plt.close(fig)
        written.append(str(out))

    # Per-trial epoch curves when present
    for t in trials:
        metrics_path = Path(t.get('score', {}).get('trial_dir', '')) / 'trial' / 'metrics.json'
        if not metrics_path.exists():
            continue
        m = json.loads(metrics_path.read_text())
        epochs = m.get('epochs') or []
        curve = []
        for e in epochs:
            v = (e.get('validation') or {}).get('mse_record_mean')
            if isinstance(v, (int, float)):
                curve.append((e.get('epoch'), v))
        if len(curve) < 2:
            continue
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot([c[0] for c in curve], [c[1] for c in curve], marker='.')
        ax.set_title(f"Path {report.get('path')} trial {t['trial']} val MSE")
        ax.set_xlabel('epoch')
        ax.set_ylabel('mse_record_mean')
        ax.grid(True, alpha=0.3)
        out = plots / f"trial_{t['trial']}_val_curve.png"
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        plt.close(fig)
        written.append(str(out))
    return written


def run_one(code: Path, settings: dict, out_root: Path) -> Path:
    # research_kaggle_runtime requires output mkdir(exist_ok=False) — do not pre-create it.
    if out_root.exists():
        shutil.rmtree(out_root)
    settings_file = code / f"settings-path{settings['path']}-trial{settings['trial']}.json"
    write(settings_file, settings)
    env = dict(
        os.environ,
        PYTHONPATH=str(code),
        PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',
        HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
    )
    cmd = [
        sys.executable, '-m', 'src.research_kaggle_runtime',
        '--settings', str(settings_file),
        '--code', str(code),
        '--output', str(out_root),
    ]
    proc = subprocess.run(cmd, cwd=str(code), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stdout or '')[-2000:] + '\n' + (proc.stderr or '')[-2000:]
        fail = out_root / 'failure.txt' if out_root.exists() else None
        if fail and fail.exists():
            detail += '\n' + fail.read_text()[-3000:]
        raise RuntimeError(f'research_kaggle_runtime exit={proc.returncode}\n{detail}')
    return out_root


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--path', type=int, required=True, choices=range(1, 6))
    p.add_argument('--export-mount', required=True)
    p.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    p.add_argument('--mode', default='real', choices=('real', 'synthetic'))
    p.add_argument('--trials', default='', help='comma trials; empty = all configured')
    p.add_argument('--skip-complete', action='store_true', default=True)
    p.add_argument('--no-skip-complete', action='store_false', dest='skip_complete')
    p.add_argument('--sidecar-mount', default='/kaggle/input/SIDECAR')
    p.add_argument('--watchdog-seconds', type=int, default=28800)
    args = p.parse_args(argv)

    code = args.code.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    n = configured_trials(code, args.path)
    if args.trials.strip():
        trial_ids = [int(x) for x in args.trials.split(',') if x.strip() != '']
    else:
        trial_ids = list(range(n))
        # Path 3 trial 0 is synthetic-only in real mode.
        if args.path == 3 and args.mode == 'real' and 0 in trial_ids:
            trial_ids = [t for t in trial_ids if t != 0]

    base = {
        'path': args.path,
        'action': 'trial',
        'mode': args.mode,
        'device': args.device,
        'export_mount': args.export_mount,
        'sidecar_mount': args.sidecar_mount,
        'teacher_mount': '/kaggle/input/TEACHER',
        'snapshot_mount': '/kaggle/input/SNAPSHOT',
        'resume_mount': '',
        'watchdog_seconds': max(300, min(args.watchdog_seconds, 86400)),
        'revision': 'path-suite',
    }

    report = {
        'schema': 'path-suite-report-v1',
        'path': args.path,
        'mode': args.mode,
        'device': args.device,
        'export_mount': args.export_mount,
        'planned_trials': trial_ids,
        'trials': [],
        'errors': [],
        'plots': [],
    }

    for trial in trial_ids:
        elapsed = time.monotonic() - start
        if elapsed >= args.watchdog_seconds - 120:
            report['errors'].append({'trial': trial, 'error': 'suite watchdog near deadline; stopping'})
            break
        trial_out = output / f'trial-{trial}'
        entry = {'trial': trial, 'output': str(trial_out), 'started_elapsed': elapsed}
        try:
            if args.skip_complete and trial_out.exists() and trial_complete(trial_out):
                entry['skipped'] = True
                entry['score'] = extract_score(trial_out)
                report['trials'].append(entry)
                write(output / 'suite_report.json', report)
                continue
            if trial_out.exists():
                shutil.rmtree(trial_out)
            settings = build_settings(base, trial)
            # Per-trial wall: leave headroom for remaining suite.
            remaining = int(args.watchdog_seconds - (time.monotonic() - start))
            settings['watchdog_seconds'] = max(180, min(settings['watchdog_seconds'], remaining - 60))
            run_one(code, settings, trial_out)
            entry['skipped'] = False
            entry['score'] = extract_score(trial_out)
            entry['ok'] = True
        except Exception as exc:  # noqa: BLE001
            entry['ok'] = False
            entry['error'] = str(exc)
            entry['traceback'] = traceback.format_exc()[-4000:]
            report['errors'].append({'trial': trial, 'error': str(exc)})
            # Continue suite so one bad trial does not wipe the rest.
        report['trials'].append(entry)
        write(output / 'suite_report.json', report)

    report['elapsed_seconds'] = time.monotonic() - start
    report['plots'] = plot_suite(report, output / 'plots')
    # Selection hint: min recorded val MSE among successful trials (not Main Results).
    scored = []
    for t in report['trials']:
        s = (t.get('score') or {})
        mse = s.get('best_validation_mse')
        if mse is None:
            mse = s.get('path5_val_mse_group_mean')
        if isinstance(mse, (int, float)) and t.get('ok', True):
            scored.append((mse, t['trial'], s))
    if scored:
        scored.sort(key=lambda x: (x[0], x[1]))
        best = scored[0]
        report['suite_selection'] = {
            'rule': 'min recorded validation latent MSE among completed suite trials; first trial on ties',
            'trial': best[1],
            'validation_mse': best[0],
            'checkpoint_hints': {k: v for k, v in best[2].items() if k.endswith('_sha256')},
        }
    write(output / 'suite_report.json', report)
    # Compact tests manifest: existence checks only.
    tests = {
        'suite_report_exists': (output / 'suite_report.json').exists(),
        'n_trial_dirs': len(list(output.glob('trial-*'))),
        'n_plots': len(report['plots']),
        'n_errors': len(report['errors']),
        'n_ok': sum(1 for t in report['trials'] if t.get('ok')),
    }
    write(output / 'suite_tests.json', tests)
    print(json.dumps({'path': args.path, 'tests': tests, 'selection': report.get('suite_selection')}, indent=2))
    return 0 if tests['n_ok'] > 0 and tests['n_errors'] == 0 else (0 if tests['n_ok'] > 0 else 1)


if __name__ == '__main__':
    raise SystemExit(main())
