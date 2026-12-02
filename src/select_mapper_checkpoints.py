"""Select per-kind mapper checkpoints by minimum validation latent MSE.

Reads completed trial directories (each with metrics.json + best.pt). Writes a
selection JSON for held-out image generation. Does not invent metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def find_metrics(root: Path) -> tuple[Path, Path]:
    metrics_path = root / 'metrics.json'
    if metrics_path.is_file():
        return root, metrics_path
    hits = sorted(root.rglob('metrics.json'))
    if not hits:
        raise FileNotFoundError(f'no metrics.json under {root}')
    metrics_path = hits[0]
    return metrics_path.parent, metrics_path


def infer_kind(row_root: Path, metrics: dict, matrix: dict | None) -> tuple[str | None, int | None]:
    kind = metrics.get('model_kind')
    trial_index = metrics.get('trial_index')
    for name in ('validation-inference.json', 'run.json', 'config.json'):
        path = row_root / name
        if not path.is_file():
            continue
        obj = json.loads(path.read_text())
        kind = kind or obj.get('model_kind') or (obj.get('model') or {}).get('kind')
        if trial_index is None and 'trial_index' in obj:
            trial_index = obj['trial_index']
    text = str(row_root)
    if trial_index is None:
        match = re.search(r'(?:trial|t)(\d+)', text)
        if match:
            trial_index = int(match.group(1))
    if kind is None and matrix is not None and trial_index is not None:
        trials = matrix.get('trials') or []
        if 0 <= trial_index < len(trials):
            kind = trials[trial_index]['model']['kind']
    if isinstance(kind, str):
        kind = kind.lower()
    return kind, trial_index


def load_trial(root: Path, matrix: dict | None = None) -> dict:
    trial_root, metrics_path = find_metrics(root)
    metrics = json.loads(metrics_path.read_text())
    best = trial_root / 'best.pt'
    if not best.is_file():
        raise FileNotFoundError(f'missing best.pt in {trial_root}')
    sha = digest(best)
    recorded = metrics.get('best_checkpoint_sha256')
    if recorded and recorded != sha:
        raise ValueError(f'checkpoint hash mismatch in {trial_root}')
    kind, trial_index = infer_kind(trial_root, metrics, matrix)
    return {
        'root': str(trial_root),
        'metrics': metrics,
        'checkpoint': str(best),
        'checkpoint_sha256': sha,
        'kind': kind,
        'trial_index': trial_index,
        'validation_mse': metrics.get('best_validation_mse'),
        'status': metrics.get('status'),
    }


def select(trial_roots: list[Path], matrix_path: Path | None = None) -> dict:
    matrix = json.loads(matrix_path.read_text()) if matrix_path else None
    rows = []
    for root in trial_roots:
        row = load_trial(root, matrix)
        if row['status'] != 'complete':
            raise ValueError(f"trial not complete: {root} status={row['status']}")
        if row['validation_mse'] is None:
            raise ValueError(f'missing validation mse: {root}')
        if not row['kind']:
            raise ValueError(f'could not determine model kind for {root}')
        rows.append(row)
    by_kind: dict[str, list] = {}
    for row in rows:
        by_kind.setdefault(row['kind'], []).append(row)
    selected = {}
    for kind, group in by_kind.items():
        ordered = sorted(
            group,
            key=lambda r: (
                float(r['validation_mse']),
                r['trial_index'] if r['trial_index'] is not None else 10**9,
                r['root'],
            ),
        )
        winner = ordered[0]
        selected[kind] = {
            'run': winner['root'],
            'checkpoint': winner['checkpoint'],
            'checkpoint_sha256': winner['checkpoint_sha256'],
            'validation_mse': winner['validation_mse'],
            'trial_index': winner['trial_index'],
            'selection': 'minimum validation original-unit latent MSE; first trial on ties',
            'candidates': [
                {
                    'run': r['root'],
                    'validation_mse': r['validation_mse'],
                    'checkpoint_sha256': r['checkpoint_sha256'],
                    'trial_index': r['trial_index'],
                }
                for r in ordered
            ],
        }
    return {
        'schema': 'mapper-selection-v1',
        'rule': 'min validation latent MSE per kind; first tie wins',
        'selected': selected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', nargs='+', type=Path, help='completed trial directories')
    parser.add_argument('--matrix', type=Path, help='mapper_sweep_real.json for kind inference')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = select(args.trials, args.matrix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
