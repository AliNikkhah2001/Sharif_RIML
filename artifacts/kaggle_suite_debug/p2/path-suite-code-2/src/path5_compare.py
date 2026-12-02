"""Paired grouped validation comparisons across separately run trials."""
import argparse
import json
import math
from pathlib import Path

from .path5_experiment import bootstrap


def compare(paths):
    if len(paths) < 2:
        raise ValueError('at least two runs required')
    runs = []
    for path in paths:
        root = Path(path)
        metadata = json.loads((root / 'metadata.json').read_text())
        result = json.loads((root / 'path5_results.json').read_text())
        runs.append((metadata, result))
    first = runs[0][0]
    if any(m['train_hash'] != first['train_hash'] or m['validation_hash'] != first['validation_hash'] or m['provenance']['manifest_sha256'] != first['provenance']['manifest_sha256'] for m, _ in runs[1:]):
        raise ValueError('data or manifest differ; paired comparison invalid')
    ref = runs[0][1]['selected']['metrics']
    output = []
    for meta, result in runs[1:]:
        other = result['selected']['metrics']
        if other['group_ids'] != ref['group_ids'] or len(other['per_example_mse']) != len(ref['per_example_mse']):
            raise ValueError('group ordering mismatch')
        delta = [a-b for a, b in zip(ref['per_example_mse'], other['per_example_mse'])]
        output.append({'reference': first['trial']['kind'], 'comparator': meta['trial']['kind'],
                       'paired_mse_difference_reference_minus_comparator': bootstrap(delta, ref['group_ids']),
                       'reference_setting': runs[0][1]['selected']['setting'], 'comparator_setting': result['selected']['setting'],
                       'warning': 'Validation-selected proxy comparison, not independent test or image quality; group bootstrap is exploratory.'})
    return output


def select_mixture(paths, metric):
    """Select among completed, paired mixture trials by an explicitly chosen validation metric."""
    if metric not in ('mse', 'likelihood'):
        raise ValueError('selection metric must be mse or likelihood')
    compare(paths)  # Verify paired dataset and row alignment first.
    rows = []
    signature = None
    for path in paths:
        root = Path(path)
        meta = json.loads((root / 'metadata.json').read_text())
        result = json.loads((root / 'path5_results.json').read_text())
        trial = meta['trial']
        if trial['kind'] != 'path5' or result['selected']['setting'] != {'count': 1, 'noise_scale': 1.0, 'policy': 'first'}:
            raise ValueError('mixture selection requires single unranked draw trials')
        current = {k: v for k, v in trial.items() if k != 'components'}
        if signature is not None and current != signature:
            raise ValueError('mixture trials differ beyond component count')
        signature = current
        metrics = result['selected']['metrics']
        value = metrics['mse']['group_mean'] if metric == 'mse' else metrics['normalized_correction_log_likelihood_per_coordinate']['group_mean']
        if not math.isfinite(value):
            raise ValueError('selection metric must be finite')
        rows.append({'run': str(root), 'components': trial['components'], 'value': value})
    if len({r['components'] for r in rows}) != len(rows):
        raise ValueError('duplicate component count')
    winner = min(rows, key=lambda r: (r['value'] if metric == 'mse' else -r['value'], r['components']))
    return {'metric': metric, 'winner': winner, 'candidates': rows,
            'warning': 'Validation-only selection; predeclare metric and freeze before independent test.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--select-mixture', choices=('mse', 'likelihood'), help='predeclared validation selection metric')
    args = parser.parse_args()
    result = select_mixture(args.runs, args.select_mixture) if args.select_mixture else compare(args.runs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
