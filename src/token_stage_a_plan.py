"""Create a candidate Stage A matrix from verified export/sidecar tensor shapes.

This does not approve a research protocol or run any training. All trials use
identical seeds and training budgets; two blocks need separate memory profiling.
"""
import argparse
import json
from pathlib import Path

from . import token_routing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', help='verified export; must be used with --sidecar')
    p.add_argument('--sidecar', help='verified sidecar; must be used with --export')
    p.add_argument('--channels', type=int, help='candidate latent channels before export exists')
    p.add_argument('--text-dim', type=int, help='candidate pooled embedding width before export exists')
    p.add_argument('--token-dim', type=int, help='candidate token embedding width before export exists')
    p.add_argument('--output', required=True, help='new matrix JSON path')
    p.add_argument('--mode', choices=('real', 'synthetic-fixture'), default='real')
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--heads', type=int, required=True)
    p.add_argument('--batch-size', type=int, required=True)
    p.add_argument('--epochs', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--eval-seed', type=int, required=True)
    p.add_argument('--wall-seconds', type=int, required=True)
    p.add_argument('--learning-rate', type=float, default=0.001)
    args = p.parse_args()
    dims = (args.channels, args.text_dim, args.token_dim)
    if args.export and args.sidecar and all(d is None for d in dims):
        data, provenance = token_routing.load_sidecar(args.export, args.sidecar, mode=args.mode)
        train = data['train']
        channels, text_dim, token_dim = train[0].shape[1], train[1].shape[1], train[3].shape[2]
        dimension_source = {'kind': 'verified_export_and_sidecar', 'provenance': provenance}
    elif not args.export and not args.sidecar and all(d is not None for d in dims):
        channels, text_dim, token_dim = dims
        dimension_source = {'kind': 'operator_candidate_unverified'}
    else:
        p.error('provide export and sidecar together, or all three candidate dimensions')
    matrix = token_routing.stage_a_matrix({'kind': 'm1', 'channels': channels,
                                           'text_dim': text_dim, 'width': args.width},
               {'batch_size': args.batch_size, 'learning_rate': args.learning_rate, 'seed': args.seed},
               epochs=args.epochs, eval_seed=args.eval_seed, sample_steps=1,
               wall_seconds_cap=args.wall_seconds, token_dim=token_dim, heads=args.heads)
    matrix['dimension_source'] = dimension_source
    matrix['notes'] = 'Candidate only; checkpoint selection uses validation latent MSE, not VQA; same seed and budget across trials.'
    with Path(args.output).open('x', encoding='utf-8') as f:
        json.dump(matrix, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
