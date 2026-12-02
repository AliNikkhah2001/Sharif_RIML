"""Build a self-contained synthetic CPU test of emitted mapper notebook runners."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tempfile

from . import build_mapper_kaggle

ROOT = Path(__file__).resolve().parents[1]


def build(destination, *, owner, tag):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,28}', tag):
        raise ValueError('invalid owner or tag')
    destination = Path(destination)
    notebooks = {}
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ('m1', 'm2', 'm3'):
            matrix = {'schema': 'mapper-sweep-v1', 'trials': [{
                'model': {'kind': kind, 'channels': 1, 'text_dim': 2, 'width': 4,
                          'latent_dim': 2, 'diffusion_steps': 8},
                'training': {'batch_size': 1, 'seed': 42}, 'epochs': 2, 'eval_seed': 7,
                'sample_steps': 4, 'wall_seconds_cap': 600}]}
            config = base / (kind + '.json')
            config.write_text(json.dumps(matrix))
            output = base / kind
            build_mapper_kaggle.build(output, config, 0, owner=owner, run_tag='synthetic-' + kind,
                                      dataset_source='synthetic/unused',
                                      teacher_mount='/kaggle/input/synthetic-unused/dataset',
                                      watchdog_seconds=900, device='cpu', tensorboard='off')
            notebooks[kind] = (output / 'mapper.ipynb').read_text()
    harness = (ROOT / 'src' / 'mapper_kaggle_integration.py').read_text()
    setup = 'NOTEBOOKS = ' + repr(notebooks) + '\nWORK_ROOT = "/kaggle/working"\n'
    notebook = {'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'cells': [build_mapper_kaggle.cell('markdown', '# Synthetic CPU integration test\n'
                           'Fabricated inputs and dummy teacher trajectories only; not research results.\n'
                           'Runs the emitted mapper notebook cells and tests interrupt/resume. No network.\n', 'intro'),
                          build_mapper_kaggle.cell('code', setup, 'inputs'),
                          build_mapper_kaggle.cell('code', harness, 'integration')]}
    meta = {'id': f'{owner}/mapper-integration-{tag}', 'title': f'Mapper synthetic integration {tag}',
            'code_file': 'integration.ipynb', 'language': 'python', 'kernel_type': 'notebook',
            'is_private': True, 'enable_gpu': False, 'enable_internet': False, 'dataset_sources': [],
            'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'integration.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    (destination / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta['id']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--tag', required=True)
    args = parser.parse_args()
    print(build(args.destination, owner=args.owner, tag=args.tag))


if __name__ == '__main__':
    main()
