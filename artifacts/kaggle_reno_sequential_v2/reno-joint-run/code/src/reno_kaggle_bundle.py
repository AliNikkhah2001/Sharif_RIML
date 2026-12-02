"""Build the small ReNO code bundle and bootstrap a Kaggle diagnostic.

Model inputs are staged separately by stage_reno_inputs.py. The candidate package
set is not a complete lock: pip resolves transitive dependencies on Kaggle and
writes its actual inventory and check results to the output for later review.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile

CODE = ('reno_kaggle_bundle.py', 'reno_kaggle_diagnostic.py', 'reno_local_constructors.py',
        'reno_loader_preflight.py', 'reno_pilot.py', 'reno_teacher.py',
        'reno_upstream_adapter.py', 'sequential_reward_grad.py')
WHEELS = {
    'hpsv2-1.2.0-py3-none-any.whl': '3ee638b06847bef24e1de43d0b5e3890a4a850034b4bf618e4bb3e78e2d806a1',
    'image_reward-1.5-py3-none-any.whl': 'b4917a680c3caa68a1ce3847cebab3ae6d5b4c409d7f8804f537b9d42662cf12',
}
MEMSAVE_REV = '154f88c432c3c7db404d1e96aaad421f168b503a'
CANDIDATE = ('diffusers==0.32.2', 'transformers==4.49.0', 'tokenizers==0.21.1',
             'accelerate==1.3.0', 'huggingface-hub==0.29.3', 'safetensors==0.5.3',
             'openai-clip==1.0.1', 'wandb==0.19.11')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build_bundle(project_root, destination):
    root, dest = Path(project_root), Path(destination)
    files = [(root / 'src' / name, 'src/' + name) for name in CODE]
    files.append((root / 'notebooks/kaggle_reno_gpu_diagnostic.ipynb', 'kaggle_reno_gpu_diagnostic.ipynb'))
    checksums = {name: sha256(path) for path, name in files}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for path, name in files:
            z.write(path, name)
        z.writestr('bundle-sha256.json', json.dumps(checksums, indent=2, sort_keys=True) + '\n')
    return checksums


def verify_bundle(root):
    root = Path(root)
    checksums = json.loads((root / 'bundle-sha256.json').read_text())
    expected = {'src/' + name for name in CODE} | {'kaggle_reno_gpu_diagnostic.ipynb'}
    if set(checksums) != expected:
        raise ValueError('unexpected bundle manifest')
    for name, digest in checksums.items():
        if sha256(root / name) != digest:
            raise ValueError('bundle hash mismatch: ' + name)
    return checksums


def _check_memsave(path):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != MEMSAVE_REV or git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('memsave source is not clean at the pinned commit')


def prepare(staging, output, *, install=True):
    """Install candidate dependencies and rebase a staged manifest for this mount.

    This performs no model execution. Internet may be needed for pip's unresolved
    dependencies. Output includes pip logs that should be reviewed for secrets.
    """
    staging, output = Path(staging), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'started', 'candidate_direct_pins': list(CANDIDATE),
              'wheel_sha256_expected': WHEELS, 'memsave_commit_expected': MEMSAVE_REV,
              'limitations': ['Transitive dependencies and platform artifacts are not locked.',
                              'A successful installation does not prove GPU or numerical compatibility.']}
    def save():
        (output / 'setup.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    save()
    try:
        manifest = json.loads((staging / 'manifest.json').read_text())
        # Relative role names are fixed by the stager; never copy machine-local paths.
        manifest['checkout'] = str(staging / 'reno')
        manifest['roots'] = {name: str(staging / name) for name in manifest['roots']}
        (output / 'runtime-manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        for name, digest in WHEELS.items():
            if sha256(staging / 'environment' / name) != digest:
                raise ValueError('staged wheel hash mismatch: ' + name)
        _check_memsave(staging / 'memsave_source')
        report['wheel_sha256_observed'] = {name: sha256(staging / 'environment' / name) for name in WHEELS}
        if install:
            cmd = [sys.executable, '-m', 'pip', 'install', *CANDIDATE,
                   *(str(staging / 'environment' / name) for name in WHEELS), str(staging / 'memsave_source')]
            result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
            (output / 'pip-install.log').write_text(result.stdout)
            report['pip_install_exit_code'] = result.returncode
            if result.returncode:
                raise RuntimeError('candidate dependency installation failed; inspect pip-install.log')
        spec = importlib.util.find_spec('hpsv2')
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError('hpsv2 is not installed')
        target = Path(next(iter(spec.submodule_search_locations))) / 'src/open_clip/bpe_simple_vocab_16e6.txt.gz'
        source = staging / 'hps_tokenizer/bpe_simple_vocab_16e6.txt.gz'
        expected = manifest['hashes']['hps_tokenizer'][source.name]
        if sha256(source) != expected:
            raise ValueError('staged HPS BPE hash mismatch')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256(target) != expected:
            raise ValueError('installed HPS BPE differs from staged input')
        if not target.exists():
            shutil.copyfile(source, target)
        report['hps_bpe_sha256'] = sha256(target)
        names = ('torch', 'torchvision', 'diffusers', 'transformers', 'tokenizers', 'accelerate',
                 'huggingface-hub', 'safetensors', 'hpsv2', 'image-reward', 'memsave-torch')
        report['package_versions'] = {}
        for name in names:
            try:
                report['package_versions'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                report['package_versions'][name] = None
        for command, filename in [(['freeze', '--all'], 'pip-freeze.txt'), (['check'], 'pip-check.txt')]:
            result = subprocess.run([sys.executable, '-m', 'pip', *command], text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            (output / filename).write_text(result.stdout)
            report['pip_' + command[0] + '_exit_code'] = result.returncode
        report['status'] = 'prepared_unverified'
    except BaseException as exc:
        report['status'] = 'failed'
        report['error_type'] = type(exc).__name__
        (output / 'setup-traceback.txt').write_text(traceback.format_exc())
        raise
    finally:
        save()
    return output / 'runtime-manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checksums = build_bundle(args.project_root, args.output)
    print(json.dumps({'bundle': str(args.output), 'sha256': sha256(args.output), 'files': checksums}, indent=2))


if __name__ == '__main__':
    main()
