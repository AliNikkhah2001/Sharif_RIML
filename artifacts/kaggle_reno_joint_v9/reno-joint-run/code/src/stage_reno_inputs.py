"""Acquire selected immutable ReNO diagnostic inputs; never imports model code.

Usage: python src/stage_reno_inputs.py inventory --root /absolute/staging/path
       python src/stage_reno_inputs.py acquire --root /absolute/staging/path
       python src/stage_reno_inputs.py manifest --root /absolute/staging/path

Inventory is metadata, not proof of historical paper inputs. Acquisition checks
Hub LFS SHA-256 / Git blob SHA-1 and size, records SHA-256 of every byte, and
uses atomic downloads. Package artifacts and source are separately pinned.
This is not a security sandbox or a solved environment lock. Never execute an
untrusted pickle. No Kaggle access, GPU invocation or package installation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request

SOURCES = {
    'sd_turbo': ('stabilityai/sd-turbo', 'b261bac6fd2cf515557d5d0707481eafa0485ec2', ['model_index.json', 'scheduler/scheduler_config.json', 'text_encoder/config.json', 'text_encoder/model.fp16.safetensors', 'tokenizer/merges.txt', 'tokenizer/vocab.json', 'tokenizer/special_tokens_map.json', 'tokenizer/tokenizer_config.json', 'unet/config.json', 'unet/diffusion_pytorch_model.fp16.safetensors', 'vae/config.json', 'vae/diffusion_pytorch_model.fp16.safetensors']),
    'laion_clip': ('laion/CLIP-ViT-H-14-laion2B-s32B-b79K', '1c2b8495b28150b8a4922ee1c8edee224c284c0c', ['config.json', 'open_clip_pytorch_model.bin', 'model.safetensors', 'preprocessor_config.json', 'tokenizer_config.json', 'special_tokens_map.json', 'tokenizer.json', 'vocab.json', 'merges.txt']),
    'hps': ('xswu/HPSv2', '697403c78157020a1ae59d23f111aa58ced35b0a', ['HPS_v2.1_compressed.pt']),
    'image_reward': ('THUDM/ImageReward', '5736be03b2652728fb87788c9797b0570450ab72', ['ImageReward.pt', 'med_config.json']),
    'pickscore': ('yuvalkirstain/PickScore_v1', 'a4e4367c6dfa7288a00c550414478f865b875800', ['config.json', 'model.safetensors']),
    'bert_tokenizer': ('google-bert/bert-base-uncased', '86b5e0934494bd15c9632b12f734a8a67f723594', ['vocab.txt', 'tokenizer_config.json', 'config.json']),
}
# Independent research-note cross-checks for selected large-file metadata.
LFS_ANCHORS = {
    'text_encoder/model.fp16.safetensors': 'bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f',
    'unet/diffusion_pytorch_model.fp16.safetensors': '40ec400881e27d1376c7c95c5bd495f407b33756e80eb6365e301c33a07af6e5',
    'vae/diffusion_pytorch_model.fp16.safetensors': '3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a',
    'laion_clip/model.safetensors': '036e6e2bd49697511f4f8b8cb5ee465f93025f7a69a145eadeb9a881ace9b18d',
    'open_clip_pytorch_model.bin': '9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4',
    'HPS_v2.1_compressed.pt': 'c57a38fb4a2f7e7c15bf00da2ea377cdf165448b4dd1052a484c215a998c9837',
    'ImageReward.pt': 'd71dc8d4912bc633c06ab8ef1ef6a81e8199d4369f14b47b29baf1d19de561f6',
    'pickscore/model.safetensors': 'ef31ef6fc5ff4d9bb90dd232df4e145887ba62c5a03aa2841415f8c25f18d52e',
}
BPE_REV = 'd50d76daa670286dd6cacf3bcd80b5e4823fc8e1'
BPE_BLOB = '7b5088a527f720063f044eb928eee315f63b2fc0'
RENO_REV = 'bd6f6acfe369ee9c90e2c97c536113bdc1b6dcdb'
MEMSAVE_REV = '154f88c432c3c7db404d1e96aaad421f168b503a'
WHEELS = {
    ('hpsv2', '1.2.0', 'hpsv2-1.2.0-py3-none-any.whl'): '3ee638b06847bef24e1de43d0b5e3890a4a850034b4bf618e4bb3e78e2d806a1',
    ('image-reward', '1.5', 'image_reward-1.5-py3-none-any.whl'): 'b4917a680c3caa68a1ce3847cebab3ae6d5b4c409d7f8804f537b9d42662cf12',
}


def request_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'reno-input-stager/1'}), timeout=60) as response:
        return json.load(response)


def inventory():
    files = []
    revisions = {}
    for role, (repo, rev, names) in SOURCES.items():
        url = f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true'
        metadata = request_json(url)
        if metadata.get('sha') != rev:
            raise ValueError(f'{role}: revision mismatch')
        revisions[role] = rev
        items = {x['rfilename']: x for x in metadata['siblings']}
        for name in names:
            entry = items[name]
            lfs = entry.get('lfs')
            algorithm, expected = ('sha256', lfs['sha256']) if lfs else ('git-sha1', entry['blobId'])
            anchor = LFS_ANCHORS.get(role + '/' + name, LFS_ANCHORS.get(name))
            if anchor and (algorithm != 'sha256' or expected != anchor):
                raise ValueError(f'{role}/{name}: LFS metadata disagrees with anchor')
            files.append({'role': role, 'name': name, 'size': entry['size'], 'algorithm': algorithm,
                          'expected': expected, 'url': f'https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(name)}',
                          'source_repo': repo, 'source_revision': rev, 'metadata_url': url,
                          'resolved_repo': metadata.get('id')})
    files.append({'role': 'hps_tokenizer', 'name': 'bpe_simple_vocab_16e6.txt.gz', 'size': 1356917,
                  'algorithm': 'git-sha1', 'expected': BPE_BLOB,
                  'url': f'https://raw.githubusercontent.com/openai/CLIP/{BPE_REV}/clip/bpe_simple_vocab_16e6.txt.gz',
                  'source_repo': 'openai/CLIP', 'source_revision': BPE_REV,
                  'note': 'candidate BPE; HPS token equivalence remains untested'})
    for (package, version, name), expected in WHEELS.items():
        metadata = request_json(f'https://pypi.org/pypi/{package}/{version}/json')
        item = next(x for x in metadata['urls'] if x['filename'] == name)
        if item['digests']['sha256'] != expected:
            raise ValueError(f'{package}: wheel metadata disagrees with anchor')
        files.append({'role': 'environment', 'name': name, 'size': item['size'], 'algorithm': 'sha256',
                      'expected': expected, 'url': item['url'], 'source_repo': 'PyPI/' + package,
                      'source_revision': version})
    return {'format': 1, 'revisions': revisions, 'files': files,
            'total_bytes': sum(x['size'] for x in files),
            'warning': 'Metadata digests establish consistency, not trust, historical equivalence, or safe execution.'}


def digests(path, size):
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f'blob {size}\0'.encode())
    n = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            n += len(chunk); sha256.update(chunk); blob.update(chunk)
    return n, sha256.hexdigest(), blob.hexdigest()


def verify(path, entry):
    n, sha, blob = digests(path, entry['size'])
    observed = sha if entry['algorithm'] == 'sha256' else blob
    if n != entry['size'] or observed != entry['expected']:
        raise ValueError(f"integrity check failed: {entry['role']}/{entry['name']}")
    return sha


def acquire_file(root, entry):
    target = root / entry['role'] / entry['name']
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError('symlink destination rejected')
    if target.exists():
        return verify(target, entry)
    fd, partial = tempfile.mkstemp(prefix='.download-', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as out, urllib.request.urlopen(urllib.request.Request(entry['url'], headers={'User-Agent': 'reno-input-stager/1'}), timeout=120) as response:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
                if out.tell() > entry['size']:
                    raise ValueError('download exceeds expected size')
        sha = verify(Path(partial), entry)
        os.replace(partial, target)
        return sha
    finally:
        if os.path.exists(partial):
            os.unlink(partial)


def checkout(path, repo, rev):
    if not path.exists():
        subprocess.run(['git', 'clone', '--no-checkout', repo, str(path)], check=True, timeout=300)
        subprocess.run(['git', '-C', str(path), 'checkout', '--detach', rev], check=True, timeout=120)
    head = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    status = subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=all'], text=True).strip()
    if head != rev or status:
        raise ValueError(f'{path.name}: source checkout is not clean and pinned')


def stage(root, plan):
    root.mkdir(parents=True, exist_ok=True)
    remaining = sum(x['size'] for x in plan['files'] if not (root / x['role'] / x['name']).exists())
    if shutil.disk_usage(root).free < remaining + 5 * 1024**3:
        raise RuntimeError('insufficient free storage with 5 GiB reserve')
    provenance = root / 'provenance.json'
    provenance.write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    for i, entry in enumerate(plan['files'], 1):
        print(f"[{i}/{len(plan['files'])}] {entry['role']}/{entry['name']} ({entry['size']} bytes)", flush=True)
        entry['observed_sha256'] = acquire_file(root, entry)
        provenance.write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    checkout(root / 'reno', 'https://github.com/ExplainableML/ReNO.git', RENO_REV)
    checkout(root / 'memsave_source', 'https://github.com/plutonium-239/memsave_torch.git', MEMSAVE_REV)
    lock = root / 'environment' / 'environment.lock'
    lock.write_text('INCOMPLETE: reviewed wheel inputs only; transitive and platform lock not solved.\n'
                    f'ReNO {RENO_REV}\nmemsave_torch {MEMSAVE_REV}\nhpsv2 1.2.0\nimage-reward 1.5\n')
    (root / 'provenance.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')


def create_manifest(root, plan, runtime_root=None):
    # Re-verify bytes against source metadata, not only observed manifest hashes.
    roles = list(SOURCES) + ['hps_tokenizer', 'environment']
    hashes = {role: {} for role in roles}
    for entry in plan['files']:
        sha = verify(root / entry['role'] / entry['name'], entry)
        if sha != entry.get('observed_sha256'):
            raise ValueError('provenance SHA-256 mismatch')
        hashes[entry['role']][entry['name']] = sha
    lock = root / 'environment' / 'environment.lock'
    hashes['environment']['environment.lock'] = hashlib.sha256(lock.read_bytes()).hexdigest()
    checkout(root / 'reno', 'https://github.com/ExplainableML/ReNO.git', RENO_REV)
    checkout(root / 'memsave_source', 'https://github.com/plutonium-239/memsave_torch.git', MEMSAVE_REV)
    runtime_root = runtime_root or root
    result = {'checkout': str(runtime_root / 'reno'), 'roots': {r: str(runtime_root / r) for r in roles},
              'revisions': plan['revisions'], 'hashes': hashes, 'rights_reviewed_for_exact_use': True,
              'rights_note': 'User reports permission; correspondence not independently inspected.',
              'environment_note': 'INCOMPLETE; not a solved or tested environment lock.'}
    (root / 'manifest.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['inventory', 'acquire', 'manifest'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--runtime-root', type=Path, help='future absolute Kaggle mount path for manifest')
    args = parser.parse_args()
    if not args.root.is_absolute() or '..' in args.root.parts:
        parser.error('root must be an absolute path without ..')
    if args.runtime_root is not None and (not args.runtime_root.is_absolute() or '..' in args.runtime_root.parts):
        parser.error('runtime-root must be an absolute path without ..')
    root = args.root
    if args.action in ('inventory', 'acquire'):
        plan = inventory()
        print(json.dumps({'total_bytes': plan['total_bytes'], 'files': len(plan['files']),
                          'roles_bytes': {r: sum(x['size'] for x in plan['files'] if x['role'] == r)
                                          for r in sorted({x['role'] for x in plan['files']})}}, indent=2), flush=True)
        if args.action == 'acquire':
            stage(root, plan)
            create_manifest(root, plan, args.runtime_root)
    else:
        plan = json.loads((root / 'provenance.json').read_text())
        create_manifest(root, plan, args.runtime_root)


if __name__ == '__main__':
    main()
