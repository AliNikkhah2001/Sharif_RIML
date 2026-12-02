"""Build a VQA-only Kaggle notebook over a frozen held-out image zip.

Does not regenerate images. Attaches: heldout-images zip+generation.json,
CompBench BLIP-VQA source, official BLIP checkpoint. Stages bert tokenizer
via the same stage_reno path used for teacher notebooks (internet ON).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODULES = (
    '__init__.py',
    't2i_blip_vqa_adapter.py',
    'kaggle_vqa_diagnostic.py',
    'stage_reno_inputs.py',
)


def cell(kind, source, name):
    value = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def build(destination, *, owner, tag, dataset_sources, watchdog_seconds=28800):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,24}', tag):
        raise ValueError('invalid owner/tag')
    if not dataset_sources or len(set(dataset_sources)) != len(dataset_sources):
        raise ValueError('need distinct dataset sources')
    for source in dataset_sources:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', source):
            raise ValueError('dataset sources must be owner/slug')
    try:
        revision = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = 'unknown'

    files = {f'src/{name}': (ROOT / 'src' / name).read_bytes() for name in MODULES}
    embedded = {
        name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
        for name, raw in files.items()
    }
    settings = {
        'owner': owner,
        'tag': tag,
        'revision': revision,
        'watchdog_seconds': watchdog_seconds,
        'methods': ['random', 'teacher', 'm1', 'm2'],  # M3 soft-failed at generation
        'np_num': 8,
    }
    overview = '''# Official BLIP-VQA over frozen held-out images

Attach heldout-images zip + generation.json, CompBench BLIP-VQA source
(4aa4042), and the official BLIP VQA checkpoint. Stages bert tokenizer
with internet, then runs Disentangled BLIP-VQA for random/teacher/M1/M2 only.
Does not invent metrics. M3 is excluded (soft-failed at generation).
'''
    setup = 'FILES = ' + repr(embedded) + '\nSETTINGS = ' + repr(settings) + '\n'
    runner = r'''import base64, hashlib, json, os, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path

work = Path('/kaggle/working') / ('vqa-followup-' + SETTINGS['tag'])
if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True)
code = work / 'code'
code.mkdir()
for name, entry in FILES.items():
    raw = base64.b64decode(entry['data'], validate=True)
    if hashlib.sha256(raw).hexdigest() != entry['sha256']:
        raise ValueError('embedded hash mismatch: ' + name)
    dest = code / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
(code / 'src' / '__init__.py').write_text('')
sys.path.insert(0, str(code))
start = time.monotonic()
report = {'schema': 'vqa-followup-report-v1', 'tag': SETTINGS['tag'], 'steps': [], 'errors': []}

def note(step, **kw):
    entry = {'step': step, 'elapsed': time.monotonic() - start, **kw}
    report['steps'].append(entry)
    (work / 'vqa_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(entry), flush=True)

def find_mount(*needles):
    needles = [n.lower() for n in needles if n]
    root = Path('/kaggle/input')
    if not root.exists():
        return None
    # Prefer directories that contain expected artifacts.
    for child in sorted(root.rglob('*')):
        if not child.is_dir():
            continue
        s = str(child).lower()
        if any(n in s for n in needles):
            return child
    return None

def find_heldout_root():
    """Locate heldoutv9 kernel output or dataset with heldout image zip."""
    root = Path('/kaggle/input')
    if not root.exists():
        return None
    # Direct zip hits (kernel_sources under notebooks/; public DS may use -png.zip).
    for name in ('heldout-images.zip', 'heldout-images-png.zip'):
        for zip_path in root.rglob(name):
            return zip_path.parent
    for gen in root.rglob('generation.json'):
        parent = gen.parent
        if (parent / 'heldout-images.zip').is_file() or (parent / 'heldout-images-png.zip').is_file():
            return parent
    return find_mount(
        'heldout-eval-pipeline-heldoutv9', 'heldout-images-png-v2', 'heldout-images-v9',
        'heldout-images', 'heldout_images',
    )

try:
    heldout = find_heldout_root()
    compbench = find_mount('t2i-compbench-blipvqa', 'compbench', 'blipvqa')
    ckpt_root = find_mount('blip-vqa-capfilt', 'blip-vqa', 'capfilt')
    note('mounts', heldout=str(heldout), compbench=str(compbench), ckpt=str(ckpt_root),
         input_children=[p.name for p in Path('/kaggle/input').iterdir()] if Path('/kaggle/input').exists() else [],
         notebook_children=[p.name for p in (Path('/kaggle/input')/'notebooks').iterdir()] if (Path('/kaggle/input')/'notebooks').exists() else [])
    if heldout is None:
        raise FileNotFoundError('heldout images mount not found (expected heldout-images.zip under /kaggle/input)')
    if compbench is None:
        raise FileNotFoundError('CompBench BLIP-VQA mount not found')
    if ckpt_root is None:
        raise FileNotFoundError('BLIP checkpoint mount not found')

    # Expand CompBench zip mount if needed
    source = compbench
    if not (source / 'BLIPvqa_eval').is_dir():
        expand = work / 'compbench'
        expand.mkdir(parents=True, exist_ok=True)
        for src in source.iterdir():
            if src.suffix == '.zip':
                with zipfile.ZipFile(src) as zf:
                    zf.extractall(expand)
            elif src.is_dir():
                shutil.copytree(src, expand / src.name, dirs_exist_ok=True)
            else:
                shutil.copy2(src, expand / src.name)
        if (expand / 'BLIPvqa_eval').is_dir():
            source = expand
        elif (expand / 'BLIPvqa_eval.zip').is_file():
            with zipfile.ZipFile(expand / 'BLIPvqa_eval.zip') as zf:
                zf.extractall(expand)
            source = expand
        note('compbench_expanded', path=str(source))
    from src import t2i_blip_vqa_adapter as adapter
    adapter.verify_source(source)
    note('compbench_verified')

    # Checkpoint path
    ckpt = None
    for cand in ckpt_root.rglob('model_base_vqa_capfilt_large.pth'):
        ckpt = cand
        break
    if ckpt is None:
        raise FileNotFoundError('model_base_vqa_capfilt_large.pth not on checkpoint mount')
    note('checkpoint', path=str(ckpt), bytes=ckpt.stat().st_size)

    # Unpack heldout images
    images_root = work / 'heldout-images'
    images_root.mkdir()
    zip_path = heldout / 'heldout-images.zip'
    if not zip_path.is_file():
        zip_path = heldout / 'heldout-images-png.zip'
    if not zip_path.is_file():
        hits = list(heldout.rglob('heldout-images.zip')) + list(heldout.rglob('heldout-images-png.zip'))
        if not hits:
            raise FileNotFoundError('heldout-images.zip / heldout-images-png.zip not found')
        zip_path = hits[0]
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(images_root)
    gen_path = heldout / 'generation.json'
    if not gen_path.is_file():
        hits = list(heldout.rglob('generation.json'))
        gen_path = hits[0] if hits else images_root / 'generation.json'
    if not gen_path.is_file():
        raise FileNotFoundError('generation.json not found')
    shutil.copy2(gen_path, work / 'generation.json')
    generation = json.loads((work / 'generation.json').read_text())
    records = generation.get('records') or []
    methods = set(SETTINGS['methods'])
    records = [r for r in records if r.get('method') in methods]
    note('images_ready', n_records=len(records), methods=sorted(methods),
         pngs=len(list(images_root.rglob('*.png'))))

    # Stage bert tokenizer (small) via stage_reno_inputs inventory roles
    from src import stage_reno_inputs as stager
    staging = work / 'staging'
    staging.mkdir()
    # Minimal: only bert_tokenizer role if create_manifest supports partial; else clone tokenizer.
    bert_dir = staging / 'bert_tokenizer'
    if not (bert_dir / 'vocab.txt').is_file():
        subprocess.run([
            'huggingface-cli', 'download', 'google-bert/bert-base-uncased',
            '--revision', '86b5e0934494bd15c9632b12f734a8a67f723594',
            '--local-dir', str(bert_dir),
        ], check=False)
        # fallback wget-style via huggingface hub python
        if not (bert_dir / 'vocab.txt').is_file():
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id='google-bert/bert-base-uncased',
                revision='86b5e0934494bd15c9632b12f734a8a67f723594',
                local_dir=str(bert_dir),
            )
    if not (bert_dir / 'vocab.txt').is_file():
        raise FileNotFoundError('bert tokenizer vocab.txt missing after stage')
    note('bert_ready', path=str(bert_dir))

    # Install evaluator deps; pin transformers so BLIP med.py imports resolve on Kaggle.
    # Keep both PyYAML and ruamel.yaml; patch train_vqa_func to use PyYAML Loader API.
    pip = subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q',
         'spacy', 'timm', 'PyYAML', 'ruamel.yaml', 'transformers==4.38.2'],
        capture_output=True, text=True,
    )
    note('pip_eval_deps', code=pip.returncode, stderr_tail=(pip.stderr or '')[-500:])
    subprocess.run([sys.executable, '-m', 'spacy', 'download', 'en_core_web_sm'], check=False)
    note('spacy_model')
    try:
        import transformers as _tf
        note('transformers_version', version=str(_tf.__version__))
    except Exception as exc:
        note('transformers_version', error=str(exc))

    # Adapt CompBench evaluator copy for local checkpoint + bert
    from src import kaggle_vqa_diagnostic as diagnostic
    eval_work = work / 'BLIPvqa_eval'
    if eval_work.exists():
        shutil.rmtree(eval_work)
    shutil.copytree(source / 'BLIPvqa_eval', eval_work, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    patch = diagnostic._adapt_source(eval_work, ckpt, bert_dir)
    note('evaluator_adapted', patch=patch)

    # Prepare VQA run dirs from generation records
    from src.t2i_blip_vqa_adapter import ImageEntry
    vqa_root = work / 'vqa'
    vqa_root.mkdir()
    groups = {}
    for row in records:
        # image_path in generation.json may be absolute Kaggle path; resolve by pair/method filename
        pair = Path(row['image_path']).parent.name if row.get('image_path') else None
        method = row['method']
        local_img = None
        if pair:
            cand = images_root / pair / (method + '.png')
            if cand.is_file():
                local_img = cand
        if local_img is None:
            raise FileNotFoundError(
                f'missing local image for prompt_id={row.get("prompt_id")} method={method} pair={pair}'
            )
        entry = ImageEntry(
            row['prompt_id'], row['prompt'], str(row['seed']),
            hashlib.sha256((row['prompt_id'] + '\0' + str(row['seed']) + '\0' + method).encode()).hexdigest(),
            str(local_img.resolve()), method, row['category'], row['group_id'],
        )
        groups.setdefault((row['category'], method), []).append(entry)

    run_dirs = []
    for (category, method), entries in sorted(groups.items()):
        out_dir = vqa_root / (category + '-' + method)
        adapter.prepare_run(entries, out_dir, source)
        run_dirs.append(out_dir)
    note('vqa_staged', n_runs=len(run_dirs), runs=[p.name for p in run_dirs])

    # Drop bulk heldout extract so kernel output download stays small (PNGs already copied into vqa/).
    if images_root.exists():
        shutil.rmtree(images_root)
        note('heldout_extract_removed')

    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0', USE_FLAX='0',
               TORCH_FORCE_WEIGHTS_ONLY_LOAD='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    env.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', None)
    audited = {}
    for index, run_dir in enumerate(run_dirs, 1):
        print(f'VQA {index}/{len(run_dirs)}: {run_dir.name}', flush=True)
        log_path = work / ('vqa-' + run_dir.name + '.log')
        t0 = time.monotonic()
        with log_path.open('w') as log:
            code_rc = subprocess.run(
                [sys.executable, 'BLIP_vqa.py', '--out_dir', str(run_dir), '--np_num', str(SETTINGS['np_num'])],
                cwd=str(eval_work), env=env, stdout=log, stderr=subprocess.STDOUT,
            ).returncode
        if code_rc != 0:
            tail = log_path.read_text(errors='replace')[-4000:] if log_path.is_file() else ''
            print(tail, flush=True)
            raise RuntimeError('BLIP_vqa failed: ' + run_dir.name + '; see ' + log_path.name + '\n' + tail[-1500:])
        result = adapter.read_run(run_dir, np_num=SETTINGS['np_num'])
        (run_dir / 'audited_results.json').write_text(json.dumps(result, indent=2) + '\n')
        audited[run_dir.name] = {
            'official_mean': result.get('official_mean'),
            'n_rows': len(result.get('rows') or []),
            'seconds': time.monotonic() - t0,
        }
        note('vqa_run_done', run=run_dir.name, **audited[run_dir.name])

    # Category × method table
    table = {}
    for name, stats in audited.items():
        category, method = name.split('-', 1)
        table.setdefault(category, {})[method] = stats['official_mean']
    summary = {
        'schema': 'vqa-followup-summary-v1',
        'methods': SETTINGS['methods'],
        'np_num': SETTINGS['np_num'],
        'audited': audited,
        'by_category_method': table,
        'n_records': len(records),
        'limitations': [
            'Compatibility-adapted BLIP-VQA; official numerical equivalence unverified.',
            'M3 excluded because generation soft-failed (nonfinite/invalid images).',
            'Do not invent recovery without predeclared teacher-gain gate.',
        ],
    }
    (work / 'vqa_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    report['summary'] = summary
    report['status'] = 'complete'
    report['elapsed_seconds'] = time.monotonic() - start
    (work / 'vqa_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('COMPLETE', work)
except Exception as exc:
    report['status'] = 'failed'
    report['errors'].append(str(exc))
    report['traceback'] = traceback.format_exc()[-5000:]
    report['elapsed_seconds'] = time.monotonic() - start
    (work / 'vqa_report.json').write_text(json.dumps(report, indent=2) + '\n')
    raise
'''
    nb = {
        'cells': [
            cell('markdown', overview, 'overview'),
            cell('code', setup, 'settings'),
            cell('code', runner, 'run'),
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f'destination not empty: {dest}')
    (dest / 'vqa_followup.ipynb').write_text(json.dumps(nb, indent=1) + '\n')
    meta = {
        'id': f'{owner}/heldout-vqa-followup-{tag}',
        'title': f'Heldout VQA followup {tag}',
        'code_file': 'vqa_followup.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': True,
        'enable_internet': True,
        'dataset_sources': list(dict.fromkeys(dataset_sources)),
        'competition_sources': [],
        'kernel_sources': [],
        'model_sources': [],
    }
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta['id']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', required=True)
    p.add_argument('--owner', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--dataset-source', action='append', default=[])
    p.add_argument('--watchdog-seconds', type=int, default=28800)
    args = p.parse_args()
    kid = build(
        args.destination, owner=args.owner, tag=args.tag,
        dataset_sources=args.dataset_source, watchdog_seconds=args.watchdog_seconds,
    )
    print('built', kid)


if __name__ == '__main__':
    main()
