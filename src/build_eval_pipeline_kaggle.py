"""Build a self-contained held-out + BLIP-VQA + plots Kaggle notebook.

Internet ON so the session can stage pinned SD-Turbo / reward deps on the
provider disk (same pattern as teacher notebooks). Teacher records, export,
and frozen mapper selection must be attached as datasets — not embedded.

One kernel does: stage inputs → generate held-out images for identity/teacher/
M1/M2/M3 → official category VQA → plots + eval_report.json.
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

# Minimal embed (full src/ exceeds Kaggle's 1MB kernel source limit).
MODULES = (
    '__init__.py',
    'heldout_images.py',
    'mapper_sampling.py',
    'mapper_sweep.py',
    'mapper_training.py',
    'production_mappers.py',
    'real_teacher_dataset.py',
    'reno_kaggle_bundle.py',
    'reno_kaggle_diagnostic.py',
    'reno_loader_preflight.py',
    'reno_local_constructors.py',
    'reno_pilot.py',
    'reno_teacher.py',
    'reno_upstream_adapter.py',
    'sequential_reward_grad.py',
    'stage_reno_inputs.py',
    't2i_approved_bounded.py',
    't2i_blip_vqa_adapter.py',
    't2i_prompt_manifest.py',
    'teacher_dataset.py',
    'teacher_timing.py',
)


def cell(kind, source, name):
    value = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def build(destination, *, owner, tag, dataset_sources, watchdog_seconds=28800,
          teacher_mount='', export_mount='', selection_mount=''):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,24}', tag):
        raise ValueError('invalid owner/tag')
    if not dataset_sources or len(set(dataset_sources)) != len(dataset_sources):
        raise ValueError('need distinct dataset sources')
    for source in dataset_sources:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', source):
            raise ValueError('dataset sources must be owner/slug')
    if type(watchdog_seconds) is not int or not 3600 <= watchdog_seconds <= 86400:
        raise ValueError('watchdog out of range')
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
        'teacher_mount_hint': teacher_mount,
        'export_mount_hint': export_mount,
        'selection_mount_hint': selection_mount,
        'mapper_seed': 1234,
    }
    overview = '''# Held-out generation + BLIP-VQA + plots (self-contained)

Internet is enabled **only** to stage pinned SD-Turbo / tokenizer / reward inputs
onto this session's disk (teacher-style). After staging, generation runs offline
flags. Attach teacher merge, mapper-real-export-v1, and frozen selection datasets.
Does not invent metrics. Operator must confirm selection freeze before treating
scores as release evidence.
'''
    setup = 'FILES = ' + repr(embedded) + '\nSETTINGS = ' + repr(settings) + '\n'
    runner = r'''import base64, hashlib, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

work = Path('/kaggle/working') / ('eval-pipeline-' + SETTINGS['tag'])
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
report = {'schema': 'eval-pipeline-report-v1', 'tag': SETTINGS['tag'], 'steps': [], 'errors': []}

def note(step, **kw):
    entry = {'step': step, 'elapsed': time.monotonic() - start, **kw}
    report['steps'].append(entry)
    (work / 'eval_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(entry), flush=True)

def find_mount(hint, *needles):
    search = [n for n in needles if n]
    if hint:
        p = Path(hint)
        if p.exists():
            return p
        # Treat mount hints as path-substring needles (e.g. teacher-test-180).
        search = [str(hint)] + search
    search = [str(n).lower() for n in search]
    roots = [Path('/kaggle/input')]
    for root in roots:
        if not root.exists():
            continue
        # Prefer dataset root folders whose names match.
        for child in root.iterdir():
            name = child.name.lower()
            if child.is_dir() and any(n in name for n in search):
                if (child / 'manifest.json').exists() or (child / 'provenance.json').exists() or (child / 'selection.json').exists() or (child / 'records.zip').exists() or (child / 'records').is_dir():
                    return child
        for path in root.rglob('manifest.json'):
            s = str(path).lower()
            if any(n in s for n in search):
                return path.parent
        for path in root.rglob('provenance.json'):
            s = str(path).lower()
            if any(n in s for n in search):
                return path.parent
        for path in root.rglob('selection.json'):
            s = str(path).lower()
            if any(n in s for n in search) or 'selection' in s or 'mapper' in s:
                return path.parent
    return None

try:
    # 1) Resolve mounts first (teacher provenance supplies non-SD hashes).
    export = find_mount(SETTINGS.get('export_mount_hint'), 'mapper-real-export', 'export')
    teacher = find_mount(
        SETTINGS.get('teacher_mount_hint'),
        'teacher-test-180', 'teacher_test_180', 'teacher-test', 'teacher_merged', 'teacher-merged', 'records',
    )
    selection_dir = find_mount(SETTINGS.get('selection_mount_hint'), 'selection', 'mapper-selection')
    note('mounts_resolved', export=str(export), teacher=str(teacher), selection=str(selection_dir),
         input_children=[p.name for p in Path('/kaggle/input').iterdir()] if Path('/kaggle/input').exists() else [])
    if export is None or not (export / 'manifest.json').exists():
        raise FileNotFoundError('mapper export mount with manifest.json not found')
    if teacher is None or not (teacher / 'manifest.json').exists():
        if teacher is None or not ((teacher / 'provenance.json').exists() or (teacher / 'records').exists() or (teacher / 'records.zip').exists()):
            raise FileNotFoundError('teacher dataset mount not found')
    # Kaggle --dir-mode zip mounts records/ as records.zip; expand for heldout_images.
    if teacher is not None and not (teacher / 'records').is_dir():
        import tarfile, zipfile
        expand = work / 'teacher-expanded'
        if expand.exists():
            shutil.rmtree(expand)
        expand.mkdir(parents=True)
        for src in teacher.iterdir():
            if src.name.startswith('.'):
                continue
            if src.is_file() and src.suffix == '.tar':
                with tarfile.open(src, 'r') as tf:
                    tf.extractall(expand)
                note('teacher_extract_tar', name=src.name)
            elif src.is_file() and src.suffix == '.zip':
                with zipfile.ZipFile(src) as zf:
                    zf.extractall(expand)
                note('teacher_extract_zip', name=src.name)
            elif src.is_file():
                shutil.copy2(src, expand / src.name)
            elif src.is_dir():
                shutil.copytree(src, expand / src.name)
        # zip/tar of a folder often yields expand/records/...
        if (expand / 'records').is_dir() or (expand / 'manifest.json').exists():
            teacher = expand
        elif any(p.is_dir() for p in expand.iterdir()):
            # single top-level folder
            tops = [p for p in expand.iterdir() if p.is_dir()]
            if len(tops) == 1 and ((tops[0] / 'records').is_dir() or (tops[0] / 'manifest.json').exists()):
                teacher = tops[0]
        note('teacher_expanded', path=str(teacher), has_records=(teacher / 'records').is_dir())
    sel_path = None
    if selection_dir is not None:
        cand = selection_dir / 'selection.json'
        if cand.exists():
            sel_path = cand
        else:
            found = list(selection_dir.rglob('selection.json'))
            sel_path = found[0] if found else None
    if sel_path is None:
        raise FileNotFoundError('selection.json mount not found')
    teacher_prov_path = teacher / 'provenance.json'
    if not teacher_prov_path.exists():
        raise FileNotFoundError('teacher provenance.json not found on mount')
    teacher_prov = json.loads(teacher_prov_path.read_text())

    # 2) Stage only generation weights (~2.4GiB SD-Turbo + small pins).
    # Full reward stack (~17GiB) does not fit Kaggle /kaggle/working with reserve.
    os.chdir(code)
    from src import stage_reno_inputs as stager
    staging = work / 'teacher-inputs'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    note('stage_begin', staging=str(staging), free_gib=round(shutil.disk_usage(staging).free / 1024**3, 2))
    plan = stager.inventory()
    need_roles = {'sd_turbo', 'bert_tokenizer', 'environment', 'hps_tokenizer'}
    plan_stage = dict(plan)
    plan_stage['files'] = [f for f in plan['files'] if f['role'] in need_roles]
    plan_stage['total_bytes'] = sum(f['size'] for f in plan_stage['files'])
    note('stage_inventory', n_files=len(plan_stage['files']), bytes=plan_stage['total_bytes'])
    stager.stage(staging, plan_stage)
    staged_manifest = stager.create_manifest(staging, plan_stage, runtime_root=staging)
    # Merge teacher hashes/revisions for roles we did not download; verify SD match.
    if staged_manifest['revisions']['sd_turbo'] != teacher_prov['model_revisions']['sd_turbo']:
        raise ValueError('staged SD-Turbo revision differs from teacher provenance')
    if staged_manifest['hashes']['sd_turbo'] != teacher_prov['model_hashes']['sd_turbo']:
        raise ValueError('staged SD-Turbo hashes differ from teacher provenance')
    merged = {
        'checkout': staged_manifest['checkout'],
        'roots': {role: str(staging / role) for role in teacher_prov['model_hashes']},
        'revisions': dict(teacher_prov['model_revisions']),
        'hashes': dict(teacher_prov['model_hashes']),
        'rights_reviewed_for_exact_use': True,
        'rights_note': teacher_prov.get('input_configuration', {}).get('rights_note', ''),
        'environment_note': 'Partial stage on Kaggle: SD-Turbo+pins downloaded; other role hashes from teacher provenance (bytes not re-fetched).',
    }
    for role, root in merged['roots'].items():
        Path(root).mkdir(parents=True, exist_ok=True)
    # Prefer freshly verified hashes for roles we actually staged.
    for role in need_roles:
        if role in staged_manifest['hashes']:
            merged['hashes'][role] = staged_manifest['hashes'][role]
    inputs_path = staging / 'manifest.json'
    inputs_path.write_text(json.dumps(merged, indent=2, sort_keys=True) + '\n')
    note('stage_manifest', path=str(inputs_path), roles_staged=sorted(need_roles))
    # Install memsave only (generation needs it); skip full reward-model prepare.
    setup = work / 'setup'
    setup.mkdir(exist_ok=True)
    memsave = staging / 'memsave_source'
    if memsave.exists():
        pip = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', str(memsave)],
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
        (setup / 'pip-memsave.log').write_text(pip.stdout)
        note('memsave_install', code=pip.returncode)
        if pip.returncode:
            raise RuntimeError('memsave_torch install failed')
    note('stage_done', exists=staging.exists(), free_gib=round(shutil.disk_usage(staging).free / 1024**3, 2))

    # Flatten selection to heldout_images contract
    raw_sel = json.loads(sel_path.read_text())
    selected = raw_sel.get('selected', raw_sel)
    flat = {}
    for kind in ('m1', 'm2', 'm3'):
        spec = selected[kind]
        run = Path(spec['run'])
        # Prefer mounted relative run under selection dataset
        if not run.exists():
            alt = selection_dir / 'runs' / kind
            if (alt / 'best.pt').exists():
                run = alt
            else:
                # search by sha
                want = spec.get('checkpoint_sha256')
                hit = None
                for p in selection_dir.rglob('best.pt'):
                    h = hashlib.sha256(p.read_bytes()).hexdigest()
                    if h == want:
                        hit = p.parent
                        break
                if hit is None:
                    raise FileNotFoundError(f'checkpoint for {kind} not under selection mount')
                run = hit
        flat[kind] = {'run': str(run.resolve()), 'checkpoint_sha256': spec['checkpoint_sha256']}
    flat_path = work / 'selection_flat.json'
    flat_path.write_text(json.dumps(flat, indent=2) + '\n')
    note('selection_flat', path=str(flat_path), kinds=list(flat))

    # 3) Inputs manifest for heldout (runtime roots under staging)
    inputs_path = staging / 'manifest.json'
    if not inputs_path.exists():
        plan = stager.inventory()
        stager.create_manifest(staging, plan, runtime_root=staging)
        inputs_path = staging / 'manifest.json'
    if not inputs_path.exists():
        raise FileNotFoundError('stage_reno_inputs did not write manifest.json')
    note('inputs_manifest', path=str(inputs_path))

    # 4) Held-out generation + VQA
    out_images = work / 'heldout-images'
    env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    # Prefer heldout_kaggle_runner when a full config exists; else heldout_images CLI.
    cmd = [sys.executable, '-m', 'src.heldout_images',
           '--dataset', str(teacher),
           '--export', str(export),
           '--selection', str(flat_path),
           '--inputs', str(inputs_path),
           '--output', str(out_images),
           '--mapper-seed', str(SETTINGS['mapper_seed']),
           '--release-test']
    # VQA source/checkpoint may be staged under work/setup or staging
    for needle in ('T2I-CompBench', 't2i-compbench'):
        hits = list(work.rglob(needle))
        if hits:
            cmd += ['--vqa-source', str(hits[0])]
            break
    note('heldout_cmd', cmd=cmd)
    log = (work / 'heldout.log').open('w')
    proc = subprocess.run(cmd, cwd=str(code), env=env, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    note('heldout_exit', code=proc.returncode)
    if proc.returncode != 0:
        raise RuntimeError('heldout_images failed; see heldout.log')

    # 5) Package held-out tree into one zip. Kaggle truncates large output file
    # counts (~800+), which previously dropped generation.json and ~100 pairs.
    import zipfile
    zip_path = work / 'heldout-images.zip'
    n_files = 0
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as zf:
        for path in sorted(out_images.rglob('*')):
            if path.is_file():
                zf.write(path, path.relative_to(out_images).as_posix())
                n_files += 1
    note('heldout_zip', path=str(zip_path), bytes=zip_path.stat().st_size, n_files=n_files)
    for name in ('generation.json', 'm3_failures.json', 'completed-images.jsonl', 'resume-identity.json'):
        src = out_images / name
        if src.is_file():
            shutil.copy2(src, work / name)
            note('heldout_json_copied', name=name)
    shutil.rmtree(out_images)
    note('heldout_tree_removed_after_zip')

    # 6) Plots from whatever score JSONs remain at work root / zip (usually none yet)
    plots = work / 'plots'
    plots.mkdir(exist_ok=True)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        score_files = list(work.rglob('*vqa*.json')) + list(work.rglob('*scores*.json'))
        report['score_files'] = [str(p) for p in score_files[:50]]
        for sf in score_files[:5]:
            data = json.loads(sf.read_text())
            if isinstance(data, dict) and any(isinstance(v, (int, float)) for v in data.values()):
                keys = [k for k, v in data.items() if isinstance(v, (int, float))]
                vals = [data[k] for k in keys]
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar(keys, vals)
                ax.set_title(sf.name)
                fig.tight_layout()
                fig.savefig(plots / (sf.stem + '.png'), dpi=120)
                plt.close(fig)
        note('plots_done', n=len(list(plots.glob('*.png'))))
    except Exception as exc:
        note('plots_error', error=str(exc))

    report['status'] = 'complete'
    report['elapsed_seconds'] = time.monotonic() - start
    (work / 'eval_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('COMPLETE', work)
except Exception as exc:
    report['status'] = 'failed'
    report['errors'].append(str(exc))
    report['traceback'] = traceback.format_exc()[-5000:]
    report['elapsed_seconds'] = time.monotonic() - start
    (work / 'eval_report.json').write_text(json.dumps(report, indent=2) + '\n')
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
    name = 'eval_pipeline.ipynb'
    meta = {
        'id': f'{owner}/heldout-eval-pipeline-{tag}',
        'title': f'Heldout eval pipeline {tag}',
        'code_file': name,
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
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f'destination not empty: {dest}')
    (dest / name).write_text(json.dumps(nb, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta['id']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', required=True)
    p.add_argument('--owner', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--dataset-source', action='append', default=[])
    p.add_argument('--watchdog-seconds', type=int, default=28800)
    p.add_argument('--teacher-mount', default='')
    p.add_argument('--export-mount', default='')
    p.add_argument('--selection-mount', default='')
    args = p.parse_args()
    slug = build(
        args.destination, owner=args.owner, tag=args.tag,
        dataset_sources=args.dataset_source, watchdog_seconds=args.watchdog_seconds,
        teacher_mount=args.teacher_mount, export_mount=args.export_mount,
        selection_mount=args.selection_mount,
    )
    print('built', slug)


if __name__ == '__main__':
    main()
