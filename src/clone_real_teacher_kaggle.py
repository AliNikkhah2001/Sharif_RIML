"""Clone a pulled teacher notebook for an unsubmitted continuation.

This does not regenerate embedded files or submit a job. Keep the complete prior
output separately: the original embedded restore routine controls what it copies.
The mount must point to the extracted prior dataset directory, not its zip.
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import json
import re
import shutil
from pathlib import Path, PurePosixPath


SOURCE_RE = re.compile(r"[a-zA-Z0-9_-]+/[a-z0-9]+(?:-[a-z0-9]+)*\Z")
TAG_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
REQUIRED = {'FILES', 'MODE', 'SPLIT_DESIGN', 'SPLITS', 'WALL_SECONDS',
            'SHARD_INDEX', 'SHARD_COUNT', 'RUN_TAG', 'RESUME_MOUNT'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def has_sensitive_key(value):
    if isinstance(value, dict):
        return any(re.search(r'password|secret|credential|api.?key|token', str(key), re.I)
                   or has_sensitive_key(item) for key, item in value.items())
    if isinstance(value, list):
        return any(has_sensitive_key(item) for item in value)
    return False


def source_text(cell):
    text = cell.get('source')
    if isinstance(text, str):
        return text
    if isinstance(text, list) and all(isinstance(x, str) for x in text):
        return ''.join(text)
    raise ValueError('invalid notebook cell source')


def read_setup(notebook):
    matches = [cell for cell in notebook.get('cells', []) if cell.get('id') == 'embedded' and cell.get('cell_type') == 'code']
    if len(matches) != 1:
        raise ValueError('expected exactly one embedded setup cell')
    cell = matches[0]
    text = source_text(cell)
    tree = ast.parse(text)
    values, nodes = {}, {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise ValueError('setup must contain only simple literal assignments')
        key = node.targets[0].id
        if key in values:
            raise ValueError('duplicate setup assignment: ' + key)
        values[key] = ast.literal_eval(node.value)
        nodes[key] = node
    if not REQUIRED <= values.keys():
        raise ValueError('missing required teacher setup assignment')
    files_node = nodes['FILES'].value
    if not isinstance(files_node, ast.Dict) or len(values['FILES']) != len(files_node.keys):
        raise ValueError('invalid or duplicate embedded file keys')
    files = values['FILES']
    if not isinstance(files, dict) or not {'real_teacher_dataset.py', 'manifest.json', 'plan.json'} <= files.keys():
        raise ValueError('missing embedded teacher files')
    hashes = {}
    for name, item in files.items():
        if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
            raise ValueError('unsafe embedded filename')
        if not isinstance(item, dict) or set(item) != {'data', 'sha256'}:
            raise ValueError('invalid embedded file envelope')
        try:
            raw = base64.b64decode(item['data'], validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError('invalid embedded base64') from exc
        actual = digest(raw)
        if item['sha256'] != actual:
            raise ValueError('embedded digest mismatch: ' + name)
        hashes[name] = actual
    if (type(values['SHARD_INDEX']) is not int or type(values['SHARD_COUNT']) is not int or
            not 0 <= values['SHARD_INDEX'] < values['SHARD_COUNT']):
        raise ValueError('invalid shard identity')
    if not isinstance(values['RUN_TAG'], str) or not TAG_RE.fullmatch(values['RUN_TAG']):
        raise ValueError('invalid original run tag')
    runs = [c for c in notebook['cells'] if c.get('id') == 'run' and c.get('cell_type') == 'code']
    if len(runs) != 1 or 'restore_shard(RESUME_MOUNT' not in source_text(runs[0]):
        raise ValueError('unsupported runner: expected original resume-capable runner')
    return cell, text, nodes, values, hashes


def clone(source_dir, destination, provenance_dir, *, run_tag, resume_mount, kernel_source, original_output):
    source_dir, destination, provenance_dir, original_output = map(Path, (source_dir, destination, provenance_dir, original_output))
    if original_output.is_symlink() or not original_output.is_dir():
        raise ValueError('original output must be an existing directory')
    if not any(original_output.iterdir()):
        raise ValueError('original output directory is empty')
    for path in original_output.rglob('*'):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError('original output contains symlinks or special files')
    if not isinstance(run_tag, str) or not TAG_RE.fullmatch(run_tag) or len(run_tag) > 20:
        raise ValueError('run tag must be 1-20 lowercase letters, digits or internal hyphens')
    if not isinstance(kernel_source, str) or not SOURCE_RE.fullmatch(kernel_source):
        raise ValueError('kernel source must be owner/lowercase-slug')
    mount = PurePosixPath(resume_mount)
    if not resume_mount.startswith('/kaggle/input/') or '..' in mount.parts or mount == PurePosixPath('/kaggle/input'):
        raise ValueError('mount must be an absolute dataset directory below /kaggle/input')
    if any(p.exists() for p in (destination, provenance_dir)):
        raise FileExistsError('destination and provenance directories must not already exist')
    resolved = [p.resolve() for p in (source_dir, destination, provenance_dir, original_output)]
    if any(a == b or a in b.parents or b in a.parents for i, a in enumerate(resolved) for b in resolved[i + 1:]):
        raise ValueError('source, destination and provenance directories must be separate')
    metadata_raw = (source_dir / 'kernel-metadata.json').read_bytes()
    metadata = json.loads(metadata_raw)
    code_file = metadata.get('code_file')
    if not isinstance(code_file, str) or Path(code_file).name != code_file or not code_file.endswith('.ipynb'):
        raise ValueError('unsafe or missing notebook filename')
    if metadata.get('id') != kernel_source:
        raise ValueError('kernel source must match the pulled notebook id')
    if metadata.get('kernel_type') != 'notebook' or metadata.get('language') != 'python':
        raise ValueError('expected a Python notebook kernel')
    raw = (source_dir / code_file).read_bytes()
    notebook = json.loads(raw)
    if notebook.get('nbformat') != 4:
        raise ValueError('expected notebook format 4')
    for cell in notebook.get('cells', []):
        if cell.get('cell_type') == 'code' and (cell.get('outputs') or cell.get('execution_count') is not None):
            raise ValueError('pulled notebook contains outputs or execution counts; inspect and remove sensitive outputs separately')
    setup, text, nodes, values, hashes = read_setup(notebook)
    if values['RUN_TAG'] == run_tag:
        raise ValueError('run tag must differ from original')
    owner = kernel_source.split('/')[0]
    slug = f"reno-teacher-{run_tag}-{values['SHARD_INDEX']}-of-{values['SHARD_COUNT']}"
    title = slug.replace('-', ' ').title()
    if len(slug) > 50 or not 6 <= len(title) <= 50:
        raise ValueError('generated Kaggle title/slug exceeds supported length')
    if f'{owner}/{slug}' == kernel_source:
        raise ValueError('new kernel id must differ from original')
    lines = text.splitlines(keepends=True)
    for key, value in sorted((('RUN_TAG', run_tag), ('RESUME_MOUNT', resume_mount)),
                             key=lambda pair: nodes[pair[0]].lineno, reverse=True):
        node = nodes[key]
        if node.lineno != node.end_lineno:
            raise ValueError('run tag and mount must be single-line assignments')
        old_line = lines[node.lineno - 1]
        if not re.fullmatch(rf"{key}\s*=\s*.*(?:\n)?", old_line):
            raise ValueError('unsupported assignment layout')
        lines[node.lineno - 1] = f'{key} = {value!r}' + ('\n' if old_line.endswith('\n') else '')
    new_text = ''.join(lines)
    setup['source'] = new_text if isinstance(setup['source'], str) else new_text.splitlines(keepends=True)
    # Upgrade run cell for live tqdm/status polling without touching embedded .py hashes.
    try:
        from .build_real_teacher_kaggle import teacher_run_cell_source
    except ImportError:
        from build_real_teacher_kaggle import teacher_run_cell_source
    run_cells = [c for c in notebook['cells'] if c.get('id') == 'run' and c.get('cell_type') == 'code']
    run_src = teacher_run_cell_source()
    if 'restore_shard(RESUME_MOUNT' not in run_src:
        raise ValueError('progress runner missing resume hook')
    run_cells[0]['source'] = run_src.splitlines(keepends=True)
    run_cells[0]['outputs'] = []
    run_cells[0]['execution_count'] = None
    _, _, _, after, after_hashes = read_setup(notebook)
    expected = copy.deepcopy(values)
    expected.update(RUN_TAG=run_tag, RESUME_MOUNT=resume_mount)
    if after != expected or after_hashes != hashes:
        raise AssertionError('clone changed original setup beyond allowed fields')
    cloned_metadata = copy.deepcopy(metadata)
    # A pulled id_no identifies the old notebook and must never be reused for a new kernel.
    cloned_metadata.pop('id_no', None)
    cloned_metadata.update(id=f'{owner}/{slug}', title=title, kernel_sources=[kernel_source])
    if metadata.get('dataset_sources') or metadata.get('kernel_sources'):
        raise ValueError('original attachments require manual provenance review')
    # Reject metadata secret fields rather than copying credentials into the new bundle.
    if has_sensitive_key(metadata):
        raise ValueError('sensitive-looking metadata field; inspect original manually')
    provenance_dir.mkdir(parents=True, exist_ok=False)
    (provenance_dir / code_file).write_bytes(raw)
    (provenance_dir / 'kernel-metadata.json').write_bytes(metadata_raw)
    shutil.copytree(original_output, provenance_dir / 'original-output')
    output_hashes = {str(p.relative_to(original_output)): file_digest(p)
                     for p in original_output.rglob('*') if p.is_file()}
    for name, expected_hash in output_hashes.items():
        if file_digest(provenance_dir / 'original-output' / name) != expected_hash:
            raise IOError('original output copy failed verification: ' + name)
    report = {'original_notebook_sha256': digest(raw), 'original_metadata_sha256': digest(metadata_raw),
              'original_kernel': kernel_source, 'new_kernel': cloned_metadata['id'],
              'embedded_sha256': hashes, 'original_output_sha256': output_hashes,
              'original_run_tag': values['RUN_TAG'], 'new_run_tag': run_tag,
              'resume_mount': resume_mount,
              'retention_note': 'Retain all original outputs separately; the unchanged original restore routine may omit or overwrite partial evidence and other files.'}
    (provenance_dir / 'clone-report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    destination.mkdir(parents=True, exist_ok=False)
    (destination / code_file).write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (destination / 'kernel-metadata.json').write_text(json.dumps(cloned_metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', required=True, type=Path, help='directory containing original pulled notebook and metadata')
    parser.add_argument('--destination', required=True, type=Path, help='new Kaggle notebook directory; must not exist')
    parser.add_argument('--provenance-dir', required=True, type=Path, help='separate new directory for exact original source and hashes')
    parser.add_argument('--original-output', required=True, type=Path, help='complete downloaded original output directory to preserve separately')
    parser.add_argument('--run-tag', required=True, help='new, globally unique tag; check Kaggle before use')
    parser.add_argument('--resume-mount', required=True, help='exact prior extracted dataset path under /kaggle/input')
    parser.add_argument('--kernel-source', required=True, help='original kernel owner/slug')
    args = parser.parse_args()
    print(json.dumps(clone(args.source_dir, args.destination, args.provenance_dir, run_tag=args.run_tag,
                           resume_mount=args.resume_mount, kernel_source=args.kernel_source,
                           original_output=args.original_output), indent=2))


if __name__ == '__main__':
    main()
