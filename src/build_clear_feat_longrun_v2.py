#!/usr/bin/env python3
"""Rebuild Lane-B clear_feat_longrun notebooks (meysam + cyrus) with resilience fixes.

- Embed .py sources + kernel-metadata.json into the ipynb
- Failure-budget extra-seed loop (no disk-filling retry storm)
- HF cache → /kaggle/tmp; disk free gate
- Mid-run slim dataset backup helper (optional secrets)

Not Equal-cat.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "notebooks/kaggle_clear_feat_longrun"
EMBED_NAMES = (
    "short_reno_gate_entry.py",
    "clear_feat_wins_entry.py",
    "reno_teacher.py",
    "sequential_reward_grad.py",
    "requirements-kaggle.txt",
    "kernel-metadata.json",
)


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _cell(md: bool, source: str) -> dict:
    return {
        "cell_type": "markdown" if md else "code",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def _embed_map(folder: Path) -> dict[str, str]:
    out = {}
    for name in EMBED_NAMES:
        p = folder / name
        if not p.is_file():
            raise FileNotFoundError(p)
        out[name] = _b64(p)
    return out


OVERVIEW = """# RIML Clear-Feat Long Run v2 (≥10h) — resilient

Lane-B production notebook. **Not Equal-cat** (sealed 0.6135 untouched).

## What failed last time (2026-12-03)
A missing `/kaggle/working/kernel-metadata.json` assert threw in &lt;1s inside
`while remaining() > 900`, writing **~437k** empty round folders until
`OSError: [Errno 28] No space left on device`. No PNGs/checkpoints survived.

## v2 guards
- Materialize **kernel-metadata.json** + synthesize if absent
- **MAX_CONSECUTIVE_FAILS=3** + backoff; never mkdir a round dir on instant fail spam
- HF cache under `/kaggle/tmp`; refuse start if working free &lt; 3 GiB
- One compact `checkpoints/status.json`; optional slim `kaggle datasets version`
- Heartbeat prints; REPORT.md even on partial
- **Stable `RIML_WORK_DIR=/kaggle/working`** + reuse loaded models on extra rounds
  (2026-12-03 COMPLETE early: nested `round_XX` work dir → `unexpected source
  for RewardStableDiffusion` / failure budget stop with ~9.7h left)

## Accounts
Push **two** copies (separate GPU quotas): cyrus + meysam. Same code, different metadata `id`.
"""


def build_notebook(folder: Path, *, kernel_id: str, title: str, ckpt_dataset: str) -> dict:
    # Ensure metadata matches this account before embed.
    meta = {
        "id": kernel_id,
        "title": title,
        "code_file": "clear_feat_longrun.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [ckpt_dataset] if ckpt_dataset else [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    embedded = _embed_map(folder)
    embed_json = json.dumps(embedded, separators=(",", ":"))

    cells = []
    cells.append(_cell(True, OVERVIEW))
    cells.append(_cell(True, "## 0. Config, disk gate, wall clock"))
    cells.append(
        _cell(
            False,
            f"""import os, json, time, shutil, traceback, base64, subprocess
from pathlib import Path
from datetime import datetime, timezone

WALL_HOURS = float(os.environ.get('RIML_WALL_HOURS', '10'))
WALL_SECONDS = int(WALL_HOURS * 3600)
MAX_CONSECUTIVE_FAILS = int(os.environ.get('RIML_MAX_CONSECUTIVE_FAILS', '3'))
MAX_ROUNDS = int(os.environ.get('RIML_MAX_ROUNDS', '24'))
OUT = Path('/kaggle/working/clear_feat_longrun')
for p in [OUT, OUT/'checkpoints', OUT/'figures', OUT/'images', OUT/'src', OUT/'ckpt_upload']:
    p.mkdir(parents=True, exist_ok=True)

# Durable artifacts only under OUT; caches off working.
os.environ.setdefault('RIML_GATE_MULTISEED_K', '4')
os.environ['RIML_GATE_OUT'] = str(OUT)
os.environ.setdefault('HF_HOME', '/kaggle/tmp/riml-hf-cache')
os.environ.setdefault('HUGGINGFACE_HUB_CACHE', '/kaggle/tmp/riml-hf-cache/hub')
os.environ.setdefault('TRANSFORMERS_CACHE', '/kaggle/tmp/riml-hf-cache/hub')
os.environ.setdefault('RIML_CLEAR_FEAT_KERNEL_ID', {kernel_id!r})

START = time.monotonic()
deadline = START + WALL_SECONDS

def remaining():
    return max(0.0, deadline - time.monotonic())

def disk_free_gb(path='/kaggle/working'):
    u = shutil.disk_usage(path)
    return u.free / (1024**3)

def file_count(path: Path) -> int:
    n = 0
    for _root, _dirs, files in os.walk(path):
        n += len(files)
        if n > 200000:
            break
    return n

PROGRESS = OUT/'progress.jsonl'
TB_DIR = OUT/'tb'
TB_DIR.mkdir(parents=True, exist_ok=True)
_tb = None
_tb_step = 0
def _tb_writer():
    global _tb
    if _tb is not None:
        return _tb
    try:
        from torch.utils.tensorboard import SummaryWriter
        _tb = SummaryWriter(log_dir=str(TB_DIR))
        print('tensorboard_logdir', TB_DIR, flush=True)
    except Exception as exc:
        print('tensorboard_unavailable', type(exc).__name__, flush=True)
        _tb = False
    return _tb
def log_progress(event, **kw):
    global _tb_step
    row={{'ts': datetime.now(timezone.utc).isoformat(), 'event': event,
          'remaining_h': remaining()/3600, 'disk_free_gb': round(disk_free_gb(),2), **kw}}
    with PROGRESS.open('a') as f: f.write(json.dumps(row)+'\\n')
    print(json.dumps(row), flush=True)
    w = _tb_writer()
    if w:
        _tb_step += 1
        w.add_scalar('time/remaining_h', float(row['remaining_h']), _tb_step)
        w.add_scalar('disk/free_gb', float(row['disk_free_gb']), _tb_step)
        if 'consecutive_fails' in kw:
            w.add_scalar('run/consecutive_fails', float(kw['consecutive_fails']), _tb_step)
        if 'round' in kw:
            w.add_scalar('run/round', float(kw['round']), _tb_step)
        if 'ok' in kw:
            w.add_scalar('run/baseline_ok', 1.0 if kw['ok'] else 0.0, _tb_step)
        w.flush()

free = disk_free_gb()
log_progress('config', wall_hours=WALL_HOURS, out=str(OUT), free_gb=free)
if free < 3.0:
    raise SystemExit(f'refuse_start: /kaggle/working free {{free:.2f}} GiB < 3')
""",
        )
    )
    cells.append(_cell(True, "## 1. Materialize embedded sources (+ kernel-metadata.json)"))
    cells.append(
        _cell(
            False,
            f"""EMBEDDED = json.loads(r\"\"\"{embed_json}\"\"\")
WORKDIR = Path('/kaggle/working')
for name, b64 in EMBEDDED.items():
    raw = base64.b64decode(b64)
    for dest in [WORKDIR/name, OUT/'src'/name]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    print('wrote', name, 'sha256', __import__('hashlib').sha256(raw).hexdigest()[:16])
# Always ensure metadata at working root (Lane-B v1 died without this file).
meta_path = WORKDIR/'kernel-metadata.json'
assert meta_path.is_file(), 'kernel-metadata.json missing after materialize'
print('n_embedded', len(EMBEDDED), 'meta', meta_path)
""",
        )
    )
    cells.append(_cell(True, "## 2. Resume compact checkpoint (optional input dataset)"))
    slug = ckpt_dataset.split("/")[-1] if ckpt_dataset else ""
    cells.append(
        _cell(
            False,
            f"""CKPT = OUT/'checkpoints'
status_path = CKPT/'status.json'
resume = None
candidates = []
slug = {slug!r}
if slug:
    candidates += [
        Path(f'/kaggle/input/{{slug}}/status.json'),
        Path(f'/kaggle/input/{{slug}}/checkpoints/status.json'),
    ]
candidates.append(status_path)
for c in candidates:
    if c.is_file():
        resume = c
        break
if resume:
    status = json.loads(resume.read_text())
    print('resumed_from', resume)
else:
    status = {{'schema':'clear-feat-ckpt-v2','completed':[],'rounds':0,'consecutive_fails':0,'not_equal_cat_blip':True}}
status.setdefault('schema','clear-feat-ckpt-v2')
status.setdefault('consecutive_fails',0)
status_path.write_text(json.dumps(status, indent=2)+'\\n')
print('n_completed', len(status.get('completed',[])), 'rounds', status.get('rounds'))
""",
        )
    )
    cells.append(_cell(True, "## 3. Baseline clear-feat joint ReNO (fail closed, once)"))
    cells.append(
        _cell(
            False,
            """import sys, torch
sys.path.insert(0, str(OUT/'src'))
sys.path.insert(0, str(Path('/kaggle/working').resolve()))
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
if not torch.cuda.is_available():
    raise SystemExit('Enable GPU T4 then Save & Run All')

import short_reno_gate_entry as gate
import clear_feat_wins_entry as cfe
# Pin ReNO/memsave checkout root so round_XX GATE_OUT does not nest work dirs.
os.environ['RIML_WORK_DIR'] = '/kaggle/working'
os.environ['RIML_SEED_OFFSET'] = '0'
gate.WALL_SECONDS = int(remaining())
os.environ['RIML_GATE_OUT'] = str(OUT)
baseline_ok = False
try:
    cfe.main()
    baseline_ok = True
    print('baseline_finished', flush=True)
except SystemExit as e:
    code = getattr(e, 'code', None)
    print('baseline_systemexit', code, flush=True)
    if code in (0, None):
        baseline_ok = True
        print('baseline_finished', flush=True)
except Exception:
    (OUT/'baseline_traceback.txt').write_text(traceback.format_exc())
    print('baseline_failed', flush=True)
    status['consecutive_fails'] = int(status.get('consecutive_fails',0)) + 1
log_progress('baseline_done', ok=baseline_ok, consecutive_fails=status.get('consecutive_fails'))
status_path.write_text(json.dumps(status, indent=2)+'\\n')
if not baseline_ok and status.get('consecutive_fails',0) >= MAX_CONSECUTIVE_FAILS:
    raise SystemExit('baseline failed; refusing retry storm — fix notebook before burning more GPU')
""",
        )
    )
    cells.append(_cell(True, "## 4. Extra seed rounds with failure budget (no disk storm)"))
    cells.append(
        _cell(
            False,
            """round_i = int(status.get('rounds', 0))
consecutive_fails = int(status.get('consecutive_fails', 0))
while remaining() > 900 and consecutive_fails < MAX_CONSECUTIVE_FAILS and round_i < MAX_ROUNDS:
    if disk_free_gb() < 2.0 or file_count(Path('/kaggle/working')) > 50000:
        log_progress('abort_disk', free=disk_free_gb(), files=file_count(Path('/kaggle/working')))
        break
    round_i += 1
    status['rounds'] = round_i
    offset = 10007 * round_i
    os.environ['RIML_SEED_OFFSET'] = str(offset)
    cfe.gate.WALL_SECONDS = int(remaining())
    # Only create round dir AFTER we intend a real run; on failure do not leave thousands of dirs.
    round_out = OUT / f'round_{round_i:02d}'
    os.environ['RIML_WORK_DIR'] = '/kaggle/working'
    os.environ['RIML_GATE_OUT'] = str(round_out)
    print(f'=== round {round_i} remaining_h={remaining()/3600:.2f} fails={consecutive_fails} ===', flush=True)
    try:
        round_out.mkdir(exist_ok=True)
        cfe.main()
        consecutive_fails = 0
        print(f'round_{round_i:02d}_ok reuse_or_fresh', flush=True)
        # slim mid-run backup: copy latest scores/images pointers into ckpt_upload
        upload = OUT/'ckpt_upload'
        upload.mkdir(exist_ok=True)
        if (round_out/'scores.json').is_file():
            shutil.copy2(round_out/'scores.json', upload/'scores_latest.json')
        shutil.copy2(status_path, upload/'status.json')
        _ckpt_id = os.environ.get('RIML_CKPT_DATASET_ID') or __CKPT_DATASET_DEFAULT__
        (upload/'dataset-metadata.json').write_text(json.dumps({
            'title': 'RIML clear-feat ckpt',
            'id': _ckpt_id,
            'licenses': [{'name': 'CC0-1.0'}],
        }, indent=2))
        # Optional: requires kaggle.json in env / secrets. Never crash the run if absent.
        if os.environ.get('RIML_ENABLE_DATASET_VERSION') == '1':
            try:
                subprocess.run(['kaggle','datasets','version','-p',str(upload),'-m',f'round {round_i}'],
                               check=False, timeout=600)
            except Exception as exc:
                print('dataset_version_skip', type(exc).__name__, flush=True)
    except SystemExit as e:
        code = getattr(e, 'code', None)
        if code in (0, None):
            consecutive_fails = 0
            print(f'round_{round_i:02d}_systemexit0_ok', flush=True)
        else:
            consecutive_fails += 1
            (OUT/f'round_{round_i:02d}_traceback.txt').write_text(f'SystemExit {code!r}\\n')
            print(f'round_{round_i:02d}_systemexit', code, flush=True)
            time.sleep(min(60, 2 ** min(consecutive_fails, 5)))
    except Exception:
        consecutive_fails += 1
        tb = traceback.format_exc()
        (OUT/f'round_{round_i:02d}_traceback.txt').write_text(tb)
        print(f'round_{round_i:02d}_failed', tb[-1200:], flush=True)
        # backoff so a sub-second assert cannot burn disk/file-count
        time.sleep(min(60, 2 ** min(consecutive_fails, 5)))
    status['consecutive_fails'] = consecutive_fails
    status_path.write_text(json.dumps(status, indent=2)+'\\n')
    shutil.copy2(status_path, Path('/kaggle/working/clear_feat_status.json'))
    log_progress('round_done', round=round_i, consecutive_fails=consecutive_fails)
print('rounds_done', round_i, 'consecutive_fails', consecutive_fails, 'remaining_h', remaining()/3600)
if consecutive_fails >= MAX_CONSECUTIVE_FAILS:
    print('STOP: failure budget exhausted — leaving partial checkpoints for download', flush=True)
""".replace("__CKPT_DATASET_DEFAULT__", repr(ckpt_dataset or "user/riml-clear-feat-ckpt-v1")),
        )
    )
    cells.append(_cell(True, "## 5. Figures + REPORT.md (always)"))
    cells.append(
        _cell(
            False,
            """from PIL import Image
fig = OUT/'figures'; fig.mkdir(exist_ok=True)
report = [
  '# Clear-feat longrun REPORT v2', '',
  f\"wall_hours={WALL_HOURS}\", f\"rounds={status.get('rounds')}\",
  f\"consecutive_fails={status.get('consecutive_fails')}\",
  f\"n_completed={len(status.get('completed',[]))}\",
  f\"disk_free_gb={disk_free_gb():.2f}\", '',
  '## Honesty', 'not_equal_cat_blip: true — does not clear sealed Equal-cat 0.6135.', '',
  '## Resilience', 'failure_budget + metadata materialize + HF tmp cache (2026-12-04 autopsy).', ''
]
cands = list(OUT.glob('**/*best*.png'))[:12]
for i, bp in enumerate(cands[:8]):
    try:
        Image.open(bp).convert('RGB').save(fig/f'sample_best_{i:02d}.png')
        report.append(f'- sample {bp}')
    except Exception as e:
        report.append(f'- skip {bp}: {e}')
try:
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]
    if PROGRESS.is_file():
        for line in PROGRESS.read_text().splitlines():
            if line.strip(): rows.append(json.loads(line))
    if rows:
        xs=list(range(len(rows))); ys=[r.get('remaining_h') for r in rows]
        plt.figure(figsize=(6,3)); plt.plot(xs, ys); plt.xlabel('event'); plt.ylabel('remaining_h')
        plt.tight_layout(); plt.savefig(fig/'remaining_hours.png'); plt.close()
        report.append('- figures/remaining_hours.png')
except Exception as e:
    report.append(f'- plot_skip: {e}')
(OUT/'REPORT.md').write_text('\\n'.join(report)+'\\n')
print('wrote', OUT/'REPORT.md', 'n_samples', len(cands), flush=True)
""",
        )
    )
    cells.append(_cell(True, "## 6. Final checkpoint"))
    cells.append(
        _cell(
            False,
            """status['finished_at']=datetime.now(timezone.utc).isoformat()
status['remaining_seconds']=remaining()
status_path.write_text(json.dumps(status, indent=2)+'\\n')
shutil.copy2(status_path, Path('/kaggle/working/clear_feat_status.json'))
log_progress('final_checkpoint', rounds=status.get('rounds'), fails=status.get('consecutive_fails'))
print(json.dumps({k:status[k] for k in status if k!='completed'}, indent=2))
print('DOWNLOAD: clear_feat_longrun/ (REPORT, figures, scores, images, checkpoints)')
print('OPTIONAL: New Dataset from ckpt_upload/ or set RIML_ENABLE_DATASET_VERSION=1')
""",
        )
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    # strip trailing newlines quirk: last line may need empty
    for c in nb["cells"]:
        if c["source"] and not c["source"][-1].endswith("\n"):
            c["source"][-1] += "\n"
    # Hard gate: every code cell must parse. The 2026-12-04 ERROR was a
    # SyntaxError from a mangled f-string ({ckpt_dataset!r}) that papermill
    # only caught after ~6 min of GPU load. Never push unparsable cells again.
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source") or [])
        try:
            ast.parse(src)
        except SyntaxError as exc:
            raise SystemExit(
                f"REFUSE_PUSH: code cell {i} SyntaxError: {exc} "
                f"(lineno={exc.lineno} text={exc.text!r})"
            ) from exc
    (folder / "clear_feat_longrun.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    return {
        "kernel_id": kernel_id,
        "notebook": str(folder / "clear_feat_longrun.ipynb"),
        "embedded_sha256": {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in EMBED_NAMES},
    }


def main() -> None:
    # Ensure cyrus tree has same py sources as meysam tree before rebuild.
    meysam = ROOT / "notebooks/kaggle_clear_feat_longrun"
    cyrus = ROOT / "notebooks/kaggle_clear_feat_longrun_cyrus"
    cyrus.mkdir(parents=True, exist_ok=True)
    for name in EMBED_NAMES:
        if name == "kernel-metadata.json":
            continue
        src = meysam / name
        if src.is_file():
            (cyrus / name).write_bytes(src.read_bytes())

    report = {
        "meysam": build_notebook(
            meysam,
            kernel_id="meysamaghili425354/riml-clear-feat-longrun-10h-v2",
            title="riml-clear-feat-longrun-10h-v2",
            ckpt_dataset="meysamaghili425354/riml-clear-feat-ckpt-v1",
        ),
        "cyrus": build_notebook(
            cyrus,
            kernel_id="cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2",
            title="riml-clear-feat-longrun-10h-v2",
            ckpt_dataset="",  # first solid push: no missing-input dependency
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
