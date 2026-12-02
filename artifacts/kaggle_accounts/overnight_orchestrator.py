#!/usr/bin/env python3
"""Unattended dual-account Kaggle driver for the overnight window.

Finishes remaining mapper trials, writes selection when possible, then starts
path real-train notebooks. Does not invent metrics, cancel RUNNING jobs, or
attempt held-out/VQA without staged SD inputs.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import traceback
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts' / 'overnight_run'
LOG = OUT / 'orchestrator.log'
STATUS = OUT / 'status.json'
HELPER = ROOT / 'artifacts' / 'kaggle_accounts' / 'kaggle_as.sh'
BUILT = ROOT / 'artifacts' / 'kaggle_mapper_export_built'
TRIALS = ROOT / 'artifacts' / 'mapper_real_trials'
MATRIX = ROOT / 'configs' / 'mapper_sweep_real.json'

# Known completed / in-flight kernels (account, slug). Extended as we push.
KNOWN = {
    0: ('secondary', 'alinikkhahiyan/mapper-export-trial-trial0r3-m1w16'),
    1: ('primary', 'alinikkhah2001/mapper-export-trial-trial1r2-m1w32'),
    2: ('secondary', 'alinikkhahiyan/mapper-export-trial-t2-m1w32-lr0p0003'),
    3: ('primary', 'alinikkhah2001/mapper-export-trial-t3-m2w16-lr0p001'),
    4: ('secondary', 'alinikkhahiyan/mapper-export-trial-t4-m2w32-lr0p001'),
    5: ('primary', 'alinikkhah2001/mapper-export-trial-t5-m2w32-lr0p001'),
    6: ('secondary', 'alinikkhahiyan/mapper-export-trial-t6-m3w16-lr0p001'),
    7: ('primary', 'alinikkhah2001/mapper-export-trial-t7-m3w32-lr0p001'),
    8: ('secondary', 'alinikkhahiyan/mapper-export-trial-t8-m3w32-lr0p0003'),
}

# After mappers: path notebooks (account, build_dir, slug from metadata).
# Path3 real trial must be >=1 (trial 0 is synthetic-only in research_kaggle_runtime).
# Path1 omitted until a real token sidecar dataset is staged (needs snapshot + sidecar action).
PATH_ORDER = [
    ('secondary', ROOT / 'artifacts' / 'kaggle_path4_real_export_v1'),  # COMPLETE locally
    ('secondary', ROOT / 'artifacts' / 'kaggle_path2_real_export_v1'),
    ('primary', ROOT / 'artifacts' / 'kaggle_path3_real_export_v1'),  # realexpt1 COMPLETE
    ('primary', ROOT / 'artifacts' / 'kaggle_path5_real_export_v1'),
]

PATH_OUTPUT_DIRS = {
    'alinikkhahiyan/research-path4-realexpt0': ROOT / 'artifacts' / 'kaggle_path4_real_output',
    'alinikkhahiyan/research-path2-realexpt0': ROOT / 'artifacts' / 'kaggle_path2_real_output',
    'alinikkhah2001/research-path3-realexpt1': ROOT / 'artifacts' / 'kaggle_path3_real_output_t1',
    'alinikkhah2001/research-path5-realexpt0': ROOT / 'artifacts' / 'kaggle_path5_real_output',
}

POLL_SECONDS = 90
REFRESH_EVERY = timedelta(minutes=90)
HOURS = 12


def now() -> datetime:
    return datetime.now(timezone.utc)


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f'{now().isoformat()} {msg}'
    # File only — stdout is often redirected to the same log by the launcher.
    with LOG.open('a') as f:
        f.write(line + '\n')
        f.flush()


def write_status(payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload['updated_at'] = now().isoformat()
    tmp = STATUS.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    tmp.replace(STATUS)


def refresh_primary() -> bool:
    """Refresh primary OAuth. Returns False on failure (non-fatal)."""
    try:
        cred_path = Path.home() / '.kaggle' / 'credentials.json'
        cred = json.loads(cred_path.read_text())
        tokens = [cred.get('refresh_token')]
        mcp = Path.home() / '.kaggle' / 'mcp_oauth.json'
        if mcp.exists():
            tokens.append(json.loads(mcp.read_text()).get('refresh_token'))
        last_err = None
        for refresh in tokens:
            if not refresh:
                continue
            data = urllib.parse.urlencode({
                'grant_type': 'refresh_token',
                'refresh_token': refresh,
            }).encode()
            req = urllib.request.Request('https://api.kaggle.com/v1/oauth2/token', data=data, method='POST')
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode())
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue
            access = body.get('access_token') or body.get('accessToken')
            expires = int(body.get('expires_in', 10800))
            new_refresh = body.get('refresh_token') or body.get('refreshToken')
            if new_refresh:
                cred['refresh_token'] = new_refresh
            cred['access_token'] = access
            cred['access_token_expiration'] = (now() + timedelta(seconds=expires)).isoformat()
            cred_path.write_text(json.dumps(cred, indent=2) + '\n')
            for path in (
                Path.home() / '.kaggle' / 'access_token',
                Path.home() / '.kaggle' / 'accounts' / 'primary' / 'access_token',
                Path.home() / '.kaggle' / 'accounts' / 'primary' / 'mcp_access_token',
                Path.home() / '.kaggle' / 'mcp_access_token',
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(access + '\n')
                path.chmod(0o600)
            log('primary OAuth refreshed')
            return True
        log(f'primary OAuth refresh failed (non-fatal): {last_err}')
        return False
    except Exception as exc:  # noqa: BLE001
        log(f'primary OAuth refresh error (non-fatal): {exc}')
        return False


def kaggle(account: str, *args: str, timeout: int | None = 180) -> tuple[int, str]:
    env = os.environ.copy()
    if account == 'secondary':
        cmd = [str(HELPER), 'secondary', *args]
    else:
        token = (Path.home() / '.kaggle' / 'accounts' / 'primary' / 'access_token').read_text().strip()
        env['KAGGLE_API_TOKEN'] = token
        cmd = ['kaggle', *args]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or b'') if isinstance(exc.stdout, (bytes, bytearray)) else (exc.stdout or ''))
        err = ((exc.stderr or b'') if isinstance(exc.stderr, (bytes, bytearray)) else (exc.stderr or ''))
        if isinstance(out, bytes):
            out = out.decode(errors='replace')
        if isinstance(err, bytes):
            err = err.decode(errors='replace')
        return 124, f'TIMEOUT after {timeout}s\n{out}\n{err}'
    out = (proc.stdout or '') + (proc.stderr or '')
    return proc.returncode, out


def kernel_status(account: str, slug: str) -> str:
    _, out = kaggle(account, 'kernels', 'status', slug)
    if 'Permission' in out and 'denied' in out:
        # Fresh private kernels sometimes 403 briefly; treat as in-flight.
        return 'QUEUED'
    for token in ('COMPLETE', 'ERROR', 'RUNNING', 'QUEUED', 'CANCELLED'):
        if token in out:
            return token
    return 'UNKNOWN'


def local_metrics(trial: int) -> Path | None:
    root = TRIALS / f'trial{trial}'
    if not root.exists():
        return None
    hits = sorted(root.rglob('metrics.json'))
    return hits[0] if hits else None


def download_trial(trial: int, account: str, slug: str) -> bool:
    dest = TRIALS / f'trial{trial}'
    if local_metrics(trial):
        return True
    dest.mkdir(parents=True, exist_ok=True)
    # Mapper outputs include checkpoints; allow several minutes.
    code, out = kaggle(account, 'kernels', 'output', slug, '-p', str(dest), '-o', timeout=1200)
    log(f'download trial{trial} {slug} exit={code}')
    # Unzip any archives if metrics not yet visible as loose files.
    if not local_metrics(trial):
        for archive in dest.glob('*.zip'):
            try:
                subprocess.run(
                    ['unzip', '-o', '-q', str(archive), '-d', str(dest)],
                    check=False, timeout=120,
                )
            except Exception as exc:  # noqa: BLE001
                log(f'unzip failed {archive}: {exc}')
    ok = bool(local_metrics(trial))
    if not ok:
        log(out[-1200:])
    return ok


def meta_id(build_dir: Path) -> str:
    return json.loads((build_dir / 'kernel-metadata.json').read_text())['id']


def push_build(account: str, build_dir: Path) -> str | None:
    if not build_dir.exists():
        log(f'missing build {build_dir}')
        return None
    slug = meta_id(build_dir)
    code, out = kaggle(account, 'kernels', 'push', '-p', str(build_dir), timeout=300)
    log(f'push {account} {slug} exit={code} :: {out[-400:].replace(chr(10), " ")}')
    # Prefer URL slug from CLI (title-derived) over metadata id when they diverge.
    import re
    match = re.search(r'https://www\.kaggle\.com/code/([a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+)', out)
    if match:
        slug = match.group(1)
    if 'successfully pushed' in out.lower() or code == 0:
        return slug
    return None


def download_path_output(account: str, slug: str) -> bool:
    dest = PATH_OUTPUT_DIRS.get(slug) or (OUT / 'path_outputs' / slug.replace('/', '__'))
    marker = dest / '.download_ok'
    if marker.exists():
        return True
    dest.mkdir(parents=True, exist_ok=True)
    code, out = kaggle(account, 'kernels', 'output', slug, '-p', str(dest), '-o', timeout=1200)
    log(f'download path {slug} exit={code}')
    for archive in dest.glob('*.zip'):
        try:
            subprocess.run(
                ['unzip', '-o', '-q', str(archive), '-d', str(dest)],
                check=False, timeout=180,
            )
        except Exception as exc:  # noqa: BLE001
            log(f'path unzip failed {archive}: {exc}')
    hits = list(dest.rglob('metrics.json')) + list(dest.rglob('workflow-status.json'))
    if hits:
        marker.write_text(now().isoformat() + '\n')
        return True
    log(out[-800:])
    return False


def account_busy(active: dict[str, tuple[str, str] | None], account: str) -> bool:
    job = active.get(account)
    if not job:
        return False
    kind, slug = job
    st = kernel_status(account, slug)
    if st in ('RUNNING', 'QUEUED'):
        return True
    if st == 'COMPLETE':
        return False
    if st == 'ERROR':
        log(f'{account} job ERROR {slug}')
        return False
    # unknown: treat as busy briefly
    log(f'{account} status {st} for {slug}')
    return st == 'UNKNOWN'


def kind_coverage() -> dict[str, list[int]]:
    matrix = json.loads(MATRIX.read_text())['trials']
    out: dict[str, list[int]] = {'m1': [], 'm2': [], 'm3': []}
    for i, trial in enumerate(matrix):
        metrics = local_metrics(i)
        if not metrics:
            continue
        data = json.loads(metrics.read_text())
        if data.get('status') != 'complete':
            continue
        kind = trial['model']['kind'].lower()
        out.setdefault(kind, []).append(i)
    return out


def maybe_select(state: dict) -> None:
    cov = kind_coverage()
    if not (cov.get('m1') and cov.get('m2') and cov.get('m3')):
        return
    roots = []
    for i in range(9):
        m = local_metrics(i)
        if m:
            roots.append(str(m.parent))
    fingerprint = tuple(sorted(roots))
    if state.get('selection_fingerprint') == list(fingerprint) and state.get('selection_done'):
        return
    out = ROOT / 'artifacts' / 'mapper_real_trials' / 'selection.json'
    cmd = [
        str(ROOT / '.venv' / 'bin' / 'python'), '-m', 'src.select_mapper_checkpoints',
        *roots, '--matrix', str(MATRIX), '--output', str(out),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    log(f'selection exit={proc.returncode} n_roots={len(roots)}')
    if proc.returncode == 0:
        state['selection_done'] = True
        state['selection_path'] = str(out)
        state['selection_fingerprint'] = list(fingerprint)
        log(f'selection written {out}')
    else:
        log((proc.stdout or '')[-400:])
        log((proc.stderr or '')[-400:])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Fresh window each launch unless ORCH_REUSE_DEADLINE=1.
    deadline = now() + timedelta(hours=HOURS)
    if os.environ.get('ORCH_REUSE_DEADLINE') == '1' and STATUS.exists():
        try:
            prev = json.loads(STATUS.read_text())
            prev_deadline = datetime.fromisoformat(prev['deadline'])
            if prev_deadline > now():
                deadline = prev_deadline
                log(f'reusing prior deadline {deadline.isoformat()}')
        except Exception:
            pass
    log(f'monitor window hours={HOURS} deadline={deadline.isoformat()}')
    last_refresh = now() - timedelta(hours=2)
    state = {
        'schema': 'overnight-orchestrator-v1',
        'deadline': deadline.isoformat(),
        'phase': 'mapper',
        'known': {str(k): list(v) for k, v in KNOWN.items()},
        'pushed_paths': [],
        'selection_done': False,
        'errors': [],
        'done_trials': [],
    }
    active: dict[str, tuple[str, str] | None] = {'primary': None, 'secondary': None}
    # Prefer finishing mappers: trial assignment account preference
    pending = [i for i in range(9) if not local_metrics(i)]
    path_queue = list(PATH_ORDER)
    path_started: set[str] = set()

    log(f'start overnight orchestrator until {deadline.isoformat()} pending={pending}')
    primary_ok = refresh_primary()
    last_refresh = now()
    state['primary_auth_ok'] = primary_ok

    def secondary_ok() -> bool:
        code, out = kaggle('secondary', 'quota', timeout=60)
        return code == 0 and '403' not in out and 'Authentication required' not in out

    sec_ok = secondary_ok()
    state['secondary_auth_ok'] = sec_ok
    # Wait out rate limits / transient 403s rather than exiting.
    while not primary_ok and not sec_ok and now() < deadline:
        log('ALL KAGGLE AUTH DOWN (403) — sleeping 10 min then retry')
        state['errors'].append(f'auth_down@{now().isoformat()}')
        write_status(state)
        time.sleep(600)
        primary_ok = refresh_primary()
        sec_ok = secondary_ok()
        state['primary_auth_ok'] = primary_ok
        state['secondary_auth_ok'] = sec_ok
    if not primary_ok and not sec_ok:
        log('auth still down at deadline — exiting')
        write_status(state)
        return
    accounts = tuple(a for a, ok in (('primary', primary_ok), ('secondary', sec_ok)) if ok)
    log(f'accounts enabled tonight: {accounts}')
    if 'primary' not in accounts:
        state['errors'].append('primary_disabled_overnight')

    # Bootstrap: skip trials already on disk; download COMPLETE otherwise.
    for trial, (account, slug) in list(KNOWN.items()):
        try:
            if local_metrics(trial):
                log(f'bootstrap trial{trial} already local')
                continue
            st = kernel_status(account, slug)
            log(f'bootstrap trial{trial} {st}')
            if st == 'COMPLETE':
                if not download_trial(trial, account, slug):
                    state['errors'].append(f'download failed trial{trial}')
            elif st in ('RUNNING', 'QUEUED'):
                active[account] = ('mapper', slug)
        except Exception as exc:
            log(f'bootstrap error trial{trial}: {exc}')
            state['errors'].append(str(exc))

    while now() < deadline:
        try:
            if now() - last_refresh >= REFRESH_EVERY:
                refresh_primary()
                last_refresh = now()

            # Update pending from disk
            pending = [i for i in range(9) if not local_metrics(i)]
            done = [i for i in range(9) if local_metrics(i)]
            state['done_trials'] = done
            state['pending_trials'] = pending
            state['active'] = {k: (list(v) if v else None) for k, v in active.items()}
            state['kind_coverage'] = kind_coverage()
            write_status(state)

            # Poll active jobs
            for account in accounts:
                job = active.get(account)
                if not job:
                    continue
                kind, slug = job
                st = kernel_status(account, slug)
                log(f'active {account} {kind} {slug} -> {st}')
                if st == 'COMPLETE':
                    if kind == 'mapper':
                        # find trial number
                        trial = None
                        for t, (acc, s) in KNOWN.items():
                            if s == slug and acc == account:
                                trial = t
                                break
                        if trial is not None:
                            download_trial(trial, account, slug)
                    elif kind == 'path':
                        download_path_output(account, slug)
                    active[account] = None
                elif st == 'ERROR':
                    state['errors'].append(f'{account} {slug} ERROR')
                    active[account] = None
                elif st in ('RUNNING', 'QUEUED'):
                    pass
                else:
                    pass

            maybe_select(state)

            # Fill free GPU slots
            for account in accounts:
                if active.get(account):
                    if account_busy(active, account):
                        continue
                    active[account] = None

                # Mapper first — push any missing trial on this account.
                next_trial = None
                for i in range(9):
                    if local_metrics(i):
                        continue
                    if i in KNOWN:
                        acc, slug = KNOWN[i]
                        if acc not in accounts:
                            # owned by disabled primary — reassign if still missing
                            if acc == 'primary' and 'primary' not in accounts:
                                del KNOWN[i]
                                next_trial = i
                                break
                            continue
                        st = kernel_status(acc, slug)
                        if st == 'COMPLETE':
                            download_trial(i, acc, slug)
                        elif st in ('RUNNING', 'QUEUED') and acc == account:
                            active[account] = ('mapper', slug)
                            next_trial = None
                            break
                        continue
                    next_trial = i
                    break

                if next_trial is not None and not local_metrics(next_trial) and next_trial not in KNOWN:
                    build = BUILT / f'{account}_t{next_trial}'
                    slug = push_build(account, build)
                    if slug:
                        KNOWN[next_trial] = (account, slug)
                        state['known'] = {str(k): list(v) for k, v in KNOWN.items()}
                        active[account] = ('mapper', slug)
                        continue

                pending_now = [i for i in range(9) if not local_metrics(i)]
                mappers_inflight = any(
                    kernel_status(acc, slug) in ('RUNNING', 'QUEUED')
                    for t, (acc, slug) in KNOWN.items()
                    if not local_metrics(t) and acc in accounts
                )
                if pending_now and mappers_inflight:
                    continue
                if pending_now:
                    for i in pending_now:
                        if i in KNOWN and KNOWN[i][0] in accounts:
                            continue
                        if i in KNOWN and KNOWN[i][0] not in accounts:
                            del KNOWN[i]
                        build = BUILT / f'{account}_t{i}'
                        slug = push_build(account, build)
                        if slug:
                            KNOWN[i] = (account, slug)
                            state['known'] = {str(k): list(v) for k, v in KNOWN.items()}
                            active[account] = ('mapper', slug)
                            break
                    if active.get(account):
                        continue

                # Paths — skip COMPLETE without consuming the GPU slot; adopt in-flight;
                # push only when kernel is absent/ERROR. Loop until slot filled or queue empty.
                while path_queue and not active.get(account):
                    chosen = None
                    for idx, (acc, build_dir) in enumerate(path_queue):
                        if acc not in accounts:
                            if account != 'secondary':
                                continue
                            if 'alinikkhahiyan' not in meta_id(build_dir):
                                continue
                        elif acc != account:
                            continue
                        slug = meta_id(build_dir)
                        if slug in path_started:
                            continue
                        chosen = (idx, acc, build_dir, slug)
                        break
                    if not chosen:
                        break
                    idx, acc, build_dir, slug = chosen
                    existing = kernel_status(account, slug)
                    if existing in ('RUNNING', 'QUEUED'):
                        path_started.add(slug)
                        if slug not in state['pushed_paths']:
                            state['pushed_paths'].append(slug)
                        active[account] = ('path', slug)
                        path_queue.pop(idx)
                        state['phase'] = 'paths'
                        log(f'adopt in-flight path {slug} status={existing}')
                        break
                    if existing == 'COMPLETE':
                        path_started.add(slug)
                        if slug not in state['pushed_paths']:
                            state['pushed_paths'].append(slug)
                        path_queue.pop(idx)
                        state['phase'] = 'paths'
                        download_path_output(account, slug)
                        log(f'skip COMPLETE path {slug}')
                        continue  # try next path on same account
                    if existing == 'ERROR':
                        log(f're-push path after ERROR {slug}')
                    pushed = push_build(account, build_dir)
                    if pushed:
                        path_started.add(pushed)
                        if pushed not in state['pushed_paths']:
                            state['pushed_paths'].append(pushed)
                        active[account] = ('path', pushed)
                        path_queue.pop(idx)
                        state['phase'] = 'paths'
                        log(f'started path {pushed}')
                    break

            maybe_select(state)
            state['known'] = {str(k): list(v) for k, v in KNOWN.items()}
            state['path_started'] = sorted(path_started)
            state['active'] = {k: (list(v) if v else None) for k, v in active.items()}
            state['done_trials'] = [i for i in range(9) if local_metrics(i)]
            state['pending_trials'] = [i for i in range(9) if not local_metrics(i)]
            state['kind_coverage'] = kind_coverage()
            write_status(state)

            if all(local_metrics(i) for i in range(9)) and state.get('selection_done') and not path_queue and not any(active.values()):
                log('all mapper trials local, selection done, path queue empty — idle until deadline')
                # keep refreshing / monitoring path completions
                for account in ('primary', 'secondary'):
                    job = active.get(account)
                    if job:
                        break
                else:
                    # still wait in case paths running tracked only via path_started
                    pass

        except Exception as exc:
            log(f'loop error: {exc}\n{traceback.format_exc()}')
            state['errors'].append(str(exc))
            write_status(state)

        log('sleeping poll interval')
        time.sleep(POLL_SECONDS)

    maybe_select(state)
    state['phase'] = 'finished'
    state['done_trials'] = [i for i in range(9) if local_metrics(i)]
    write_status(state)
    log(f'stopped at deadline; done_trials={state["done_trials"]} selection={state.get("selection_done")} paths={state.get("pushed_paths")}')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        with LOG.open('a') as f:
            f.write(f'{now().isoformat()} FATAL\n{traceback.format_exc()}\n')
        raise
