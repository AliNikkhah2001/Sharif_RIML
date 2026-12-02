#!/usr/bin/env python3
"""8-hour dual-account Kaggle session manager with live CLI status.

- Polls notebook status, auto-pushes ready jobs into free GPU slots
- Auto-downloads COMPLETE outputs
- Live tqdm + rich table (running / done / failed / pending)
- Survives auth outages with refresh retries (does not invent metrics)

Usage:
  .venv/bin/python artifacts/kaggle_accounts/session_manager.py run
  .venv/bin/python artifacts/kaggle_accounts/session_manager.py status
  .venv/bin/python artifacts/kaggle_accounts/session_manager.py run --hours 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACCT = ROOT / 'artifacts' / 'kaggle_accounts'
HELPER = ACCT / 'kaggle_as.sh'
PLAN_PATH = ACCT / 'session_plan.json'
OUT = ROOT / 'artifacts' / 'session_run'
STATUS_PATH = OUT / 'status.json'
LOG_PATH = OUT / 'session.log'

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    RICH = True
except ImportError:  # pragma: no cover
    RICH = False
    Console = None  # type: ignore


def now() -> datetime:
    return datetime.now(timezone.utc)


def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f'{now().isoformat()} {msg}'
    with LOG_PATH.open('a') as f:
        f.write(line + '\n')
        f.flush()


def write_status(payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload['updated_at'] = now().isoformat()
    tmp = STATUS_PATH.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    tmp.replace(STATUS_PATH)


def refresh_primary() -> bool:
    """Refresh primary OAuth from credentials / mcp_oauth. Non-fatal on failure."""
    home = Path.home() / '.kaggle'
    sources = []
    for path in (home / 'credentials.json', home / 'mcp_oauth.json'):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
            if data.get('refresh_token'):
                sources.append(data['refresh_token'])
        except Exception:
            continue
    last = None
    for refresh in sources:
        body_data = urllib.parse.urlencode({
            'grant_type': 'refresh_token',
            'refresh_token': refresh,
        }).encode()
        # Use www host: api.kaggle.com is geo/IP-blocked on some networks (403 at edge).
        req = urllib.request.Request(
            'https://www.kaggle.com/api/v1/oauth2/token',
            data=body_data,
            method='POST',
            headers={'Content-Type': 'application/x-www-form-urlencoded'},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode())
        except Exception as exc:  # noqa: BLE001
            last = exc
            continue
        access = body.get('access_token') or body.get('accessToken')
        if not access:
            continue
        expires = int(body.get('expires_in', 10800))
        new_refresh = body.get('refresh_token') or body.get('refreshToken')
        cred_path = home / 'credentials.json'
        cred = json.loads(cred_path.read_text()) if cred_path.exists() else {}
        if new_refresh:
            cred['refresh_token'] = new_refresh
        cred['access_token'] = access
        cred['access_token_expiration'] = (now() + timedelta(seconds=expires)).isoformat()
        cred_path.write_text(json.dumps(cred, indent=2) + '\n')
        for path in (
            home / 'access_token',
            home / 'accounts' / 'primary' / 'access_token',
            home / 'mcp_access_token',
            home / 'accounts' / 'primary' / 'mcp_access_token',
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(access + '\n')
            path.chmod(0o600)
        log('primary OAuth refreshed')
        return True
    log(f'primary OAuth refresh failed: {last}')
    return False


def kaggle(account: str, *args: str, timeout: int = 180) -> tuple[int, str]:
    cmd = ['bash', str(HELPER), account, *args]
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
        out = (proc.stdout or '') + (proc.stderr or '')
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        return 124, 'timeout'
    except Exception as exc:  # noqa: BLE001
        return 1, str(exc)


def kernel_status(account: str, slug: str) -> str:
    code, out = kaggle(account, 'kernels', 'status', slug, timeout=90)
    if 'Authentication required' in out or '403' in out:
        return 'AUTH'
    # Missing/private kernels often surface as Permission denied + Cannot access.
    if 'Cannot access kernel' in out or ('Permission' in out and 'denied' in out):
        return 'MISSING'
    for token in ('COMPLETE', 'ERROR', 'RUNNING', 'QUEUED', 'CANCELLED'):
        if token in out:
            return token
    if code != 0:
        return 'AUTH' if '403' in out else 'UNKNOWN'
    return 'UNKNOWN'


def dataset_exists(account: str, slug: str) -> bool:
    # Prefer files listing; status endpoint is flaky.
    code, out = kaggle(account, 'datasets', 'files', slug, timeout=90)
    if code == 0 and '403' not in out and 'not found' not in out.lower() and 'Cannot' not in out:
        return True
    code2, out2 = kaggle(account, 'datasets', 'list', '-m', '-s', slug.split('/')[-1], timeout=90)
    return slug.split('/')[-1] in out2 and '403' not in out2


def push_job(account: str, build_dir: Path) -> str | None:
    if not build_dir.exists():
        log(f'missing build {build_dir}')
        return None
    meta = json.loads((build_dir / 'kernel-metadata.json').read_text())
    slug = meta['id']
    code, out = kaggle(account, 'kernels', 'push', '-p', str(build_dir), timeout=300)
    log(f'push {account} {slug} exit={code} :: {out[-500:].replace(chr(10), " ")}')
    match = re.search(r'https://www\.kaggle\.com/code/([a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+)', out)
    if match:
        slug = match.group(1)
    if 'successfully pushed' in out.lower() or code == 0:
        return slug
    return None


def download_job(account: str, slug: str, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / '.download_ok'
    if marker.exists() and any(dest.rglob('suite_report.json')) or any(dest.rglob('eval_report.json')):
        # already have a report
        if marker.exists():
            return True
    code, out = kaggle(account, 'kernels', 'output', slug, '-p', str(dest), '-o', timeout=1800)
    log(f'download {slug} exit={code}')
    for archive in dest.glob('*.zip'):
        try:
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(dest)
        except Exception as exc:  # noqa: BLE001
            log(f'unzip failed {archive}: {exc}')
            try:
                subprocess.run(['unzip', '-o', '-q', str(archive), '-d', str(dest)], check=False, timeout=180)
            except Exception:
                pass
    hits = list(dest.rglob('suite_report.json')) + list(dest.rglob('eval_report.json')) + list(dest.rglob('metrics.json'))
    if hits:
        marker.write_text(now().isoformat() + '\n')
        return True
    log(out[-1200:])
    return False


@dataclass
class Job:
    id: str
    title: str
    account: str
    slug: str
    build_dir: Path
    download_dir: Path
    weight: float
    eta_minutes: float
    auto_push: bool
    auto_download: bool
    depends_on: list[str]
    require_datasets: list[str] = field(default_factory=list)
    success_markers: list[str] = field(default_factory=list)
    state: str = 'pending'  # pending|blocked|queued|running|downloading|done|failed|auth
    detail: str = ''
    pushed_at: str | None = None
    finished_at: str | None = None
    retries: int = 0

    def local_done(self) -> bool:
        if (self.download_dir / '.download_ok').exists():
            return True
        for marker in self.success_markers:
            if list(self.download_dir.rglob(marker)):
                return True
        return False


def load_plan(path: Path) -> tuple[dict, list[Job]]:
    plan = json.loads(path.read_text())
    jobs = []
    for raw in plan['jobs']:
        jobs.append(Job(
            id=raw['id'],
            title=raw['title'],
            account=raw['account'],
            slug=raw['slug'],
            build_dir=ROOT / raw['build_dir'],
            download_dir=ROOT / raw['download_dir'],
            weight=float(raw.get('weight', 1)),
            eta_minutes=float(raw.get('eta_minutes', 30)),
            auto_push=bool(raw.get('auto_push', True)),
            auto_download=bool(raw.get('auto_download', True)),
            depends_on=list(raw.get('depends_on') or []),
            require_datasets=list(raw.get('require_datasets') or []),
            success_markers=list(raw.get('success_markers') or []),
        ))
    return plan, jobs


def deps_satisfied(job: Job, by_id: dict[str, Job]) -> bool:
    for dep in job.depends_on:
        other = by_id.get(dep)
        if other is None or other.state != 'done':
            return False
    return True


def datasets_ready(job: Job) -> bool:
    for ds in job.require_datasets:
        # primary owns most datasets; check via primary first then job account
        if dataset_exists('primary', ds) or dataset_exists(job.account, ds):
            continue
        return False
    return True


def account_inflight(jobs: list[Job], account: str) -> int:
    return sum(1 for j in jobs if j.account == account and j.state in ('queued', 'running', 'downloading'))


def progress_fraction(jobs: list[Job]) -> float:
    total = sum(j.weight for j in jobs) or 1.0
    done = sum(j.weight for j in jobs if j.state == 'done')
    # partial credit for running
    running = sum(0.35 * j.weight for j in jobs if j.state in ('queued', 'running', 'downloading'))
    return min(1.0, (done + running) / total)


def render_table(jobs: list[Job], deadline: datetime, auth_ok: dict[str, bool]) -> Table | str:
    left = max(0, int((deadline - now()).total_seconds()))
    hh, rem = divmod(left, 3600)
    mm, ss = divmod(rem, 60)
    if RICH:
        table = Table(title=f'Kaggle session  remaining {hh:02d}:{mm:02d}:{ss:02d}', expand=True)
        table.add_column('Job', style='cyan', no_wrap=True)
        table.add_column('Acct')
        table.add_column('State')
        table.add_column('Detail')
        colors = {
            'done': 'green', 'running': 'yellow', 'queued': 'yellow',
            'failed': 'red', 'pending': 'white', 'blocked': 'magenta',
            'downloading': 'blue', 'auth': 'red',
        }
        for j in jobs:
            st = j.state.upper()
            color = colors.get(j.state, 'white')
            table.add_row(j.id, j.account[:3], f'[{color}]{st}[/{color}]', (j.detail or j.title)[:60])
        auth_line = 'auth ' + ' '.join(f'{a}={"OK" if ok else "DOWN"}' for a, ok in auth_ok.items())
        table.caption = auth_line
        return table
    lines = [f'remaining {hh:02d}:{mm:02d}:{ss:02d}']
    for j in jobs:
        lines.append(f'{j.id:16} {j.account:9} {j.state:12} {(j.detail or j.title)[:50]}')
    return '\n'.join(lines)


def bootstrap_jobs(jobs: list[Job], auth_ok: dict[str, bool]) -> None:
    for job in jobs:
        if job.local_done():
            job.state = 'done'
            job.detail = 'local artifacts present'
            continue
        if not auth_ok.get(job.account, False):
            job.state = 'auth'
            job.detail = 'waiting for account auth'
            continue
        st = kernel_status(job.account, job.slug)
        if st == 'COMPLETE':
            job.state = 'downloading' if job.auto_download else 'done'
            job.detail = 'COMPLETE on Kaggle'
        elif st in ('RUNNING', 'QUEUED'):
            job.state = st.lower()
            job.detail = f'adopted {st}'
        elif st == 'ERROR':
            job.state = 'failed'
            job.detail = 'ERROR on Kaggle (will retry push if retries left)'
        elif st == 'AUTH':
            job.state = 'auth'
            job.detail = 'auth denied for status'
        elif st == 'MISSING':
            job.state = 'pending'
            job.detail = 'not on Kaggle yet'
        else:
            job.state = 'pending'
            job.detail = f'status={st}'


def tick(jobs: list[Job], plan: dict, auth_ok: dict[str, bool]) -> None:
    by_id = {j.id: j for j in jobs}
    max_c = plan.get('max_concurrent') or {'primary': 2, 'secondary': 2}

    # Update in-flight
    for job in jobs:
        if job.state in ('done', 'blocked'):
            continue
        if not auth_ok.get(job.account, False):
            if job.state not in ('pending', 'blocked'):
                job.state = 'auth'
                job.detail = 'auth down'
            continue
        if job.state in ('queued', 'running'):
            st = kernel_status(job.account, job.slug)
            if st == 'COMPLETE':
                job.state = 'downloading' if job.auto_download else 'done'
                job.detail = 'COMPLETE'
                job.finished_at = now().isoformat()
            elif st == 'ERROR':
                job.state = 'failed'
                job.detail = 'ERROR'
                job.finished_at = now().isoformat()
            elif st in ('RUNNING', 'QUEUED'):
                job.state = st.lower()
                job.detail = st
            elif st == 'AUTH':
                job.state = 'auth'
                job.detail = 'lost auth mid-run'
            elif st == 'MISSING':
                job.state = 'pending'
                job.detail = 'kernel missing; will re-push'

    # Downloads
    for job in jobs:
        if job.state != 'downloading':
            continue
        ok = download_job(job.account, job.slug, job.download_dir)
        if ok:
            job.state = 'done'
            job.detail = f'downloaded → {job.download_dir.relative_to(ROOT)}'
        else:
            job.state = 'failed'
            job.detail = 'download failed'
            job.retries += 1

    # Retry failed once (re-push)
    for job in jobs:
        if job.state != 'failed' or not job.auto_push:
            continue
        if job.retries >= 2:
            continue
        if not auth_ok.get(job.account, False):
            continue
        if account_inflight(jobs, job.account) >= int(max_c.get(job.account, 1)):
            continue
        if not job.build_dir.exists():
            job.detail = 'failed + missing build_dir'
            continue
        job.retries += 1
        slug = push_job(job.account, job.build_dir)
        if slug:
            job.slug = slug
            job.state = 'queued'
            job.detail = f're-pushed attempt {job.retries}'
            job.pushed_at = now().isoformat()
        else:
            job.detail = f're-push failed attempt {job.retries}'

    # Push pending into free slots
    for account in ('primary', 'secondary'):
        if not auth_ok.get(account, False):
            continue
        while account_inflight(jobs, account) < int(max_c.get(account, 1)):
            candidate = None
            for job in jobs:
                if job.account != account or job.state not in ('pending',):
                    continue
                if not job.auto_push:
                    continue
                if not deps_satisfied(job, by_id):
                    job.state = 'blocked'
                    job.detail = 'waiting on dependencies'
                    continue
                if job.require_datasets and not datasets_ready(job):
                    job.state = 'blocked'
                    job.detail = 'waiting on datasets: ' + ','.join(job.require_datasets)
                    continue
                if job.state == 'blocked':
                    # datasets/deps now ok
                    job.state = 'pending'
                if not job.build_dir.exists():
                    job.state = 'blocked'
                    job.detail = f'missing build {job.build_dir}'
                    continue
                candidate = job
                break
            if candidate is None:
                # also unblock blocked→pending if deps now met
                for job in jobs:
                    if job.account == account and job.state == 'blocked':
                        if deps_satisfied(job, by_id) and (not job.require_datasets or datasets_ready(job)):
                            if job.build_dir.exists():
                                job.state = 'pending'
                                job.detail = 'unblocked'
                break
            # Prefer adopting existing COMPLETE/RUNNING before push
            st = kernel_status(account, candidate.slug)
            if st in ('RUNNING', 'QUEUED'):
                candidate.state = st.lower()
                candidate.detail = f'adopted {st}'
                continue
            if st == 'COMPLETE':
                candidate.state = 'downloading' if candidate.auto_download else 'done'
                candidate.detail = 'already COMPLETE'
                continue
            slug = push_job(account, candidate.build_dir)
            if slug:
                candidate.slug = slug
                candidate.state = 'queued'
                candidate.detail = 'pushed'
                candidate.pushed_at = now().isoformat()
            else:
                candidate.state = 'failed'
                candidate.detail = 'push failed'
                candidate.retries += 1
                break


def snapshot(jobs: list[Job], plan: dict, deadline: datetime, auth_ok: dict[str, bool]) -> dict:
    return {
        'schema': 'kaggle-session-status-v1',
        'deadline': deadline.isoformat(),
        'progress': progress_fraction(jobs),
        'auth': auth_ok,
        'jobs': [
            {
                'id': j.id,
                'title': j.title,
                'account': j.account,
                'slug': j.slug,
                'state': j.state,
                'detail': j.detail,
                'retries': j.retries,
                'pushed_at': j.pushed_at,
                'finished_at': j.finished_at,
                'download_dir': str(j.download_dir),
            }
            for j in jobs
        ],
        'counts': {
            'done': sum(1 for j in jobs if j.state == 'done'),
            'running': sum(1 for j in jobs if j.state in ('running', 'queued', 'downloading')),
            'failed': sum(1 for j in jobs if j.state == 'failed'),
            'pending': sum(1 for j in jobs if j.state in ('pending', 'blocked', 'auth')),
        },
    }


def check_auth() -> dict[str, bool]:
    ok = {'primary': False, 'secondary': False}
    refresh_primary()
    for account in ('primary', 'secondary'):
        code, out = kaggle(account, 'kernels', 'list', '-m', '--page-size', '1', timeout=60)
        ok[account] = code == 0 and '403' not in out and 'Authentication required' not in out
        log(f'auth {account}={"OK" if ok[account] else "DOWN"}')
    return ok


def cmd_status(args: argparse.Namespace) -> int:
    plan, jobs = load_plan(Path(args.plan))
    auth_ok = check_auth()
    bootstrap_jobs(jobs, auth_ok)
    deadline = now() + timedelta(hours=float(plan.get('hours', 8)))
    snap = snapshot(jobs, plan, deadline, auth_ok)
    write_status(snap)
    if RICH:
        Console().print(render_table(jobs, deadline, auth_ok))
    else:
        print(render_table(jobs, deadline, auth_ok))
    print(json.dumps(snap['counts'], indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    plan, jobs = load_plan(Path(args.plan))
    hours = float(args.hours if args.hours is not None else plan.get('hours', 8))
    poll = int(args.poll or plan.get('poll_seconds', 45))
    refresh_every = timedelta(minutes=float(plan.get('refresh_minutes', 30)))
    deadline = now() + timedelta(hours=hours)
    OUT.mkdir(parents=True, exist_ok=True)
    log(f'session start hours={hours} deadline={deadline.isoformat()} jobs={len(jobs)}')

    auth_ok = check_auth()
    bootstrap_jobs(jobs, auth_ok)
    write_status(snapshot(jobs, plan, deadline, auth_ok))

    total_weight = sum(j.weight for j in jobs) or 1.0
    bar = None
    if tqdm is not None:
        bar = tqdm(total=1000, desc='session', unit='‰', dynamic_ncols=True)

    last_refresh = now()
    auth_backoff = 60  # seconds; grows while auth is down
    console = Console(force_terminal=sys.stdout.isatty()) if RICH else None
    use_live = bool(RICH and console is not None and sys.stdout.isatty())

    def update_bar():
        if bar is None:
            return
        frac = progress_fraction(jobs)
        bar.n = int(frac * 1000)
        counts = snapshot(jobs, plan, deadline, auth_ok)['counts']
        bar.set_postfix_str(
            f"done={counts['done']} run={counts['running']} fail={counts['failed']} pend={counts['pending']}"
        )
        bar.refresh()

    def maybe_refresh_auth() -> None:
        nonlocal auth_ok, last_refresh, auth_backoff
        due = (now() - last_refresh).total_seconds() >= (
            auth_backoff if not any(auth_ok.values()) else refresh_every.total_seconds()
        )
        if not due:
            return
        auth_ok = check_auth()
        last_refresh = now()
        if any(auth_ok.values()):
            auth_backoff = 60
        else:
            auth_backoff = min(900, max(60, auth_backoff * 2))
            log(f'auth still down; next refresh in {auth_backoff}s — re-login on kaggle.com / refresh tokens')

    def one_tick() -> bool:
        """Return True if session should stop."""
        maybe_refresh_auth()
        if any(auth_ok.values()):
            tick(jobs, plan, auth_ok)
        snap = snapshot(jobs, plan, deadline, auth_ok)
        if not any(auth_ok.values()):
            snap['blocker'] = (
                'Kaggle API auth DOWN for both accounts (403). '
                'Re-authenticate primary OAuth / secondary KGAT, then manager resumes automatically.'
            )
        write_status(snap)
        update_bar()
        if all(j.state == 'done' for j in jobs):
            log('all jobs done')
            return True
        if all(j.state in ('done', 'failed') for j in jobs) and not any(
            j.state == 'failed' and j.retries < 2 for j in jobs
        ):
            log('all jobs terminal')
            return True
        return False

    try:
        if use_live and console is not None:
            with Live(render_table(jobs, deadline, auth_ok), console=console, refresh_per_second=4) as live:
                while now() < deadline:
                    try:
                        stop = one_tick()
                        live.update(render_table(jobs, deadline, auth_ok))
                        if stop:
                            break
                    except Exception as exc:  # noqa: BLE001
                        log(f'tick error: {exc}\n{traceback.format_exc()}')
                    time.sleep(poll)
        else:
            while now() < deadline:
                try:
                    stop = one_tick()
                    # Non-TTY / redirected: append a compact status line each poll
                    counts = snapshot(jobs, plan, deadline, auth_ok)['counts']
                    auth_s = ','.join(f'{a}={"OK" if ok else "DOWN"}' for a, ok in auth_ok.items())
                    print(
                        f"{now().strftime('%H:%M:%S')}Z prog={progress_fraction(jobs):.0%} "
                        f"done={counts['done']} run={counts['running']} fail={counts['failed']} "
                        f"pend={counts['pending']} auth={auth_s}",
                        flush=True,
                    )
                    if stop:
                        break
                except Exception as exc:  # noqa: BLE001
                    log(f'tick error: {exc}')
                time.sleep(poll)
    finally:
        if bar is not None:
            bar.close()
        write_status(snapshot(jobs, plan, deadline, auth_ok))
        log('session stop')
        if RICH and console is not None:
            console.print(render_table(jobs, deadline, auth_ok))
            console.print(Panel(Text(str(STATUS_PATH)), title='status file'))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default=str(PLAN_PATH))
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('status', help='one-shot status table')
    s.set_defaults(func=cmd_status)

    r = sub.add_parser('run', help='8h live manager: push / poll / download')
    r.add_argument('--hours', type=float, default=None)
    r.add_argument('--poll', type=int, default=None)
    r.set_defaults(func=cmd_run)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
