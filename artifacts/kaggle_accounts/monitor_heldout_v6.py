#!/usr/bin/env python3
"""Monitor dual-account heldoutv6 until terminal; hibernate <=10 min between polls."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AS = ROOT / 'artifacts/kaggle_accounts/kaggle_as.sh'
STATUS_PATH = ROOT / 'artifacts/kaggle_accounts/logs/heldout_v6_status.json'
LOG_DIR = ROOT / 'artifacts/kaggle_accounts/logs'
KERNELS = {
    'primary': 'alinikkhah2001/heldout-eval-pipeline-heldoutv6',
    'secondary': 'alinikkhahiyan/heldout-eval-pipeline-heldoutv6',
}
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED', 'CANCEL_REQUESTED'}
HIBERNATE_S = 300  # 5 minutes (within 10-min cap)
MAX_HOURS = 10


def refresh() -> None:
    """Best-effort token sync. Never block the poll loop on SSL hangs."""
    try:
        home = Path.home() / '.kaggle'
        cred_path = home / 'credentials.json'
        if cred_path.is_file():
            access = json.loads(cred_path.read_text()).get('access_token')
            if access:
                for t in (home / 'access_token', home / 'accounts' / 'primary' / 'access_token'):
                    t.parent.mkdir(parents=True, exist_ok=True)
                    t.write_text(access + '\n')
        # OAuth refresh in a short subprocess so SSL hangs cannot kill the monitor.
        subprocess.run(
            [
                sys.executable,
                '-c',
                'import sys; sys.path.insert(0, r"%s"); import session_manager as sm; sm.refresh_primary()'
                % str(ROOT / 'artifacts/kaggle_accounts'),
            ],
            cwd=str(ROOT),
            timeout=70,
            capture_output=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f'[refresh] {exc}', flush=True)


def status(account: str, kernel: str) -> tuple[str, str]:
    proc = subprocess.run(
        ['bash', str(AS), account, 'kernels', 'status', kernel],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=90,
    )
    out = (proc.stdout or '') + (proc.stderr or '')
    state = 'UNKNOWN'
    for line in out.splitlines():
        if 'has status' not in line:
            continue
        if 'COMPLETE' in line:
            state = 'COMPLETE'
        elif 'ERROR' in line:
            state = 'ERROR'
        elif 'CANCEL' in line:
            state = 'CANCELLED'
        elif 'RUNNING' in line:
            state = 'RUNNING'
        elif 'QUEUED' in line:
            state = 'QUEUED'
        elif 'PENDING' in line:
            state = 'PENDING'
        else:
            state = line.strip()
    if 'Permission' in out or 'denied' in out.lower():
        state = 'AUTH_DENIED'
    return state, out.strip()


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    refresh()
    deadline = time.time() + MAX_HOURS * 3600
    states: dict[str, str] = {}
    last_refresh = time.time()
    while time.time() < deadline:
        ts = time.strftime('%Y-%m-%dT%H:%M:%S')
        snap = {'ts': ts, 'kernels': {}}
        all_done = True
        try:
            for acc, ker in KERNELS.items():
                try:
                    st, raw = status(acc, ker)
                except Exception as exc:  # noqa: BLE001
                    st, raw = 'UNKNOWN', str(exc)
                states[acc] = st
                snap['kernels'][acc] = {'kernel': ker, 'status': st, 'raw': raw[-300:]}
                print(f'[{ts}] {acc}: {st}', flush=True)
                if st not in TERMINAL:
                    all_done = False
            STATUS_PATH.write_text(json.dumps(snap, indent=2))
            if all_done:
                print('[monitor] all terminal', states, flush=True)
                return 0 if all(s == 'COMPLETE' for s in states.values()) else 1
            if time.time() - last_refresh > 1500:
                refresh()
                last_refresh = time.time()
        except Exception as exc:  # noqa: BLE001
            print(f'[monitor] loop error: {exc}', flush=True)
        time.sleep(HIBERNATE_S)
    print('[monitor] deadline reached', states, flush=True)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
