#!/usr/bin/env python3
"""Monitor dual-account heldoutv8b until terminal; hibernate <=10 min between polls."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AS = ROOT / 'artifacts/kaggle_accounts/kaggle_as.sh'
STATUS_PATH = ROOT / 'artifacts/kaggle_accounts/logs/heldout_v8b_status.json'
LOG_DIR = ROOT / 'artifacts/kaggle_accounts/logs'
KERNELS = {
    'primary': 'alinikkhah2001/heldout-eval-pipeline-heldoutv8b',
    'secondary': 'alinikkhahiyan/heldout-eval-pipeline-heldoutv8b',
}
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED', 'CANCEL_REQUESTED'}
HIBERNATE_S = 300
MAX_HOURS = 12


def refresh() -> None:
    try:
        sys.path.insert(0, str(ROOT / 'artifacts/kaggle_accounts'))
        import session_manager as sm
        sm.refresh_primary()
    except Exception as exc:  # noqa: BLE001
        print(f'[refresh] {exc}', flush=True)


def status(account: str, kernel: str) -> tuple[str, str]:
    proc = subprocess.run(
        ['bash', str(AS), account, 'kernels', 'status', kernel],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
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
            for acc, ker in list(KERNELS.items()):
                try:
                    st, raw = status(acc, ker)
                except Exception as exc:  # noqa: BLE001
                    st, raw = 'UNKNOWN', str(exc)
                states[acc] = st
                snap['kernels'][acc] = {'kernel': ker, 'status': st, 'raw': raw[-300:]}
                print(f'[{ts}] {acc}: {st}', flush=True)
                if st not in TERMINAL and st != 'UNKNOWN':
                    all_done = False
                # Drop vanished kernels from the active set after CANCELLED.
                if st == 'CANCELLED' and 'not found' in raw.lower():
                    KERNELS.pop(acc, None)
            STATUS_PATH.write_text(json.dumps(snap, indent=2))
            if KERNELS and all_done:
                print('[monitor] all terminal', states, flush=True)
                return 0 if any(s == 'COMPLETE' for s in states.values()) else 1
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
