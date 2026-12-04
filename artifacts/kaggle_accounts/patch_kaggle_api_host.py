#!/usr/bin/env python3
"""Point kagglesdk PROD at www.kaggle.com/api when api.kaggle.com is edge-blocked.

Safe to re-run. Brew upgrades of kaggle/kagglesdk may revert the site-packages
file; call this from run_session.sh before launching the manager.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

TARGET = 'KaggleEnv.PROD: "https://www.kaggle.com/api",  # patched: api.kaggle.com blocked'


def _candidate_files() -> list[Path]:
    paths: list[Path] = []
    try:
        import kagglesdk  # type: ignore

        paths.append(Path(kagglesdk.__file__).resolve().parent / 'kaggle_env.py')
    except Exception:
        pass
    for root in (
        Path('/opt/homebrew/lib/python3.11/site-packages/kagglesdk/kaggle_env.py'),
        Path('/opt/homebrew/lib/python3.12/site-packages/kagglesdk/kaggle_env.py'),
        Path('/Library/Frameworks/Python.framework/Versions/3.11/lib/python3.11/site-packages/kagglesdk/kaggle_env.py'),
        Path('/usr/local/lib/python3.11/site-packages/kagglesdk/kaggle_env.py'),
        Path.home() / '.local/lib/python3.11/site-packages/kagglesdk/kaggle_env.py',
    ):
        if root.exists():
            paths.append(root.resolve())
    # de-dupe
    seen: set[Path] = set()
    out: list[Path] = []
    for p in paths:
        if p not in seen and p.exists():
            seen.add(p)
            out.append(p)
    return out


def patch_file(path: Path) -> str:
    text = path.read_text()
    if 'www.kaggle.com/api' in text and 'KaggleEnv.PROD' in text:
        return 'already'
    new, n = re.subn(
        r'KaggleEnv\.PROD:\s*"[^"]*"\s*,?',
        TARGET,
        text,
        count=1,
    )
    if n != 1:
        return f'skip (pattern miss n={n})'
    bak = path.with_suffix(path.suffix + '.bak_api_host')
    if not bak.exists():
        bak.write_text(text)
    path.write_text(new)
    return 'patched'


def verify(path: Path) -> str:
    spec = importlib.util.spec_from_file_location('_kaggle_env_check', path)
    if spec is None or spec.loader is None:
        return 'no-verify'
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    endpoint = mod.get_endpoint(mod.KaggleEnv.PROD)
    return endpoint


def main() -> int:
    files = _candidate_files()
    if not files:
        print('no kaggle_env.py found', file=sys.stderr)
        return 1
    for path in files:
        status = patch_file(path)
        endpoint = verify(path)
        print(f'{path}: {status}; endpoint={endpoint}')
        if 'www.kaggle.com/api' not in endpoint:
            return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
