"""Atomic local snapshots; no guarantee of survival across provider termination."""
import json
import os
from pathlib import Path
import tempfile
import torch


def atomic(path, value, *, tensor=False):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix='.snapshot-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            if tensor:
                torch.save(value, stream)
            else:
                stream.write((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def identity(saved, current, keys):
    for key in keys:
        if saved.get(key) != current.get(key):
            raise ValueError('checkpoint mismatch: ' + key)
