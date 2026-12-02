#!/usr/bin/env python3
"""Push the primary ReNO gate kernel only when primary GPU remaining is above 0.

Polls ``artifacts/kaggle_accounts/kaggle_as.sh primary quota``. Refreshes the
primary OAuth token only when the quota call says authentication is required,
or when the local access-token expiration is inside 15 minutes. Does not call
the secondary account. The kernel id is ``alinikkhah2001/reno-short-multireward-gate-v1``;
secondary is ``alinikkhahiyan``, and this script will not rewrite the slug.

Does not push the texture-resume kernels. Those two kernels belong to
``src/push_texture_resume_after_gate.py``, which waits until this script has
recorded a successful push. Does not start local MPS work. Does not set
``goal_complete``. A push is Phase A, not an Equal-cat score.

A later start will not push again once ``status.json`` says this kernel was
pushed. The process that is already sleeping keeps the code it loaded at
startup and still pushes at most once.

``--once`` polls a single time and exits. ``--watch`` repeats until the kernel
is pushed or the deadline passes, sleeping between polls. It is safe to detach;
it does not wait in the foreground for the December refresh.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "artifacts/kaggle_accounts/session_manager.py"
KAGGLE_AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"
KERNEL_DIR = ROOT / "notebooks/kaggle_short_reno_gate"
KERNEL_ID = "alinikkhah2001/reno-short-multireward-gate-v1"
OUT_DIR = ROOT / "artifacts/push_reno_gate_when_quota"
STATUS_PATH = OUT_DIR / "status.json"
EVENTS_PATH = OUT_DIR / "events.jsonl"
LIVE_PATH = ROOT / "artifacts/live_status.json"
DURABLE_LOG = ROOT / "research/notes/durable-results-log-2026-12-01.md"
PID_PATH = OUT_DIR / "watcher.pid"
DEFAULT_DEADLINE = "2026-12-06T00:00:00+00:00"
GPU_ROW = re.compile(
    r"^GPU\s+([0-9]+(?:\.[0-9]+)?)h\s+([0-9]+(?:\.[0-9]+)?)h\s+"
    r"([0-9]+(?:\.[0-9]+)?)h\s+(\S+)\s*$",
    re.M,
)
TPU_ROW = re.compile(
    r"^TPU\s+([0-9]+(?:\.[0-9]+)?)h\s+([0-9]+(?:\.[0-9]+)?)h\s+"
    r"([0-9]+(?:\.[0-9]+)?)h\s+(\S+)\s*$",
    re.M,
)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_local_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def append_event(record: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    record = {"ts_local": now_local_iso(), "ts_utc": now_utc().isoformat(), **record}
    with EVENTS_PATH.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def write_status(payload: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at_local"] = now_local_iso()
    payload["goal_complete"] = False
    payload["clears_random_0_6135"] = False
    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(STATUS_PATH)


def update_live(autopush: dict) -> None:
    LIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_path = LIVE_PATH.with_suffix(".json.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if LIVE_PATH.exists():
                data = json.loads(LIVE_PATH.read_text())
            else:
                data = {}
            data["schema"] = data.get("schema") or "riml-live-status-v1"
            data["goal_complete"] = False
            data["clears_random_0_6135"] = False
            data["reno_gate_autopush"] = autopush
            if autopush.get("gpu_remaining") is not None:
                data["gpu_remaining"] = autopush["gpu_remaining"]
            if autopush.get("gpu_refresh"):
                data["gpu_refresh"] = autopush["gpu_refresh"]
            data["do_not_push_while_gpu_remaining_is_0"] = True
            data["ts_local"] = now_local_iso()
            tmp = LIVE_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            tmp.replace(LIVE_PATH)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def append_durable(paragraph: str) -> None:
    if not DURABLE_LOG.exists():
        return
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    block = (
        f"\n## Autopush poll {stamp}\n\n"
        "Goal still unmet. No new held-out Equal-cat BLIP-VQA. "
        "Random remains **0.6135**, teacher **0.7427**. "
        "`clears_random_0_6135` is false. `goal_complete` is false.\n\n"
        f"{paragraph.rstrip()}\n"
    )
    with DURABLE_LOG.open("a") as handle:
        handle.write(block)


def load_refresh():
    spec = importlib.util.spec_from_file_location("kaggle_session_manager", HELPER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {HELPER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.refresh_primary


def primary_expires_soon(minutes: int = 15) -> bool:
    path = Path.home() / ".kaggle" / "credentials.json"
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
        raw = data.get("access_token_expiration")
        if not raw:
            return False
        exp = datetime.fromisoformat(raw)
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return exp <= now_utc() + timedelta(minutes=minutes)


def kaggle_quota() -> tuple[int, str]:
    proc = subprocess.run(
        ["bash", str(KAGGLE_AS), "primary", "quota"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def auth_failed(text: str) -> bool:
    lowered = text.lower()
    return (
        "authentication required" in lowered
        or "401" in text
        or "invalid token" in lowered
        or "unauthorized" in lowered
    )


def parse_quota(text: str) -> dict | None:
    gpu = GPU_ROW.search(text)
    if not gpu:
        return None
    tpu = TPU_ROW.search(text)
    used = float(gpu.group(1))
    remaining = float(gpu.group(2))
    total = float(gpu.group(3))
    parsed = {
        "gpu_used_h": used,
        "gpu_remaining_h": remaining,
        "gpu_total_h": total,
        "gpu_used": f"{gpu.group(1)}h",
        "gpu_remaining": f"{gpu.group(2)}h",
        "gpu_total": f"{gpu.group(3)}h",
        "gpu_refresh": gpu.group(4),
        "parsed": True,
    }
    if tpu:
        parsed["tpu_remaining"] = f"{tpu.group(2)}h"
    return parsed


def metadata_ok() -> tuple[bool, str]:
    path = KERNEL_DIR / "kernel-metadata.json"
    if not path.exists():
        return False, "missing kernel-metadata.json"
    meta = json.loads(path.read_text())
    if meta.get("id") != KERNEL_ID:
        return False, f"kernel id is {meta.get('id')}"
    if meta.get("enable_gpu") is not True:
        return False, "enable_gpu is not true"
    if meta.get("enable_tpu") is not False:
        return False, "enable_tpu is not false"
    if meta.get("machine_shape") != "NvidiaTeslaT4":
        return False, f"machine_shape is {meta.get('machine_shape')}"
    return True, "metadata_ok"


def poll_primary(refresh_primary) -> dict:
    refreshed = False
    if primary_expires_soon():
        refreshed = bool(refresh_primary())
    code, text = kaggle_quota()
    if auth_failed(text):
        refreshed = bool(refresh_primary())
        if refreshed:
            code, text = kaggle_quota()
    parsed = parse_quota(text)
    result = {
        "account": "primary",
        "exit_code": code,
        "auth_failed": auth_failed(text),
        "refreshed": refreshed,
        "quota_text_tail": " ".join(text.split())[-400:],
    }
    if parsed is None:
        result["parsed"] = False
        result["push_allowed"] = False
        result["reason"] = "quota_unparsed" if not result["auth_failed"] else "auth_failed"
        return result
    result.update(parsed)
    result["push_allowed"] = parsed["gpu_remaining_h"] > 0 and not result["auth_failed"]
    result["reason"] = "gpu_remaining_above_0" if result["push_allowed"] else "gpu_remaining_is_0"
    return result


def push_kernel() -> dict:
    ok, why = metadata_ok()
    if not ok:
        return {"pushed": False, "reason": why, "exit_code": None}
    proc = subprocess.run(
        ["bash", str(KAGGLE_AS), "primary", "kernels", "push", "-p", "notebooks/kaggle_short_reno_gate"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    pushed = proc.returncode == 0 and "successfully pushed" in text.lower()
    return {
        "pushed": pushed,
        "exit_code": proc.returncode,
        "reason": "pushed" if pushed else "push_failed",
        "output_tail": " ".join(text.split())[-500:],
    }


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def watcher_already_running() -> int | None:
    if not PID_PATH.exists():
        return None
    try:
        pid = int(PID_PATH.read_text().strip())
    except ValueError:
        return None
    if pid == os.getpid() or not pid_alive(pid):
        return None
    return pid


def record(quota: dict, push: dict | None, mode: str) -> dict:
    pushed = bool(push and push.get("pushed"))
    payload = {
        "schema": "reno-gate-autopush-v1",
        "mode": mode,
        "script": "src/push_reno_gate_when_quota.py",
        "kernel_id": KERNEL_ID,
        "kernel_path": "notebooks/kaggle_short_reno_gate",
        "account": "primary",
        "secondary_used": False,
        "riml_gate_multiseed_k_default": 4,
        "riml_gate_multiseed_note": (
            "Notebook sets RIML_GATE_MULTISEED_K=4 for REQUIRED_NOUN extras after baseline 15."
        ),
        "texture_kernels_pushed": False,
        "gpu_remaining": quota.get("gpu_remaining"),
        "gpu_used": quota.get("gpu_used"),
        "gpu_total": quota.get("gpu_total"),
        "gpu_refresh": quota.get("gpu_refresh"),
        "tpu_remaining": quota.get("tpu_remaining"),
        "push_allowed": bool(quota.get("push_allowed")),
        "reason": (push or quota).get("reason"),
        "pushed": pushed,
        "goal_complete": False,
        "clears_random_0_6135": False,
        "auth_failed": bool(quota.get("auth_failed")),
        "refreshed": bool(quota.get("refreshed")),
        "gpu_remaining_h": quota.get("gpu_remaining_h"),
    }
    if push:
        payload["push_exit_code"] = push.get("exit_code")
        payload["push_output_tail"] = push.get("output_tail")
    write_status(payload)
    append_event(payload)
    update_live({
        "script": payload["script"],
        "status_path": "artifacts/push_reno_gate_when_quota/status.json",
        "events_path": "artifacts/push_reno_gate_when_quota/events.jsonl",
        "kernel_id": KERNEL_ID,
        "kernel_path": "notebooks/kaggle_short_reno_gate",
        "account": "primary",
        "last_poll_local": now_local_iso(),
        "gpu_remaining": payload.get("gpu_remaining"),
        "gpu_used": payload.get("gpu_used"),
        "gpu_total": payload.get("gpu_total"),
        "gpu_refresh": payload.get("gpu_refresh"),
        "tpu_remaining": payload.get("tpu_remaining"),
        "push_allowed": payload["push_allowed"],
        "pushed": pushed,
        "reason": payload["reason"],
        "goal_complete": False,
        "watcher_pid": int(PID_PATH.read_text().strip()) if PID_PATH.exists() else None,
    })
    return payload


def durable_sentence(payload: dict) -> str:
    remaining = payload.get("gpu_remaining") or "unparsed"
    refresh = payload.get("gpu_refresh") or "unknown"
    if payload.get("pushed"):
        action = (
            f"Primary GPU remaining was {remaining} (refresh {refresh}). "
            f"Pushed `{KERNEL_ID}` from `notebooks/kaggle_short_reno_gate`. "
            "Phase A is not an Equal-cat score."
        )
    elif payload.get("auth_failed"):
        action = (
            "Primary quota poll failed authentication after one refresh attempt. "
            "Nothing was pushed."
        )
    elif not payload.get("gpu_remaining"):
        action = "Primary quota output did not parse. Nothing was pushed."
    else:
        action = (
            f"Primary GPU remaining {remaining} of {payload.get('gpu_total')} "
            f"(used {payload.get('gpu_used')}), refresh {refresh}. "
            "Nothing was pushed."
        )
    return action + " Texture-resume kernels were not pushed."


def sleep_seconds(quota: dict, interval: int) -> float:
    remaining = quota.get("gpu_remaining_h")
    refresh_raw = quota.get("gpu_refresh")
    if remaining is None or remaining > 0:
        return float(interval)
    floor = 15 * 60
    cap = 12 * 3600
    wait = float(interval)
    if refresh_raw:
        try:
            refresh = datetime.fromisoformat(refresh_raw)
            if refresh.tzinfo is None:
                refresh = refresh.replace(tzinfo=timezone.utc)
            until = (refresh - now_utc()).total_seconds() + 15 * 60
            if until > 0:
                wait = min(wait, until)
        except ValueError:
            pass
    return float(max(floor, min(wait, cap)))


def kernel_already_recorded() -> bool:
    """True when a previous successful push is already on disk.

    Does not call Kaggle. A watch loop that sees this exits without pushing.
    """
    if not STATUS_PATH.exists():
        return False
    try:
        data = json.loads(STATUS_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("pushed") is True and data.get("kernel_id") == KERNEL_ID


def run_once(refresh_primary, mode: str, log_durable: bool) -> dict:
    if kernel_already_recorded():
        print(json.dumps({
            "pushed": True,
            "push_invoked": False,
            "reason": "already_pushed",
            "goal_complete": False,
        }))
        return {
            "pushed": True,
            "push_invoked": False,
            "reason": "already_pushed",
            "auth_failed": False,
        }
    quota = poll_primary(refresh_primary)
    push = None
    if quota.get("push_allowed"):
        push = push_kernel()
        if not push.get("pushed"):
            quota = {**quota, "push_allowed": False, "reason": push.get("reason")}
    payload = record(quota, push, mode)
    if log_durable or payload.get("pushed") or payload.get("auth_failed"):
        append_durable(durable_sentence(payload))
    print(json.dumps({
        "pushed": payload["pushed"],
        "reason": payload["reason"],
        "gpu_remaining": payload.get("gpu_remaining"),
        "gpu_refresh": payload.get("gpu_refresh"),
        "goal_complete": False,
    }))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="poll until push or deadline")
    parser.add_argument("--interval-sec", type=int, default=6 * 3600)
    parser.add_argument("--deadline", default=DEFAULT_DEADLINE)
    parser.add_argument("--log-durable", action="store_true", help="append the durable markdown log")
    args = parser.parse_args()
    if args.interval_sec < 60:
        print("interval must be at least 60s", file=sys.stderr)
        return 2
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    refresh_primary = load_refresh()
    if not args.watch:
        payload = run_once(refresh_primary, "once", args.log_durable)
        return 0 if not payload.get("auth_failed") else 1

    other = watcher_already_running()
    if other is not None:
        print(json.dumps({"watcher_already_running": other, "started": False}))
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PID_PATH.write_text(str(os.getpid()) + "\n")
    try:
        while now_utc() < deadline:
            payload = run_once(refresh_primary, "watch", args.log_durable)
            if payload.get("pushed"):
                return 0
            if payload.get("auth_failed"):
                time.sleep(30 * 60)
                continue
            delay = sleep_seconds(payload, args.interval_sec)
            print(json.dumps({
                "sleep_sec": int(delay),
                "reason": payload.get("reason"),
                "gpu_remaining": payload.get("gpu_remaining"),
            }), flush=True)
            if now_utc() + timedelta(seconds=delay) > deadline:
                delay = max(0, (deadline - now_utc()).total_seconds())
            if delay <= 0:
                break
            time.sleep(delay)
        append_event({
            "schema": "reno-gate-autopush-v1",
            "reason": "deadline_reached",
            "pushed": False,
            "goal_complete": False,
        })
        append_durable(
            f"Watcher reached the deadline {args.deadline} without a push. "
            "Nothing was pushed."
        )
        print(json.dumps({"pushed": False, "reason": "deadline_reached", "goal_complete": False}))
        return 0
    finally:
        if PID_PATH.exists() and PID_PATH.read_text().strip() == str(os.getpid()):
            PID_PATH.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
