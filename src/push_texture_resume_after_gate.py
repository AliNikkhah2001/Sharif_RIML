#!/usr/bin/env python3
"""Push the two texture-resume kernels after the ReNO gate, and only once.

This does not push ``alinikkhah2001/reno-short-multireward-gate-v1``. That push
stays in ``src/push_reno_gate_when_quota.py``. This script waits until that
status file has ``pushed: true``, the gate Kaggle session is no longer
running, and primary GPU remaining is above 0. It then pushes shard 0 and
shard 1, re-checking quota before each one.

A kernel id already listed as pushed is not pushed again. A push that was
started but not confirmed stays pending: the next poll asks Kaggle for that
kernel's status and does not call ``kernels push`` again in that poll. Three
failed attempts stop the retries. Secondary is never called. MPS is not used.
``goal_complete`` stays false. These kernels finish the teacher export. They
are not an Equal-cat score.

``--check`` only reads local notebooks and metadata. ``--once`` is one decision
cycle. ``--watch`` sleeps until the deadline. Neither waits in the foreground
for the December refresh.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import push_reno_gate_when_quota as gate  # noqa: E402

OUT_DIR = ROOT / "artifacts/push_texture_resume_after_gate"
STATUS_PATH = OUT_DIR / "status.json"
EVENTS_PATH = OUT_DIR / "events.jsonl"
PID_PATH = OUT_DIR / "watcher.pid"
LIVE_PATH = ROOT / "artifacts/live_status.json"
CHECKLIST = ROOT / "artifacts/dec5_kernel_push_ready_2026-12-01.json"
DEFAULT_DEADLINE = "2026-12-08T00:00:00+00:00"
MAX_ATTEMPTS = 3

KERNELS = (
    {
        "id": "alinikkhah2001/reno-teacher-expscale-r1-0-of-2",
        "path": "artifacts/kaggle_teacher_expscale_resume_r1/shard0",
        "resume_mount": (
            "/kaggle/input/notebooks/alinikkhah2001/reno-teacher-expscale-0-of-2/"
            "teacher-expscale-shard-0-of-2/dataset"
        ),
        "kernel_source": "alinikkhah2001/reno-teacher-expscale-0-of-2",
    },
    {
        "id": "alinikkhah2001/reno-teacher-expscale-r1-1-of-2",
        "path": "artifacts/kaggle_teacher_expscale_resume_r1/shard1",
        "resume_mount": (
            "/kaggle/input/notebooks/alinikkhah2001/reno-teacher-expscale-1-of-2/"
            "teacher-expscale-shard-1-of-2/dataset"
        ),
        "kernel_source": "alinikkhah2001/reno-teacher-expscale-1-of-2",
    },
)


def now_local_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def append_event(record: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    record = {"ts_local": now_local_iso(), "ts_utc": gate.now_utc().isoformat(), **record}
    with EVENTS_PATH.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def load_status() -> dict:
    if not STATUS_PATH.exists():
        return {
            "schema": "texture-resume-autopush-v1",
            "pushed_ids": [],
            "attempts": {},
            "pending_id": None,
            "gave_up": [],
        }
    try:
        data = json.loads(STATUS_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {
            "schema": "texture-resume-autopush-v1",
            "pushed_ids": [],
            "attempts": {},
            "pending_id": None,
            "gave_up": [],
            "status_unreadable": True,
        }
    data.setdefault("pushed_ids", [])
    data.setdefault("attempts", {})
    data.setdefault("gave_up", [])
    return data


def write_status(payload: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload["schema"] = "texture-resume-autopush-v1"
    payload["updated_at_local"] = now_local_iso()
    payload["goal_complete"] = False
    payload["clears_random_0_6135"] = False
    payload["gate_kernel_pushed_by_this_script"] = False
    payload["secondary_used"] = False
    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(STATUS_PATH)


def update_live(block: dict) -> None:
    LIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_path = LIVE_PATH.with_suffix(".json.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            data = json.loads(LIVE_PATH.read_text()) if LIVE_PATH.exists() else {}
            data["schema"] = data.get("schema") or "riml-live-status-v1"
            data["goal_complete"] = False
            data["clears_random_0_6135"] = False
            data["texture_resume_autopush"] = block
            data["ts_local"] = now_local_iso()
            tmp = LIVE_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            tmp.replace(LIVE_PATH)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def gate_pushed() -> bool:
    path = gate.STATUS_PATH
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("pushed") is True and data.get("kernel_id") == gate.KERNEL_ID


def local_kernel_ready(kernel: dict) -> tuple[bool, str]:
    folder = ROOT / kernel["path"]
    meta_path = folder / "kernel-metadata.json"
    notebook = folder / "real_teacher.ipynb"
    if not meta_path.is_file() or not notebook.is_file():
        return False, "missing notebook or metadata"
    meta = json.loads(meta_path.read_text())
    if meta.get("id") != kernel["id"]:
        return False, f"id is {meta.get('id')}"
    if meta.get("enable_gpu") is not True or meta.get("enable_tpu") is not False:
        return False, "gpu flags drifted"
    if meta.get("machine_shape") != "NvidiaTeslaT4":
        return False, f"machine_shape is {meta.get('machine_shape')}"
    if meta.get("kernel_sources") != [kernel["kernel_source"]]:
        return False, "kernel_sources drifted"
    text = notebook.read_text()
    if text.count(kernel["resume_mount"]) != 1:
        return False, "RESUME_MOUNT drifted"
    return True, "metadata_ok"


def checklist_matches() -> tuple[bool, str]:
    if not CHECKLIST.is_file():
        return False, "checklist missing"
    data = json.loads(CHECKLIST.read_text())
    rows = {row.get("id"): row for row in data.get("kernels", [])}
    for kernel in KERNELS:
        row = rows.get(kernel["id"])
        if row is None:
            return False, f"{kernel['id']} missing from checklist"
        if row.get("resume_mount") != kernel["resume_mount"]:
            return False, f"{kernel['id']} mount drifted"
        if row.get("path") != kernel["path"]:
            return False, f"{kernel['id']} path drifted"
    return True, "checklist_matches"


def decide_push(
    *,
    gate_is_pushed: bool,
    gpu_remaining_h: float | None,
    session_state: str,
    kernel_pushed: bool,
    kernel_pending: bool,
    attempts: int,
    gave_up: bool,
    max_attempts: int = MAX_ATTEMPTS,
) -> str:
    """Return the next action. ``push`` is the only action that may call Kaggle push."""
    if kernel_pushed:
        return "skip_already_pushed"
    if gave_up or attempts >= max_attempts:
        return "give_up"
    if kernel_pending:
        return "wait_pending_confirmation"
    if not gate_is_pushed:
        return "wait_for_gate"
    if gpu_remaining_h is None or gpu_remaining_h <= 0:
        return "wait_for_quota"
    if session_state != "idle":
        return "wait_for_gate_session"
    return "push"


def classify_kernel_status(text: str) -> str:
    lowered = text.lower()
    if "authentication" in lowered or "unauthorized" in lowered or "401" in text:
        return "auth_failed"
    if any(word in lowered for word in ("running", "queued", "complete", "error", "failed", "cancel")):
        return "session_seen"
    if "404" in lowered or "not found" in lowered or "does not exist" in lowered:
        return "absent"
    return "unknown"


def classify_gate_session(text: str) -> str:
    """``busy``, ``idle``, ``auth_failed``, or ``unknown``. Unknown does not push."""
    lowered = text.lower()
    if "authentication" in lowered or "unauthorized" in lowered or "401" in text:
        return "auth_failed"
    if any(word in lowered for word in ("running", "queued")):
        return "busy"
    if any(word in lowered for word in ("complete", "error", "failed", "cancel")):
        return "idle"
    return "unknown"


def kaggle_status(kernel_id: str) -> tuple[int, str]:
    proc = subprocess.run(
        ["bash", str(gate.KAGGLE_AS), "primary", "kernels", "status", kernel_id],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def push_kernel(kernel: dict) -> dict:
    ok, why = local_kernel_ready(kernel)
    if not ok:
        return {"pushed": False, "reason": why, "exit_code": None, "output_tail": ""}
    proc = subprocess.run(
        ["bash", str(gate.KAGGLE_AS), "primary", "kernels", "push", "-p", kernel["path"]],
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


def live_block(status: dict, reason: str) -> dict:
    return {
        "script": "src/push_texture_resume_after_gate.py",
        "status_path": "artifacts/push_texture_resume_after_gate/status.json",
        "account": "primary",
        "does_not_push_gate": True,
        "kernel_ids": [kernel["id"] for kernel in KERNELS],
        "pushed_ids": list(status.get("pushed_ids") or []),
        "pending_id": status.get("pending_id"),
        "gave_up": list(status.get("gave_up") or []),
        "reason": reason,
        "goal_complete": False,
        "watcher_pid": int(PID_PATH.read_text().strip()) if PID_PATH.exists() else os.getpid(),
        "deadline": status.get("deadline"),
    }


def publish(status: dict, reason: str, mode: str) -> dict:
    status = {
        **status,
        "mode": mode,
        "reason": reason,
        "account": "primary",
        "script": "src/push_texture_resume_after_gate.py",
    }
    write_status(status)
    append_event({"reason": reason, "pushed_ids": status.get("pushed_ids"), "pending_id": status.get("pending_id")})
    update_live(live_block(status, reason))
    return status


def resolve_pending(status: dict) -> dict:
    """Confirm a crashed push from Kaggle status. Does not call kernels push."""
    pending = status.get("pending_id")
    if not pending:
        return status
    code, text = kaggle_status(pending)
    kind = classify_kernel_status(text if code == 0 else text)
    if kind == "session_seen":
        pushed = list(status.get("pushed_ids") or [])
        if pending not in pushed:
            pushed.append(pending)
        status["pushed_ids"] = pushed
        status["pending_id"] = None
        status["pending_resolution"] = "session_seen_marked_pushed"
        return status
    if kind == "absent":
        status["pending_id"] = None
        status["pending_resolution"] = "absent_cleared_for_later_retry"
        return status
    status["pending_resolution"] = kind if code == 0 else "status_command_failed"
    return status


def attempt_pushes(status: dict, mode: str) -> dict:
    """One cycle. Returns the status and does not loop inside a push."""
    matches, why = checklist_matches()
    if not matches:
        status["checklist"] = why
        return publish(status, why, mode)
    for kernel in KERNELS:
        ok, reason = local_kernel_ready(kernel)
        if not ok:
            status["local_ready"] = reason
            return publish(status, reason, mode)
    status["checklist"] = "checklist_matches"
    status["local_ready"] = "metadata_ok"

    if status.get("pending_id"):
        status = resolve_pending(status)
        if status.get("pending_id"):
            return publish(status, "wait_pending_confirmation", mode)
        if status.get("pending_resolution") != "session_seen_marked_pushed":
            # An unconfirmed push is not retried in this same poll.
            return publish(status, "pending_cleared_wait", mode)

    if not gate_pushed():
        status["gate_pushed"] = False
        return publish(status, "wait_for_gate", mode)
    status["gate_pushed"] = True

    code, text = kaggle_status(gate.KERNEL_ID)
    session_state = classify_gate_session(text) if code == 0 else "unknown"
    status["gate_session_state"] = session_state
    if session_state == "auth_failed":
        return publish(status, "auth_failed", mode)

    refresh_primary = gate.load_refresh()
    quota = gate.poll_primary(refresh_primary)
    status["gpu_remaining"] = quota.get("gpu_remaining")
    status["gpu_refresh"] = quota.get("gpu_refresh")
    status["gpu_remaining_h"] = quota.get("gpu_remaining_h")
    if quota.get("auth_failed"):
        return publish(status, "auth_failed", mode)

    for kernel in KERNELS:
        action = decide_push(
            gate_is_pushed=True,
            gpu_remaining_h=quota.get("gpu_remaining_h"),
            session_state=session_state,
            kernel_pushed=kernel["id"] in (status.get("pushed_ids") or []),
            kernel_pending=False,
            attempts=int((status.get("attempts") or {}).get(kernel["id"], 0)),
            gave_up=kernel["id"] in (status.get("gave_up") or []),
        )
        if action in {"skip_already_pushed", "give_up"}:
            continue
        if action != "push":
            return publish(status, action, mode)
        attempts = dict(status.get("attempts") or {})
        attempts[kernel["id"]] = int(attempts.get(kernel["id"], 0)) + 1
        status["attempts"] = attempts
        status["pending_id"] = kernel["id"]
        publish(status, "push_started", mode)
        result = push_kernel(kernel)
        if result.get("pushed"):
            pushed = list(status.get("pushed_ids") or [])
            pushed.append(kernel["id"])
            status["pushed_ids"] = pushed
            status["pending_id"] = None
            status["last_push_tail"] = result.get("output_tail")
            publish(status, "pushed", mode)
            if kernel["id"] != KERNELS[-1]["id"]:
                quota = gate.poll_primary(refresh_primary)
                status["gpu_remaining"] = quota.get("gpu_remaining")
                status["gpu_remaining_h"] = quota.get("gpu_remaining_h")
                session_state = "idle"
            continue
        status["pending_id"] = None
        status["last_push_tail"] = result.get("output_tail")
        if attempts[kernel["id"]] >= MAX_ATTEMPTS:
            gave_up = list(status.get("gave_up") or [])
            gave_up.append(kernel["id"])
            status["gave_up"] = gave_up
            return publish(status, "give_up", mode)
        return publish(status, result.get("reason") or "push_failed", mode)

    if len(status.get("pushed_ids") or []) == len(KERNELS):
        return publish(status, "both_texture_kernels_pushed", mode)
    return publish(status, "cycle_finished", mode)


def sleep_for(reason: str, quota_refresh: str | None, interval: int) -> float:
    if reason in {"wait_for_gate", "wait_for_gate_session", "wait_pending_confirmation"}:
        return float(interval)
    if reason == "wait_for_quota":
        return gate.sleep_seconds({"gpu_remaining_h": 0, "gpu_refresh": quota_refresh}, interval)
    return float(min(interval, 30 * 60))


def run_check() -> int:
    problems = []
    matches, why = checklist_matches()
    if not matches:
        problems.append(why)
    for kernel in KERNELS:
        ok, reason = local_kernel_ready(kernel)
        if not ok:
            problems.append(f"{kernel['id']}: {reason}")
    payload = {
        "check": "local_only",
        "kaggle_called": False,
        "problems": problems,
        "ok": not problems,
        "goal_complete": False,
        "kernels": [kernel["id"] for kernel in KERNELS],
    }
    print(json.dumps(payload))
    return 0 if not problems else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="local metadata only; no Kaggle call")
    parser.add_argument("--once", action="store_true", help="one cycle, then exit")
    parser.add_argument("--watch", action="store_true", help="poll until both kernels push or the deadline")
    parser.add_argument("--interval-sec", type=int, default=3600)
    parser.add_argument("--deadline", default=DEFAULT_DEADLINE)
    args = parser.parse_args()
    if args.check:
        return run_check()
    if args.interval_sec < 60:
        print("interval must be at least 60s", file=sys.stderr)
        return 2
    if not args.once and not args.watch:
        print("pass --check, --once, or --watch", file=sys.stderr)
        return 2
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    if args.watch:
        other = watcher_already_running()
        if other is not None:
            print(json.dumps({"watcher_already_running": other, "started": False}))
            return 0
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        PID_PATH.write_text(str(os.getpid()) + "\n")
    status = load_status()
    status["deadline"] = args.deadline
    try:
        while True:
            status = attempt_pushes(status, "watch" if args.watch else "once")
            reason = status.get("reason")
            print(json.dumps({
                "reason": reason,
                "pushed_ids": status.get("pushed_ids"),
                "pending_id": status.get("pending_id"),
                "goal_complete": False,
            }), flush=True)
            if not args.watch:
                return 0 if reason != "auth_failed" else 1
            if reason in {"both_texture_kernels_pushed", "give_up"}:
                return 0
            if gate.now_utc() >= deadline:
                publish(status, "deadline_reached", "watch")
                print(json.dumps({"reason": "deadline_reached", "goal_complete": False}))
                return 0
            delay = sleep_for(reason or "", status.get("gpu_refresh"), args.interval_sec)
            if gate.now_utc() + timedelta(seconds=delay) > deadline:
                delay = max(0, (deadline - gate.now_utc()).total_seconds())
            if delay <= 0:
                publish(status, "deadline_reached", "watch")
                return 0
            print(json.dumps({"sleep_sec": int(delay), "reason": reason}), flush=True)
            time.sleep(delay)
    finally:
        if args.watch and PID_PATH.exists() and PID_PATH.read_text().strip() == str(os.getpid()):
            PID_PATH.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
