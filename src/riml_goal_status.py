#!/usr/bin/env python3
"""One-shot status: quota, watcher health, and the v3 pair count.

Read-only. Does not push a kernel, does not refresh tokens, does not load
SD-Turbo, and does not set goal_complete. ``--no-poll`` skips the Kaggle quota
commands and prints the last recorded quota instead.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import push_reno_gate_when_quota as gate  # noqa: E402
import push_texture_resume_after_gate as texture  # noqa: E402

KAGGLE_AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"
V3_DIR = ROOT / "artifacts/short_tto_mps_v3"
UNION_SUMMARY = ROOT / "artifacts/amortize_tto_union/summary.json"
LIVE_PATH = ROOT / "artifacts/live_status.json"
V3_PROMPTS = 12

# v3 is reported, never marked restartable. The four watchers are.
ROLES = (
    {
        "role": "v3",
        "needle": "src/short_tto_mps_experiment.py --n-prompts 12 --steps 8 --seed 2 --out artifacts/short_tto_mps_v3",
        "restartable": False,
    },
    {
        "role": "v3_amortize",
        "needle": "src/amortize_tto_targets.py --watch-dir artifacts/short_tto_mps_v3/images",
        "restartable": True,
    },
    {
        "role": "union_amortize",
        "needle": "src/amortize_tto_union.py --watch",
        "restartable": True,
    },
    {
        "role": "gate_autopush",
        "needle": "src/push_reno_gate_when_quota.py --watch",
        "restartable": True,
    },
    {
        "role": "resume_autopush",
        "needle": "src/push_texture_resume_after_gate.py --watch",
        "restartable": True,
    },
)


def now_local_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def list_processes(ps_text: str | None = None) -> list[tuple[int, str]]:
    if ps_text is None:
        proc = subprocess.run(
            ["ps", "-ax", "-o", "pid=,command="],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        ps_text = proc.stdout or ""
    rows = []
    for line in ps_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pid_text, _, command = stripped.partition(" ")
        if not pid_text.isdigit():
            continue
        rows.append((int(pid_text), command.strip()))
    return rows


def match_roles(processes: list[tuple[int, str]]) -> list[dict]:
    found = []
    for spec in ROLES:
        pids = [pid for pid, command in processes if spec["needle"] in command]
        found.append({
            "role": spec["role"],
            "alive": bool(pids),
            "pids": pids,
            "restartable": spec["restartable"] and not pids,
        })
    return found


def count_v3(image_dir: Path, summary_path: Path, union_summary: Path) -> dict:
    finished = sorted(path.name for path in image_dir.glob("*_latents.pt")) if image_dir.is_dir() else []
    partial = sorted(path.name for path in image_dir.glob("*_latents.partial.pt")) if image_dir.is_dir() else []
    return {
        "finished_latents": len(finished),
        "finished_names": finished,
        "partial_files": len(partial),
        "partial_names": partial,
        "expected_prompts": V3_PROMPTS,
        "summary": summary_path.is_file(),
        "union_summary": union_summary.is_file(),
        "finished_run": summary_path.is_file() or len(finished) >= V3_PROMPTS,
    }


def gate_metadata() -> dict:
    path = gate.KERNEL_DIR / "kernel-metadata.json"
    ok, reason = gate.metadata_ok()
    meta = json.loads(path.read_text()) if path.is_file() else {}
    sources = meta.get("dataset_sources")
    internet = meta.get("enable_internet") is True
    sources_ok = sources == []
    mounts_ok, mounts_why = texture.checklist_matches()
    return {
        "ok": bool(ok and internet and sources_ok),
        "reason": reason if ok else reason,
        "enable_gpu": meta.get("enable_gpu"),
        "enable_tpu": meta.get("enable_tpu"),
        "enable_internet": meta.get("enable_internet"),
        "machine_shape": meta.get("machine_shape"),
        "dataset_sources_empty": sources_ok,
        "kernel_id": meta.get("id"),
        "texture_mounts_match": mounts_ok,
        "texture_mounts_reason": mounts_why,
    }


def poll_quota(account: str, runner=None) -> dict:
    if account not in ("primary", "secondary"):
        raise ValueError(account)
    command = [str(KAGGLE_AS), account, "quota"]
    if runner is None:
        proc = subprocess.run(command, text=True, capture_output=True, timeout=90, check=False)
        text = (proc.stdout or "") + (proc.stderr or "")
        code = proc.returncode
    else:
        code, text = runner(command)
    if "kernels push" in " ".join(command):
        raise RuntimeError("status poll must not push")
    parsed = gate.parse_quota(text)
    result = {
        "account": account,
        "source": "live_poll",
        "exit_code": code,
        "auth_failed": gate.auth_failed(text),
        "push_allowed": False,
    }
    if parsed is None:
        result["parsed"] = False
        result["reason"] = "auth_failed" if result["auth_failed"] else "quota_unparsed"
        return result
    result.update(parsed)
    result["push_allowed"] = parsed["gpu_remaining_h"] > 0 and not result["auth_failed"] and code == 0
    result["reason"] = "gpu_remaining_above_0" if result["push_allowed"] else "gpu_remaining_is_0"
    return result


def cached_quota(live: dict | None) -> dict:
    live = live or {}
    primary = live.get("reno_gate_autopush") or {}
    secondary = live.get("secondary_quota") or {}
    return {
        "primary": {
            "account": "primary",
            "source": "cached_live_status",
            "gpu_remaining": primary.get("gpu_remaining") or live.get("gpu_remaining"),
            "gpu_used": primary.get("gpu_used"),
            "gpu_total": primary.get("gpu_total"),
            "gpu_refresh": primary.get("gpu_refresh") or live.get("gpu_refresh"),
            "tpu_remaining": primary.get("tpu_remaining"),
            "push_allowed": False,
            "reason": primary.get("reason") or "cached",
        },
        "secondary": {
            "account": "secondary",
            "source": "cached_live_status",
            "gpu_remaining": secondary.get("gpu_remaining"),
            "gpu_used": secondary.get("gpu_used"),
            "gpu_total": secondary.get("gpu_total"),
            "gpu_refresh": secondary.get("gpu_refresh"),
            "tpu_remaining": secondary.get("tpu_remaining"),
            "push_allowed": False,
            "reason": "cached",
        },
    }


def log_tail(path: Path, limit: int = 1) -> str:
    if not path.is_file():
        return ""
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[-limit]


def collect(poll: bool = True, processes: list[tuple[int, str]] | None = None, runner=None) -> dict:
    if processes is None:
        processes = list_processes()
    roles = match_roles(processes)
    images = V3_DIR / "images"
    pairs = count_v3(images, V3_DIR / "summary.json", UNION_SUMMARY)
    live = {}
    if LIVE_PATH.is_file():
        live = json.loads(LIVE_PATH.read_text())
    quota = {}
    if poll:
        for account in ("primary", "secondary"):
            try:
                quota[account] = poll_quota(account, runner=runner)
            except (OSError, subprocess.TimeoutExpired) as exc:
                quota[account] = {
                    "account": account,
                    "source": "poll_error",
                    "parsed": False,
                    "push_allowed": False,
                    "reason": type(exc).__name__,
                }
        cached = cached_quota(live)
        for account, row in quota.items():
            if row.get("parsed") is False:
                row["cached"] = cached[account]
    else:
        quota = cached_quota(live)
        for row in quota.values():
            row["source"] = "cached_no_poll"
    return {
        "ts_local": now_local_iso(),
        "goal_complete": False,
        "clears_random_0_6135": False,
        "equal_cat_random": 0.6135,
        "roles": roles,
        "restart_eligible": [row["role"] for row in roles if row["restartable"]],
        "v3": pairs,
        "v3_log_tail": log_tail(V3_DIR / "run.log"),
        "quota": quota,
        "gate_metadata": gate_metadata(),
        "pushed_this_call": False,
    }


def render(report: dict) -> str:
    lines = [
        f"ts_local={report['ts_local']}",
        "goal_complete=false",
        "clears_random_0_6135=false",
        "equal_cat_random=0.6135",
        "pushed_this_call=false",
        "",
        "processes",
    ]
    for row in report["roles"]:
        pids = ",".join(str(pid) for pid in row["pids"]) or "-"
        lines.append(
            f"  {row['role']} alive={str(row['alive']).lower()} pids={pids} "
            f"restartable={str(row['restartable']).lower()}"
        )
    pairs = report["v3"]
    lines.extend([
        "",
        "v3",
        (
            f"  finished_latents={pairs['finished_latents']}/{pairs['expected_prompts']} "
            f"partial={pairs['partial_files']} summary={str(pairs['summary']).lower()} "
            f"union_summary={str(pairs['union_summary']).lower()} "
            f"finished_run={str(pairs['finished_run']).lower()}"
        ),
    ])
    if report.get("v3_log_tail"):
        lines.append(f"  log_tail={report['v3_log_tail']}")
    lines.extend(["", "quota"])
    for account in ("primary", "secondary"):
        row = report["quota"][account]
        lines.append(
            f"  {account} source={row.get('source')} "
            f"gpu_used={row.get('gpu_used', '?')} "
            f"gpu_remaining={row.get('gpu_remaining', '?')} "
            f"gpu_total={row.get('gpu_total', '?')} "
            f"gpu_refresh={row.get('gpu_refresh', '?')} "
            f"tpu_remaining={row.get('tpu_remaining', '?')} "
            f"push_allowed={str(row.get('push_allowed')).lower()} "
            f"reason={row.get('reason')}"
        )
        cached = row.get("cached")
        if cached:
            lines.append(
                f"    cached gpu_remaining={cached.get('gpu_remaining')} "
                f"gpu_refresh={cached.get('gpu_refresh')}"
            )
    meta = report["gate_metadata"]
    lines.extend([
        "",
        "gate_metadata",
        (
            f"  ok={str(meta['ok']).lower()} machine_shape={meta.get('machine_shape')} "
            f"enable_gpu={meta.get('enable_gpu')} enable_tpu={meta.get('enable_tpu')} "
            f"dataset_sources_empty={str(meta.get('dataset_sources_empty')).lower()} "
            f"texture_mounts_match={str(meta.get('texture_mounts_match')).lower()}"
        ),
        "",
        "push_order",
        "  1 poll primary quota; stop when gpu_remaining is 0.00h",
        "  2 push notebooks/kaggle_short_reno_gate once",
        "  3 after the gate session is idle and quota is still above 0, push resume shard 0 then shard 1",
        "  4 noun gate on the gate best PNGs: bird, square tin, separate volcano",
        "  5 only if all three pass, print and run the CUDA BLIP command",
        "",
        "blip_command",
        "  .venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command",
    ])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-poll", action="store_true", help="print cached quota and skip Kaggle")
    args = parser.parse_args(argv)
    report = collect(poll=not args.no_poll)
    sys.stdout.write(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
