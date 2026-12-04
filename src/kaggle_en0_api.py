#!/usr/bin/env python3
"""Kaggle REST helpers bound to Wi-Fi (en0) to bypass Happ VPN 403 egress.

Happ/utun4 sends traffic via datacenter IP that Kaggle edge-blocks (HTTP 403).
Binding to en0 (LAN IP) restores API access. Not Equal-cat.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS = Path.home() / ".kaggle/accounts"
IFACE = "en0"
BASE = "https://www.kaggle.com/api/v1"


def _creds(slot: str) -> tuple[str, str]:
    data = json.loads((ACCOUNTS / slot / "kaggle.json").read_text())
    return data["username"], data["key"]


def _curl_json(slot: str, path: str, *, method: str = "GET", data: Path | None = None, timeout: int = 120) -> tuple[int, str]:
    user, key = _creds(slot)
    cmd = [
        "curl",
        "-sS",
        "--max-time",
        str(timeout),
        "--interface",
        IFACE,
        "-u",
        f"{user}:{key}",
        "-H",
        "Content-Type: application/json",
        "-X",
        method,
    ]
    if data is not None:
        cmd.extend(["--data-binary", f"@{data}"])
    cmd.append(f"{BASE}{path}")
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = (p.stdout or "") + (("\n" + p.stderr) if p.stderr else "")
    return p.returncode, out.strip()


def kernel_status(slot: str, owner: str, slug: str) -> str:
    code, text = _curl_json(slot, f"/kernels/status?userName={owner}&kernelSlug={slug}")
    if code != 0:
        return f"CURL_FAIL:{text[-120:]}"
    try:
        st = json.loads(text).get("status", "unknown")
    except json.JSONDecodeError:
        if "403" in text or "Forbidden" in text:
            return "FORBIDDEN"
        return f"BAD_JSON:{text[:80]}"
    mapping = {
        "queued": "QUEUED",
        "running": "RUNNING",
        "complete": "COMPLETE",
        "error": "ERROR",
        "cancelled": "CANCELLED",
        "cancelRequested": "CANCELLED",
    }
    return mapping.get(str(st).lower(), str(st).upper())


def kernel_logs(slot: str, owner: str, slug: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    user, key = _creds(slot)
    # logs endpoint historically HTML-wrapped; still capture raw for grep
    cmd = [
        "curl",
        "-sS",
        "--max-time",
        "180",
        "--interface",
        IFACE,
        "-u",
        f"{user}:{key}",
        f"{BASE}/kernels/output?userName={owner}&kernelSlug={slug}",
    ]
    # Prefer kernels/status companion: download output zip via CLI fallback if needed.
    # Capture logs list endpoint used by older CLI.
    cmd[-1] = f"https://www.kaggle.com/api/v1/kernels/kernels/output?userName={owner}&kernelSlug={slug}"
    # Use documented output download URL pattern from kaggle CLI:
    url = f"https://www.kaggle.com/api/v1/kernels/output/download/{owner}/{slug}"
    cmd = [
        "curl",
        "-sS",
        "-L",
        "--max-time",
        "1800",
        "--interface",
        IFACE,
        "-u",
        f"{user}:{key}",
        "-o",
        str(dest),
        url,
    ]
    subprocess.run(cmd, check=False)
    return dest


def push_notebook(slot: str, folder: Path) -> str:
    """Push via `kaggle` after forcing traffic with curl is hard; use en0-bound HTTP proxy.

    We shell out to a tiny local forwarder is overkill. Instead: temporarily call
    kaggle with ALL_PROXY unset and hope SO_BIND — fall back to documenting 403.

    Practical approach: use curl multipart push compatible with KernelsApiService/SaveKernel.
    """
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    code_file = folder / meta["code_file"]
    if not code_file.is_file():
        raise FileNotFoundError(code_file)
    # Build SaveKernel request blob (same shape kaggle CLI uses).
    payload = {
        "id": meta.get("id"),
        "slug": meta["id"].split("/", 1)[-1] if "/" in str(meta.get("id", "")) else meta.get("id"),
        "newTitle": meta.get("title"),
        "text": code_file.read_text(),
        "language": meta.get("language", "python"),
        "kernelType": meta.get("kernel_type", "notebook"),
        "isPrivate": bool(meta.get("is_private", False)),
        "enableGpu": bool(meta.get("enable_gpu", True)),
        "enableTpu": bool(meta.get("enable_tpu", False)),
        "enableInternet": bool(meta.get("enable_internet", True)),
        "datasetDataSources": meta.get("dataset_sources") or [],
        "competitionDataSources": meta.get("competition_sources") or [],
        "kernelDataSources": meta.get("kernel_sources") or [],
        "modelDataSources": meta.get("model_sources") or [],
        "categoryIds": [],
        "dockerImagePinningType": "Original",
    }
    # machine shape if present
    if meta.get("machine_shape"):
        payload["machineShape"] = meta["machine_shape"]
    tmp = folder / ".en0_push_payload.json"
    tmp.write_text(json.dumps(payload))
    code, text = _curl_json(slot, "/kernels/push", method="POST", data=tmp, timeout=300)
    tmp.unlink(missing_ok=True)
    return text if code == 0 else f"push_curl_fail:{text[-300:]}"


def poll_once() -> dict:
    gates = (
        ("tertiary", "cyrusgreatpowerful", "reno-short-multireward-gate-v1"),
        ("quaternary", "meysamaghili425354", "reno-short-multireward-gate-v1"),
    )
    out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gate": {}}
    for slot, owner, slug in gates:
        out["gate"][slot] = kernel_status(slot, owner, slug)
    return out


if __name__ == "__main__":
    print(json.dumps(poll_once(), indent=2))
