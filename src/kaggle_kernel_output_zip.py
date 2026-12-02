#!/usr/bin/env python3
"""Download a COMPLETE kernel's output zip via authenticated DownloadKernelOutputZip.

Per-file CDN URLs from ListKernelSessionOutput often return HTML 403 (~1KB stubs).
The session zip endpoint streams a real application/zip when called with Bearer auth.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import (
    ApiDownloadKernelOutputZipRequest,
    ApiGetKernelSessionStatusRequest,
    ApiListKernelSessionOutputRequest,
)

DEFAULT_ENDPOINT = (
    "https://www.kaggle.com/api/v1/kernels.KernelsApiService/DownloadKernelOutputZip"
)


def set_token(token_path: Path) -> str:
    token = token_path.read_text().strip()
    os.environ["KAGGLE_API_TOKEN"] = token
    os.environ.pop("KAGGLE_USERNAME", None)
    os.environ.pop("KAGGLE_KEY", None)
    return token


def is_html(data: bytes) -> bool:
    head = data[:400].decode("utf-8", "ignore").lower()
    return "<html" in head or "<!doctype" in head


def resolve_session_id(api: KaggleApi, owner: str, slug: str) -> int:
    with api.build_kaggle_client() as kaggle:
        st = ApiGetKernelSessionStatusRequest()
        st.user_name = owner
        st.kernel_slug = slug
        status = kaggle.kernels.kernels_api_client.get_kernel_session_status(st)
        for attr in ("session_id", "kernel_session_id", "id"):
            value = getattr(status, attr, None)
            if isinstance(value, int) and value > 0:
                return value

        req = ApiListKernelSessionOutputRequest()
        req.user_name = owner
        req.kernel_slug = slug
        api._set_paging(req, 5, None)
        resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
        for item in resp.files or []:
            url = getattr(item, "url", "") or ""
            if "/kf/" not in url:
                continue
            part = url.split("/kf/", 1)[1].split("/", 1)[0]
            if part.isdigit():
                return int(part)
    raise RuntimeError(f"could not resolve session id for {owner}/{slug}")


def _validate_zip(path: Path) -> dict | None:
    if not path.is_file() or path.stat().st_size < 4096:
        return None
    magic = path.read_bytes()[:4]
    if magic[:2] != b"PK" or not zipfile.is_zipfile(path):
        return None
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    return {
        "ok": True,
        "bytes": path.stat().st_size,
        "path": str(path),
        "n_entries": len(names),
        "sample_names": names[:20],
    }


def download_session_zip_curl(
    token: str,
    session_id: int,
    dest: Path,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    max_attempts: int = 6,
) -> dict:
    """Reliable path: curl --http1.1 (HTTP/2 framing often resets mid-stream)."""
    import subprocess

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    last_error = None
    for attempt in range(1, max_attempts + 1):
        if tmp.exists():
            tmp.unlink()
        cmd = [
            "curl",
            "--http1.1",
            "-L",
            "--fail",
            "--retry",
            "3",
            "--retry-delay",
            "5",
            "--retry-all-errors",
            "-H",
            f"Authorization: Bearer {token}",
            "-H",
            "Content-Type: application/json",
            "-H",
            "User-Agent: kaggle-api/v1",
            "-X",
            "POST",
            endpoint,
            "-d",
            json.dumps({"kernelSessionId": int(session_id)}),
            "-o",
            str(tmp),
            "--max-time",
            "0",
            "--connect-timeout",
            "60",
        ]
        print(f"  curl attempt {attempt}/{max_attempts}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            last_error = f"curl exit {proc.returncode}: {proc.stderr[-400:]}"
            time.sleep(min(2 ** attempt, 30))
            continue
        validated = _validate_zip(tmp)
        if not validated:
            preview = tmp.read_bytes()[:200] if tmp.exists() else b""
            last_error = f"invalid zip after curl: {preview!r}"
            time.sleep(min(2 ** attempt, 30))
            continue
        tmp.replace(dest)
        validated["path"] = str(dest)
        validated["attempts"] = attempt
        validated["method"] = "curl_http1.1"
        return validated
    return {"ok": False, "error": last_error, "path": str(dest)}


def download_session_zip(
    token: str,
    session_id: int,
    dest: Path,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    chunk_size: int = 1024 * 1024,
    max_attempts: int = 8,
    timeout: tuple[float, float] = (30.0, 600.0),
    prefer_curl: bool = True,
) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if prefer_curl:
        result = download_session_zip_curl(
            token, session_id, dest, endpoint=endpoint, max_attempts=max(3, max_attempts // 2)
        )
        if result.get("ok"):
            return result
        print(f"  curl path failed ({result.get('error')}); falling back to requests", flush=True)

    tmp = dest.with_suffix(dest.suffix + ".partial")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "kaggle-api/v1",
        "Accept": "*/*",
    }
    payload = {"kernelSessionId": int(session_id)}
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            with requests.Session() as session:
                session.mount(
                    "https://",
                    requests.adapters.HTTPAdapter(max_retries=0),
                )
                resp = session.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    stream=True,
                    timeout=timeout,
                )
                if resp.status_code != 200:
                    body = resp.content[:300]
                    last_error = f"HTTP {resp.status_code}: {body!r}"
                    time.sleep(min(2 ** attempt, 30))
                    continue

                ctype = (resp.headers.get("content-type") or "").lower()
                first = next(resp.iter_content(chunk_size=min(chunk_size, 65536)), b"")
                if not first:
                    last_error = "empty body"
                    time.sleep(min(2 ** attempt, 30))
                    continue
                if is_html(first) or "text/html" in ctype:
                    last_error = f"html stub ({len(first)} bytes)"
                    time.sleep(min(2 ** attempt, 30))
                    continue

                written = 0
                with open(tmp, "wb") as handle:
                    handle.write(first)
                    written += len(first)
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        written += len(chunk)
                        if written % (25 * 1024 * 1024) < chunk_size:
                            print(f"  ... {written / 1e6:.1f} MB", flush=True)

            if written < 4096:
                last_error = f"too small ({written} bytes)"
                time.sleep(min(2 ** attempt, 30))
                continue

            magic = tmp.read_bytes()[:4]
            if magic[:2] != b"PK" or not zipfile.is_zipfile(tmp):
                last_error = f"not a zip (magic={magic!r})"
                time.sleep(min(2 ** attempt, 30))
                continue

            tmp.replace(dest)
            validated = _validate_zip(dest)
            assert validated is not None
            validated["attempts"] = attempt
            validated["method"] = "requests"
            return validated
        except (requests.RequestException, OSError) as exc:
            last_error = str(exc)
            print(f"  attempt {attempt}/{max_attempts} failed: {exc}", flush=True)
            time.sleep(min(2 ** attempt, 30))

    return {"ok": False, "error": last_error, "path": str(dest)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--session-id", type=int, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    token = set_token(args.token_file)
    api = KaggleApi()
    api.authenticate()

    session_id = args.session_id
    if session_id is None:
        session_id = resolve_session_id(api, args.owner, args.slug)
    print(f"session_id={session_id}", flush=True)
    print(f"dest={args.dest}", flush=True)

    result = download_session_zip(token, session_id, args.dest)
    report = {
        "schema": "kaggle-kernel-output-zip-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "owner": args.owner,
        "slug": args.slug,
        "session_id": session_id,
        **result,
    }
    report_path = args.report or (args.dest.parent / "download_report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
