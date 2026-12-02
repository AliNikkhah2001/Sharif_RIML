#!/usr/bin/env python3
"""Poll VQA vqav9; on terminal state fetch summary/report via API (not full dump)."""
from __future__ import annotations

import json
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNEL = "alinikkhah2001/heldout-vqa-followup-vqav9"
SLUG = "heldout-vqa-followup-vqav9"
OUT = ROOT / "artifacts" / "kaggle_vqa_v9_primary"
AS = ROOT / "artifacts/kaggle_accounts/kaggle_as.sh"


def run(cmd, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def status():
    try:
        r = run(["bash", str(AS), "primary", "kernels", "status", KERNEL], timeout=60)
    except subprocess.TimeoutExpired:
        return "status_timeout"
    except OSError as exc:
        return f"status_oserror:{exc}"
    line = (r.stdout or r.stderr or "").strip().splitlines()
    for L in reversed(line):
        if "status" in L.lower() or "KernelWorkerStatus" in L:
            return L
    return (r.stdout or r.stderr or "").strip()[-200:]


def token() -> str:
    return (Path.home() / ".kaggle/accounts/primary/access_token").read_text().strip()


def api_get(url: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token()}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def list_interesting():
    found = []
    page_token = None
    for _ in range(40):
        q = {"userName": "alinikkhah2001", "kernelSlug": SLUG}
        url = "https://www.kaggle.com/api/v1/kernels/output?" + urllib.parse.urlencode(q)
        if page_token:
            url += "&pageToken=" + urllib.parse.quote(page_token)
        page = api_get(url)
        for f in page.get("files") or []:
            name = f.get("fileName") or f.get("name") or ""
            if any(
                x in name
                for x in (
                    "vqa_summary.json",
                    "vqa_report.json",
                    "audited_results.json",
                    "vqa-color",
                    "vqa-shape",
                    "vqa-texture",
                )
            ):
                found.append(name)
        page_token = page.get("nextPageTokenNullable") or page.get("nextPageToken")
        if not page.get("hasNextPageToken") or not page_token:
            break
    return found


def download_rel(rel: str, dest: Path):
    quoted = urllib.parse.quote(rel, safe="/")
    url = (
        "https://www.kaggle.com/api/v1/kernels/output/download/"
        f"alinikkhah2001/{SLUG}/{quoted}"
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token()}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())


def download_small():
    OUT.mkdir(parents=True, exist_ok=True)
    data = api_get(
        "https://www.kaggle.com/api/v1/kernels/output?"
        "userName=alinikkhah2001&kernelSlug=" + SLUG
    )
    log = data.get("logNullable") or data.get("log") or ""
    (OUT / "console_raw.json").write_text(log if isinstance(log, str) else json.dumps(log))
    found = list_interesting()
    (OUT / "interesting_files.json").write_text(json.dumps(found, indent=2) + "\n")
    for rel in found:
        dest = OUT / Path(rel).name
        try:
            download_rel(rel, dest)
            print("got", dest, dest.stat().st_size, flush=True)
        except Exception as exc:
            print("download fail", rel, exc, flush=True)
    return found


def main():
    print("monitor start", KERNEL, flush=True)
    for _ in range(180):
        st = status()
        print(time.strftime("%H:%M:%S"), st, flush=True)
        upper = st.upper()
        if any(x in upper for x in ("COMPLETE", "ERROR", "CANCEL")):
            print("terminal -> fetch small artifacts", flush=True)
            try:
                print("found", download_small(), flush=True)
            except Exception as exc:
                print("fetch err", exc, flush=True)
            break
        time.sleep(45)
    else:
        print("timeout watching", flush=True)


if __name__ == "__main__":
    main()
