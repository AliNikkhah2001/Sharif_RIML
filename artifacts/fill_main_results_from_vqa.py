#!/usr/bin/env python3
"""Post-COMPLETE: download vqav9 summary if needed, regenerate tables, rebuild PDF.

Does not invent scores. Recovery stays withheld without teacher_gain_gate.
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "kaggle_vqa_v9_primary"
SLUG = "heldout-vqa-followup-vqav9"
KERNEL = f"alinikkhah2001/{SLUG}"


def token() -> str:
    return (Path.home() / ".kaggle/accounts/primary/access_token").read_text().strip()


def api_get(url: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token()}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def download_rel(rel: str, dest: Path) -> None:
    quoted = urllib.parse.quote(rel, safe="/")
    url = (
        "https://www.kaggle.com/api/v1/kernels/output/download/"
        f"alinikkhah2001/{SLUG}/{quoted}"
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token()}"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def ensure_summary() -> Path:
    local = OUT / "vqa_summary.json"
    if local.is_file():
        return local
    OUT.mkdir(parents=True, exist_ok=True)
    page = api_get(
        "https://www.kaggle.com/api/v1/kernels/output?"
        f"userName=alinikkhah2001&kernelSlug={SLUG}"
    )
    names = []
    for f in page.get("files") or []:
        name = f.get("fileName") or f.get("name") or ""
        names.append(name)
        if name.endswith("vqa_summary.json") or name == "vqa_summary.json":
            download_rel(name, local)
            return local
        if name.endswith("vqa_report.json"):
            download_rel(name, OUT / "vqa_report.json")
    # recursive search via page tokens omitted; try common relative paths
    for rel in (
        "vqa-followup-vqav9/vqa_summary.json",
        "vqa_summary.json",
    ):
        try:
            download_rel(rel, local)
            if local.is_file() and local.stat().st_size > 10:
                return local
        except Exception as exc:
            print("try", rel, exc, flush=True)
    raise FileNotFoundError(f"vqa_summary.json not found among {names[:40]}")


def main() -> int:
    summary_path = ensure_summary()
    summary = json.loads(summary_path.read_text())
    table = summary.get("by_category_method") or {}
    if not table:
        print("empty by_category_method", summary_path)
        return 2
    print("summary", summary_path, "cats", sorted(table.keys()), flush=True)
    subprocess.check_call(
        [sys.executable, str(ROOT / "reports/results/gen_tables_from_json.py")],
        cwd=str(ROOT),
    )
    subprocess.check_call(
        [sys.executable, str(ROOT / "artifacts/_prepare_report_measured.py")],
        cwd=str(ROOT),
    )
    # Update execution-status bullet to COMPLETE if still says In progress
    body = ROOT / "reports/report-body.tex"
    text = body.read_text()
    old = (
        "\\item \\textbf{In progress (official VQA).} \\texttt{heldout-vqa-followup-vqav9}"
    )
    new = (
        "\\item \\textbf{Complete (official VQA).} \\texttt{heldout-vqa-followup-vqav9}"
    )
    if old in text:
        text = text.replace(old, new, 1)
        text = text.replace(
            "\\item \\textbf{Pending / BLOCKED for Main Results.} Official category VQA numbers and gated recovery until audited \\path{vqa\\_summary.json} lands. Do not invent scores.",
            "\\item \\textbf{Main Results.} Category VQA table filled from audited \\path{artifacts/kaggle\\_vqa\\_v9\\_primary/vqa\\_summary.json}; Recovery\\% withheld without a predeclared teacher-gain gate.",
            1,
        )
        body.write_text(text)
        print("updated report-body execution status", flush=True)
    subprocess.check_call(
        ["make", "variant-1-balanced.pdf"],
        cwd=str(ROOT / "reports"),
    )
    print("DONE PDF", ROOT / "reports/variant-1-balanced.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
