"""Vertex AI (Gemini) prompt expansion / audit helper.

Uses Application Default Credentials. Does not store keys.
Intended for text-only inventory and coverage audits — not image generation
for mapper training.

Example:
  export GOOGLE_CLOUD_PROJECT=your-project
  export GOOGLE_CLOUD_LOCATION=us-central1
  # gcloud auth application-default login
  python -m src.vertex_prompt_pipeline --mode smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _client(project: str, location: str):
    try:
        import vertexai
        from vertexai.generative_models import GenerativeModel
    except ImportError as exc:
        raise RuntimeError(
            "google-cloud-aiplatform is required: pip install google-cloud-aiplatform"
        ) from exc
    vertexai.init(project=project, location=location)
    model_name = os.environ.get("VERTEX_GEMINI_MODEL", "gemini-2.0-flash-001")
    return GenerativeModel(model_name)


def smoke(project: str, location: str) -> dict:
    model = _client(project, location)
    prompt = (
        "Return strict JSON with key prompts as a list of 2 strings. "
        "Each must look like 'a red cup and a blue plate'."
    )
    resp = model.generate_content(
        prompt,
        generation_config={"temperature": 0.4, "response_mime_type": "application/json"},
    )
    text = resp.text or ""
    parsed = json.loads(text)
    return {"ok": True, "model": os.environ.get("VERTEX_GEMINI_MODEL", "gemini-2.0-flash-001"),
            "sample": parsed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke",), default="smoke")
    parser.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"))
    parser.add_argument("--location", default=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/vertex_smoke_result.json"))
    args = parser.parse_args(argv)
    if not args.project:
        print("ERROR: set --project or GOOGLE_CLOUD_PROJECT", file=sys.stderr)
        print("Then: gcloud auth application-default login", file=sys.stderr)
        return 2
    try:
        result = smoke(args.project, args.location)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
