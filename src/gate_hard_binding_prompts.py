#!/usr/bin/env python3
"""Ask an LLM API for hard-binding rewrites of the 15 official gate prompts.

The rewrites are diagnostic text for a later ReNO or TTO run. They do not
replace GATE_PROMPTS and they are not an Equal-cat score. Rows that drop a
required token are rejected and are not filled in by hand.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

from short_reno_gate_entry import GATE_DIGEST, GATE_PROMPTS, gate_digest  # noqa: E402

OUT = ROOT / "artifacts/gate_hard_binding_prompts_2026-12-01"
API_BASE = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
MODELS = ("openrouter/free", "nvidia/nemotron-3.5-lightning:free")
REQUIRED_TOKENS = {
    "color_val:12": ("red", "bear", "brown", "book"),
    "color_val:134": ("yellow", "book", "red", "vase"),
    "color_val:136": ("brown", "bird", "blue", "bear"),
    "color_val:193": ("yellow", "leaf", "green", "butterfly"),
    "color_val:281": ("stoplight", "yellow", "snow"),
    "shape_val:181": ("pyramid", "mountain", "conical", "volcano"),
    "shape_val:297": ("big", "elephant", "small", "mouse"),
    "shape_val:83": ("round", "cookie", "square", "tin"),
    "shape_val:91": ("big", "tiger", "small", "kitten"),
    "shape_val:96": ("big", "elephant", "small", "cricket"),
    "texture_val:132": ("rubber", "tire", "fluffy", "rug"),
    "texture_val:15": ("leather", "wallet", "glass", "window"),
    "texture_val:207": ("metallic", "bracelet", "fabric", "jacket"),
    "texture_val:30": ("plastic", "container", "glass", "jar"),
    "texture_val:72": ("rubber", "tire", "plastic", "bottle"),
}


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n")
    tmp.replace(path)


def _parse_json_object(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise RuntimeError("model content has no JSON object")
    return json.loads(text[start : end + 1])


def _request(api_key: str, model: str, user: str) -> tuple[dict, float, str]:
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 4000,
        "reasoning": {"effort": "none"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You rewrite compositional text-to-image prompts so each attribute stays "
                    "on its own object. Return JSON only, with key rewrites: a list of "
                    "objects {prompt_id, synthetic_text}. Keep the same two objects and the "
                    "same attributes. Do not add a third object. Say the two objects are "
                    "separate and that attributes must not move onto the other object. One "
                    "ASCII sentence under 240 characters. Keep prompt_id unchanged."
                ),
            },
            {"role": "user", "content": user},
        ],
    }
    request = urllib.request.Request(
        API_BASE.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://local.research.pipeline",
            "X-Title": "RIML gate hard-binding rewrites",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode("utf-8"))
    message = body["choices"][0]["message"] or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        finish = body["choices"][0].get("finish_reason")
        raise RuntimeError(f"empty content finish={finish} model={body.get('model')}")
    try:
        parsed = _parse_json_object(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"json_decode {exc}: {content[:240]}") from exc
    usage = body.get("usage") or {}
    cost = usage.get("cost")
    if cost is None:
        cost = (usage.get("cost_details") or {}).get("upstream_inference_cost")
    return parsed, float(cost or 0.0), str(body.get("model") or model)


def _user_message(rows: list[dict]) -> str:
    listed = [
        {"prompt_id": row["prompt_id"], "category": row["category"], "official_text": row["text"]}
        for row in rows
    ]
    return (
        "Rewrite every prompt below. synthetic_text must not copy official_text. "
        "Add an explicit clause that the two objects are separate and that each attribute stays on its own object. "
        "Return one rewrite per prompt_id.\n"
        + json.dumps({"prompts": listed}, ensure_ascii=True)
    )


def _validate(raw_rows: list[dict], wanted: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    accepted = []
    rejected = []
    seen = set()
    for item in raw_rows:
        prompt_id = str(item.get("prompt_id") or "")
        text = " ".join(str(item.get("synthetic_text") or "").split())
        source = wanted.get(prompt_id)
        if source is None or prompt_id in seen:
            rejected.append({"prompt_id": prompt_id, "reason": "unknown_or_duplicate", "synthetic_text": text})
            continue
        seen.add(prompt_id)
        lowered = text.lower()
        official = " ".join(source["text"].lower().split())
        if lowered == official:
            rejected.append({
                "prompt_id": prompt_id,
                "reason": "identical_to_official",
                "missing_tokens": [],
                "synthetic_text": text,
            })
            continue
        missing = [token for token in REQUIRED_TOKENS[prompt_id] if token not in lowered]
        if not text or not text.isascii() or len(text) > 240 or missing:
            rejected.append({
                "prompt_id": prompt_id,
                "reason": "missing_tokens" if missing else "empty_or_too_long_or_non_ascii",
                "missing_tokens": missing,
                "synthetic_text": text,
            })
            continue
        accepted.append({
            "prompt_id": prompt_id,
            "category": source["category"],
            "official_text": source["text"],
            "synthetic_text": text,
            "required_tokens": list(REQUIRED_TOKENS[prompt_id]),
            "replaces_official_prompt": False,
        })
    missing_ids = [prompt_id for prompt_id in wanted if prompt_id not in seen]
    for prompt_id in missing_ids:
        rejected.append({"prompt_id": prompt_id, "reason": "absent", "synthetic_text": ""})
    return accepted, rejected


def main() -> int:
    if gate_digest() != GATE_DIGEST:
        raise SystemExit("gate digest drifted")
    if set(REQUIRED_TOKENS) != {row["prompt_id"] for row in GATE_PROMPTS}:
        raise SystemExit("required tokens do not cover the 15 gate prompts")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is unset; no rewrites were invented")
    wanted = {row["prompt_id"]: row for row in GATE_PROMPTS}
    errors = []
    accepted: list[dict] = []
    rejected: list[dict] = []
    model_used = ""
    spend = 0.0
    raw_payload = None
    remaining = list(GATE_PROMPTS)
    for model in MODELS:
        if not remaining:
            break
        still: list[dict] = []
        for start in range(0, len(remaining), 5):
            batch = remaining[start : start + 5]
            batch_error = None
            for _attempt in range(2):
                try:
                    raw_payload, cost, model_used = _request(api_key, model, _user_message(batch))
                    spend += cost
                    rows = raw_payload.get("rewrites") if isinstance(raw_payload, dict) else None
                    if not isinstance(rows, list):
                        raise RuntimeError("response has no rewrites list")
                    got, bad = _validate(rows, {row["prompt_id"]: row for row in batch})
                    have = {item["prompt_id"] for item in accepted}
                    accepted.extend(item for item in got if item["prompt_id"] not in have)
                    got_ids = {item["prompt_id"] for item in got}
                    rejected = [old for old in rejected if old["prompt_id"] not in got_ids]
                    for item in bad:
                        if item["reason"] == "absent":
                            continue
                        rejected = [old for old in rejected if old["prompt_id"] != item["prompt_id"]]
                        rejected.append(item)
                    missing_rows = [row for row in batch if row["prompt_id"] not in got_ids]
                    if missing_rows and _attempt == 0:
                        batch = missing_rows
                        continue
                    still.extend(missing_rows)
                    batch_error = None
                    break
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError,
                        TypeError, json.JSONDecodeError, RuntimeError) as exc:
                    detail = ""
                    if isinstance(exc, urllib.error.HTTPError):
                        try:
                            detail = exc.read().decode("utf-8", errors="replace")[:300]
                        except Exception:
                            detail = ""
                    batch_error = {"model": model, "error_type": type(exc).__name__, "error": str(exc)[:400], "body": detail}
                    if isinstance(exc, urllib.error.HTTPError) and exc.code not in (402, 404, 429):
                        break
            if batch_error is not None:
                errors.append(batch_error)
                still.extend(batch)
                if batch_error["error_type"] == "HTTPError" and "402" not in batch_error["error"] and "404" not in batch_error["error"] and "429" not in batch_error["error"]:
                    still.extend(remaining[start + 5 :])
                    break
        remaining = still
    got_ids = {item["prompt_id"] for item in accepted}
    rejected = [item for item in rejected if item["prompt_id"] not in got_ids]
    seen_rejected = {item["prompt_id"] for item in rejected}
    for row in GATE_PROMPTS:
        if row["prompt_id"] not in got_ids and row["prompt_id"] not in seen_rejected:
            rejected.append({"prompt_id": row["prompt_id"], "reason": "unresolved", "synthetic_text": ""})
    by_id = {row["prompt_id"]: row for row in accepted}
    ordered = [by_id[row["prompt_id"]] for row in GATE_PROMPTS if row["prompt_id"] in by_id]
    payload = {
        "schema": "gate-hard-binding-prompts-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "source": "openrouter",
        "model": model_used,
        "spend_usd": spend,
        "official_gate_digest_sha256": GATE_DIGEST,
        "not_a_substitute_for_the_15_gate_prompts": True,
        "replaces_gate_prompts": False,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "feed": "Diagnostic text only. Do not put these sentences in notebooks/kaggle_short_reno_gate.",
        "n_requested": 15,
        "n_accepted": len(ordered),
        "n_rejected": len(rejected),
        "prompts": ordered,
    }
    feed = {
        "schema": "tto-text-feed-v1",
        "role": "diagnostic_hard_binding_rewrites",
        "replaces_gate_prompts": False,
        "do_not_score_as_equal_cat": True,
        "n_prompts": len(ordered),
        "prompts": [
            {"prompt_id": row["prompt_id"], "category": row["category"], "text": row["synthetic_text"]}
            for row in ordered
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    _write(OUT / "prompts.json", payload)
    _write(OUT / "feed_prompts.json", feed)
    _write(OUT / "rejected.json", {"rejected": rejected, "errors": errors})
    if raw_payload is not None:
        _write(OUT / "raw_response.json", raw_payload if isinstance(raw_payload, dict) else {"raw": raw_payload})
    print(json.dumps({
        "n_accepted": len(ordered),
        "n_rejected": len(rejected),
        "model": model_used,
        "spend_usd": spend,
        "errors": len(errors),
        "equal_cat_scored": False,
    }))
    return 0 if ordered else 1


if __name__ == "__main__":
    raise SystemExit(main())
