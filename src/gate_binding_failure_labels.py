#!/usr/bin/env python3
"""Ask a free OpenRouter model for gate failure labels and negative prompts.

The labels are a Dec 5 Read checklist. They do not replace GATE_PROMPTS and
they are not written into the Kaggle notebook. Paid models are not called.
A completion with nonzero cost is discarded.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

from short_reno_gate_entry import GATE_DIGEST, GATE_PROMPTS, gate_digest  # noqa: E402

OUT = ROOT / "artifacts/gate_binding_failure_labels_2026-12-01"
API_BASE = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
MODELS = (
    "openrouter/free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
)
HARD_NEEDLES = {
    "color_val:136": ("bird", "bear"),
    "shape_val:83": ("square", "tin"),
    "shape_val:181": ("volcano", "cone"),
}
NEGATION = ("no ", "not ", "without", "avoid", "missing", "fused", "only ")
LABEL_RE = re.compile(r"[^a-z0-9]+")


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


def _snake(value: str) -> str:
    lowered = LABEL_RE.sub("_", value.strip().lower()).strip("_")
    return lowered[:48]


def _clean_sentence(value: str, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def _request(api_key: str, model: str, user: str) -> tuple[dict, float, str]:
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 3500,
        "reasoning": {"effort": "none"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You label failure modes for compositional text-to-image prompts. "
                    "Return JSON only, with key items: a list of objects "
                    "{prompt_id, failure_modes, read_checklist, negative_prompt, "
                    "alternate_negative_prompts, binding_critique}. "
                    "failure_modes is 2 to 4 short snake_case labels. "
                    "read_checklist is 2 to 3 short ASCII checks for a human looking at the image. "
                    "negative_prompt is one ASCII sentence under 180 characters saying what must "
                    "NOT appear. It is not a replacement prompt. "
                    "alternate_negative_prompts is one extra sentence of the same kind. "
                    "binding_critique is one ASCII sentence under 220 characters on how an "
                    "attribute can leak onto the wrong object. "
                    "Do not copy the official sentence. Keep prompt_id unchanged."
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
            "X-Title": "RIML gate failure labels",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    message = body["choices"][0]["message"] or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        finish = body["choices"][0].get("finish_reason")
        raise RuntimeError(f"empty content finish={finish} model={body.get('model')}")
    parsed = _parse_json_object(content)
    usage = body.get("usage") or {}
    cost = usage.get("cost")
    if cost is None:
        cost = (usage.get("cost_details") or {}).get("upstream_inference_cost")
    routed = str(body.get("model") or model)
    if float(cost or 0.0) > 0:
        raise RuntimeError(f"nonzero cost {cost} model={routed}")
    if "gpt-4o" in routed:
        raise RuntimeError(f"refusing routed paid model {routed}")
    return parsed, float(cost or 0.0), routed


def _user_message(rows: list[dict]) -> str:
    listed = [
        {"prompt_id": row["prompt_id"], "category": row["category"], "official_text": row["text"]}
        for row in rows
    ]
    return (
        "Label every prompt. negative_prompt must not quote official_text. "
        "For color_val:136 include a missed bird and a bear-only failure. "
        "For shape_val:83 include a missing square tin and a round-only tin. "
        "For shape_val:181 include a missing separate cone or volcano and a single fused peak. "
        "Return one item per prompt_id.\n"
        + json.dumps({"prompts": listed}, ensure_ascii=True)
    )


def _as_list(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return []


def _validate_item(item: dict, source: dict) -> tuple[dict | None, dict | None]:
    prompt_id = str(item.get("prompt_id") or "")
    if prompt_id != source["prompt_id"]:
        return None, {"prompt_id": prompt_id, "reason": "unknown_or_duplicate"}
    official = " ".join(source["text"].lower().split())
    modes = [_snake(item) for item in _as_list(item.get("failure_modes"))]
    modes = [mode for mode in modes if len(mode) >= 3]
    checklist = [_clean_sentence(item, 160) for item in _as_list(item.get("read_checklist"))]
    checklist = [item for item in checklist if len(item) >= 8 and item.isascii()]
    negative = _clean_sentence(item.get("negative_prompt"), 200)
    alternates = [_clean_sentence(item, 200) for item in _as_list(item.get("alternate_negative_prompts"))]
    critique = _clean_sentence(item.get("binding_critique"), 240)
    negatives = [negative, *alternates]
    joined = " ".join([*modes, *checklist, negative, critique, *alternates]).lower()

    def bad(reason: str) -> tuple[None, dict]:
        return None, {"prompt_id": prompt_id, "reason": reason, "negative_prompt": negative}

    if len(modes) < 2 or len(checklist) < 2:
        return bad("too_few_labels")
    if not negative.isascii() or len(negative) < 12 or negative.lower() == official or official in negative.lower():
        return bad("bad_negative_prompt")
    if not any(token in negative.lower() for token in NEGATION):
        return bad("negative_prompt_has_no_negation")
    if not critique.isascii() or len(critique) < 20 or critique.lower() == official or official in critique.lower():
        return bad("bad_critique")
    clean_alternates = []
    for text in alternates:
        lowered = text.lower()
        if text.isascii() and len(text) >= 12 and lowered != official and official not in lowered:
            if any(token in lowered for token in NEGATION):
                clean_alternates.append(text)
    needles = HARD_NEEDLES.get(prompt_id, ())
    missing = [needle for needle in needles if needle not in joined and f"{needle}s" not in joined]
    if missing:
        return bad("missing_hard_noun:" + ",".join(missing))
    return {
        "prompt_id": prompt_id,
        "category": source["category"],
        "official_text": source["text"],
        "failure_modes": modes[:4],
        "read_checklist": checklist[:3],
        "negative_prompt": negative,
        "alternate_negative_prompts": clean_alternates[:2],
        "binding_critique": critique,
        "replaces_official_prompt": False,
    }, None


def _validate(raw_rows: list[dict], wanted: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    accepted = []
    rejected = []
    seen = set()
    for item in raw_rows:
        prompt_id = str(item.get("prompt_id") or "")
        source = wanted.get(prompt_id)
        if source is None or prompt_id in seen:
            rejected.append({"prompt_id": prompt_id, "reason": "unknown_or_duplicate"})
            continue
        seen.add(prompt_id)
        good, bad = _validate_item(item, source)
        if good is None:
            rejected.append(bad or {"prompt_id": prompt_id, "reason": "rejected"})
            continue
        accepted.append(good)
    for prompt_id in wanted:
        if prompt_id not in seen:
            rejected.append({"prompt_id": prompt_id, "reason": "absent"})
    return accepted, rejected


def main() -> int:
    if gate_digest() != GATE_DIGEST:
        raise SystemExit("gate digest drifted")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is unset; no labels were invented")
    errors = []
    accepted: list[dict] = []
    rejected: list[dict] = []
    model_used = ""
    spend = 0.0
    raw_payloads = []
    remaining = list(GATE_PROMPTS)
    for model in MODELS:
        if not remaining:
            break
        still: list[dict] = []
        stop_model = False
        for start in range(0, len(remaining), 5):
            if stop_model:
                still.extend(remaining[start:])
                break
            batch = remaining[start : start + 5]
            batch_error = None
            for _attempt in range(2):
                try:
                    raw_payload, cost, model_used = _request(api_key, model, _user_message(batch))
                    spend += cost
                    raw_payloads.append({
                        "model": model_used,
                        "batch": [row["prompt_id"] for row in batch],
                        "parsed": raw_payload,
                    })
                    rows = raw_payload.get("items") if isinstance(raw_payload, dict) else None
                    if not isinstance(rows, list):
                        raise RuntimeError("response has no items list")
                    got, bad = _validate(rows, {row["prompt_id"]: row for row in batch})
                    have = {item["prompt_id"] for item in accepted}
                    accepted.extend(item for item in got if item["prompt_id"] not in have)
                    got_ids = {item["prompt_id"] for item in got}
                    rejected = [old for old in rejected if old["prompt_id"] not in got_ids]
                    for item in bad:
                        if item.get("reason") == "absent":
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
                    batch_error = {
                        "model": model,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:400],
                        "body": detail,
                    }
                    paid = isinstance(exc, urllib.error.HTTPError) and exc.code == 402
                    if paid or "nonzero cost" in str(exc) or "gpt-4o" in str(exc):
                        stop_model = True
                        break
            if batch_error is not None:
                errors.append(batch_error)
                still.extend(batch)
                if stop_model:
                    still.extend(remaining[start + 5 :])
                    break
        remaining = still
    got_ids = {item["prompt_id"] for item in accepted}
    rejected = [item for item in rejected if item["prompt_id"] not in got_ids]
    seen_rejected = {item["prompt_id"] for item in rejected}
    for row in GATE_PROMPTS:
        if row["prompt_id"] not in got_ids and row["prompt_id"] not in seen_rejected:
            rejected.append({"prompt_id": row["prompt_id"], "reason": "unresolved"})
    by_id = {row["prompt_id"]: row for row in accepted}
    ordered = [by_id[row["prompt_id"]] for row in GATE_PROMPTS if row["prompt_id"] in by_id]
    hard_ids = list(HARD_NEEDLES)
    payload = {
        "schema": "gate-binding-failure-labels-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "source": "openrouter",
        "model": model_used,
        "spend_usd": spend,
        "paid_models_called": False,
        "official_gate_digest_sha256": GATE_DIGEST,
        "not_a_substitute_for_the_15_gate_prompts": True,
        "replaces_gate_prompts": False,
        "do_not_edit_kaggle_notebook": True,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "feed": (
            "Failure labels and negative prompts for the Dec 5 Read. "
            "Do not put this text in notebooks/kaggle_short_reno_gate."
        ),
        "n_requested": 15,
        "n_accepted": len(ordered),
        "n_rejected": len(rejected),
        "hard_prompt_ids": hard_ids,
        "hard_prompts_accepted": [prompt_id for prompt_id in hard_ids if prompt_id in got_ids],
        "items": ordered,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    _write(OUT / "labels.json", payload)
    _write(OUT / "rejected.json", {"rejected": rejected, "errors": errors})
    if raw_payloads:
        _write(OUT / "raw_calls.json", {"calls": raw_payloads, "spend_usd": spend})
    print(json.dumps({
        "n_accepted": len(ordered),
        "n_rejected": len(rejected),
        "hard_prompts_accepted": payload["hard_prompts_accepted"],
        "model": model_used,
        "spend_usd": spend,
        "errors": len(errors),
        "equal_cat_scored": False,
        "replaces_gate_prompts": False,
    }))
    return 0 if ordered else 1


if __name__ == "__main__":
    raise SystemExit(main())
