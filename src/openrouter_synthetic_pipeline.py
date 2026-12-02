"""Resumable OpenRouter synthetic prompt expansion pipeline.

Next-best-move design
---------------------
1. Keep Kaggle teacher generation for the real CompBench exploratory scale.
2. In parallel, expand prompt diversity beyond the real-source ceiling using
   OpenRouter-generated compositional prompts.
3. Persist every accepted batch so a crashed run can resume exactly.

Default model choices
---------------------
- Generator: ``openrouter/free``
  Works without remaining paid credits; good enough for candidate prompt drafting.
- Auditor: ``nvidia/nemotron-3.5-lightning:free``
  Second-pass novelty/plausibility filter on a different free route.

If OpenRouter paid credits are available, prefer:
- Generator: ``openai/gpt-4o-mini``
- Auditor: ``deepseek/deepseek-chat``

Both models are overridden via CLI flags. The pipeline never stores API keys.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from tqdm.auto import tqdm

if __package__:
    from . import synthetic_prompt_expansion as synth
    from . import t2i_prompt_manifest as base
else:
    import synthetic_prompt_expansion as synth
    import t2i_prompt_manifest as base


SCHEMA = "openrouter-synthetic-pipeline-v1"
# Defaults prefer currently working free OpenRouter routes. Paid models can be
# selected explicitly when the account has remaining credits.
DEFAULT_GENERATOR = "openrouter/free"
DEFAULT_AUDITOR = "nvidia/nemotron-3.5-lightning:free"
DEFAULT_BASE = "https://openrouter.ai/api/v1"
NON_RETRYABLE_HTTP = {401, 402, 403}


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _usage_cost_usd(body: dict) -> float:
    usage = body.get("usage") or {}
    if usage.get("cost") is not None:
        return float(usage["cost"])
    details = usage.get("cost_details") or {}
    if details.get("upstream_inference_cost") is not None:
        return float(details["upstream_inference_cost"])
    return 0.0


def _chat_completion(*, api_key: str, api_base: str, model: str, system: str, user: str,
                     temperature: float = 0.8, max_retries: int = 6, timeout: int = 120
                     ) -> tuple[dict, float]:
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://local.research.pipeline",
        "X-Title": "RIML synthetic prompt expansion",
    }
    last_error = None
    for attempt in range(max_retries):
        request = urllib.request.Request(
            api_base.rstrip("/") + "/chat/completions",
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return json.loads(content), _usage_cost_usd(body)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                detail = ""
            last_error = RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}")
            if exc.code in NON_RETRYABLE_HTTP:
                raise last_error from exc
            sleep_s = min(60.0, (2 ** attempt) + random.random())
            time.sleep(sleep_s)
        except (urllib.error.URLError, TimeoutError, KeyError,
                IndexError, TypeError, json.JSONDecodeError) as exc:
            last_error = exc
            sleep_s = min(60.0, (2 ** attempt) + random.random())
            time.sleep(sleep_s)
    raise RuntimeError(f"OpenRouter request failed after {max_retries} retries: {last_error}")


def _normalize_candidate(text: str) -> str | None:
    text = " ".join(str(text).strip().split())
    if not text or synth.parse_pair_prompt(text) is None:
        return None
    if not all(ord(c) < 128 for c in text):
        return None
    if any(ch in text for ch in "_/\\\"\n\t"):
        return None
    return text


def generate_batch(*, api_key: str, api_base: str, model: str, category: str, batch_size: int,
                   avoid: list[str], seed: int) -> tuple[list[str], float]:
    system = (
        "You generate concise compositional text-to-image prompts. "
        "Return strict JSON with key 'prompts' as a list of strings. "
        "Each prompt must match the pattern 'a ... and a ...' or 'an ... and an ...'. "
        "No numbering, no quotes, no markdown."
    )
    avoid_text = "; ".join(avoid[:12]) if avoid else "(none)"
    user = (
        f"Category={category}. Generate {batch_size} novel prompts. "
        f"Focus on visually plausible attribute binding for {category}. "
        f"Use diverse everyday objects. Avoid near-duplicates of: {avoid_text}. "
        f"Seed hint={seed}."
    )
    parsed, cost = _chat_completion(
        api_key=api_key,
        api_base=api_base,
        model=model,
        system=system,
        user=user,
        temperature=0.9,
    )
    prompts = parsed.get("prompts", [])
    if not isinstance(prompts, list):
        raise RuntimeError("generator response missing prompts list")
    out = []
    for item in prompts:
        cleaned = _normalize_candidate(item)
        if cleaned is not None:
            out.append(cleaned)
    return out, cost


def audit_batch(*, api_key: str, api_base: str, model: str, category: str, prompts: list[str]
                ) -> tuple[list[str], float]:
    if not prompts:
        return [], 0.0
    system = (
        "You are a strict filter for compositional text-to-image prompts. "
        "Return JSON with key 'keep' as a list of accepted prompts. "
        "Reject ambiguous, contradictory, unsafe, or non visual prompts. "
        "Keep only prompts in the form 'a ... and a ...' for the requested category."
    )
    user = json.dumps({"category": category, "candidates": prompts}, ensure_ascii=False)
    parsed, cost = _chat_completion(
        api_key=api_key,
        api_base=api_base,
        model=model,
        system=system,
        user=user,
        temperature=0.1,
    )
    keep = parsed.get("keep", [])
    if not isinstance(keep, list):
        raise RuntimeError("auditor response missing keep list")
    accepted = []
    allowed = {base.normalize(p) for p in prompts}
    for item in keep:
        cleaned = _normalize_candidate(item)
        if cleaned is None:
            continue
        if base.normalize(cleaned) not in allowed:
            continue
        accepted.append(cleaned)
    return accepted, cost


def init_state(work_dir: Path, config: dict, *, allow_config_change: bool = False) -> dict:
    state_path = work_dir / "state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("config_sha256") != _sha(config):
            if not allow_config_change:
                raise ValueError("existing checkpoint config mismatch; use a new work-dir or matching flags")
            state["config"] = config
            state["config_sha256"] = _sha(config)
            state["status"] = "running"
            state.setdefault("spend_usd", 0.0)
            save_state(work_dir, state)
        return state
    state = {
        "schema": SCHEMA,
        "status": "running",
        "config_sha256": _sha(config),
        "config": config,
        "accepted_by_category": {c: 0 for c in base.CATEGORIES},
        "batch_index": 0,
        "failures": 0,
        "spend_usd": 0.0,
        "created_unix": int(time.time()),
        "updated_unix": int(time.time()),
    }
    _atomic_write_json(state_path, state)
    return state


def save_state(work_dir: Path, state: dict) -> None:
    state["updated_unix"] = int(time.time())
    _atomic_write_json(work_dir / "state.json", state)


def export_pool(work_dir: Path, source_root: Path, accepted_path: Path, config: dict) -> Path:
    rows = _load_jsonl(accepted_path)
    records = []
    for row in rows:
        records.append({
            "id": row["id"],
            "category": row["category"],
            "prompt": row["prompt"],
            "normalized_sha256": row["normalized_sha256"],
            "generator": "openrouter-pipeline",
            "generator_model": row.get("generator_model"),
            "auditor_model": row.get("auditor_model"),
            "batch_index": row.get("batch_index"),
        })
    pool = {
        "schema": "synthetic-prompt-pool-v1",
        "status": "CANDIDATE_SYNTHETIC_PROMPT_POOL_NOT_YET_TEACHER_DATA",
        "mode": "openrouter",
        "selection_seed": str(config["seed"]),
        "source": base.load_sources(source_root)[1],
        "counts": {c: sum(r["category"] == c for r in records) for c in base.CATEGORIES},
        "limitations": list(synth.LIMITATIONS) + [
            "OpenRouter generation is exploratory; auditor pass is heuristic only.",
            "Do not mix into sealed held-out evaluation without an independent review.",
        ],
        "pipeline": {
            "schema": SCHEMA,
            "generator_model": config["generator_model"],
            "auditor_model": config["auditor_model"],
            "work_dir": str(work_dir),
        },
        "prompts": records,
    }
    out = Path(config["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(pool, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def run_pipeline(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = work_dir / "accepted.jsonl"
    rejected_path = work_dir / "rejected.jsonl"
    events_path = work_dir / "events.jsonl"

    source_rows, _ = base.load_sources(Path(args.source))
    blocked = {base.normalize(r["text"]) for r in source_rows}
    for row in _load_jsonl(accepted_path):
        blocked.add(base.normalize(row["prompt"]))

    config = {
        "source": str(Path(args.source).resolve()),
        "output": str(Path(args.output).resolve()),
        "per_category": args.per_category,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "generator_model": args.generator_model,
        "auditor_model": args.auditor_model,
        "api_base": args.api_base,
        "audit": bool(args.audit),
        "max_spend_usd": float(args.max_spend_usd),
    }
    state = init_state(work_dir, config, allow_config_change=bool(args.allow_config_change))
    state.setdefault("spend_usd", 0.0)

    target_total = args.per_category * len(base.CATEGORIES)
    progress = tqdm(total=target_total, initial=sum(state["accepted_by_category"].values()),
                    desc="accepted-prompts", unit="prompt")

    try:
        while any(state["accepted_by_category"][c] < args.per_category for c in base.CATEGORIES):
            if state["spend_usd"] >= args.max_spend_usd:
                state["status"] = "paused_budget"
                save_state(work_dir, state)
                print(
                    f"paused_budget: spend_usd={state['spend_usd']:.6f} "
                    f">= max_spend_usd={args.max_spend_usd:.6f}",
                    file=sys.stderr,
                )
                return 2
            for category in base.CATEGORIES:
                have = state["accepted_by_category"][category]
                if have >= args.per_category:
                    continue
                if state["spend_usd"] >= args.max_spend_usd:
                    break
                need = args.per_category - have
                batch_size = min(args.batch_size, need)
                avoid = [r["prompt"] for r in _load_jsonl(accepted_path) if r["category"] == category][-12:]
                batch_index = state["batch_index"]
                try:
                    generated, gen_cost = generate_batch(
                        api_key=api_key,
                        api_base=args.api_base,
                        model=args.generator_model,
                        category=category,
                        batch_size=batch_size,
                        avoid=avoid,
                        seed=args.seed + batch_index,
                    )
                    state["spend_usd"] = float(state.get("spend_usd", 0.0)) + gen_cost
                    filtered = []
                    for prompt in generated:
                        norm = base.normalize(prompt)
                        if norm in blocked:
                            _append_jsonl(rejected_path, {
                                "batch_index": batch_index,
                                "category": category,
                                "prompt": prompt,
                                "reason": "duplicate",
                            })
                            continue
                        filtered.append(prompt)
                    audit_cost = 0.0
                    if args.audit:
                        kept, audit_cost = audit_batch(
                            api_key=api_key,
                            api_base=args.api_base,
                            model=args.auditor_model,
                            category=category,
                            prompts=filtered,
                        )
                        state["spend_usd"] = float(state.get("spend_usd", 0.0)) + audit_cost
                    else:
                        kept = filtered
                    for prompt in kept:
                        if state["accepted_by_category"][category] >= args.per_category:
                            break
                        norm = base.normalize(prompt)
                        if norm in blocked:
                            continue
                        blocked.add(norm)
                        state["accepted_by_category"][category] += 1
                        idx = state["accepted_by_category"][category]
                        _append_jsonl(accepted_path, {
                            "id": f"openrouter:{category}:{idx:04d}",
                            "category": category,
                            "prompt": prompt,
                            "normalized_sha256": base.sha(norm.encode("utf-8")),
                            "batch_index": batch_index,
                            "generator_model": args.generator_model,
                            "auditor_model": args.auditor_model if args.audit else None,
                        })
                        progress.update(1)
                    _append_jsonl(events_path, {
                        "event": "batch_ok",
                        "batch_index": batch_index,
                        "category": category,
                        "generated": len(generated),
                        "kept": len(kept),
                        "accepted_so_far": state["accepted_by_category"][category],
                        "batch_cost_usd": gen_cost + audit_cost,
                        "spend_usd": state["spend_usd"],
                    })
                    progress.set_postfix(spend_usd=f"{state['spend_usd']:.4f}")
                except Exception as exc:
                    state["failures"] += 1
                    _append_jsonl(events_path, {
                        "event": "batch_fail",
                        "batch_index": batch_index,
                        "category": category,
                        "error": str(exc),
                        "failures": state["failures"],
                        "spend_usd": state.get("spend_usd", 0.0),
                    })
                    save_state(work_dir, state)
                    time.sleep(min(30.0, 1.5 * state["failures"]))
                state["batch_index"] += 1
                save_state(work_dir, state)
                if state["failures"] >= args.max_failures:
                    state["status"] = "failed_max_retries"
                    save_state(work_dir, state)
                    raise RuntimeError(f"too many batch failures ({state['failures']})")
        state["status"] = "complete"
        save_state(work_dir, state)
        out = export_pool(work_dir, Path(args.source), accepted_path, config)
        print(f"complete: wrote {out}")
        print(
            f"counts={state['accepted_by_category']} failures={state['failures']} "
            f"batches={state['batch_index']} spend_usd={state.get('spend_usd', 0.0):.6f}"
        )
        return 0
    finally:
        progress.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="checkpoint / resume directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-category", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--generator-model", default=DEFAULT_GENERATOR)
    parser.add_argument("--auditor-model", default=DEFAULT_AUDITOR)
    parser.add_argument("--api-base", default=os.environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE))
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--audit", action="store_true", help="enable second-model auditor pass")
    parser.add_argument("--max-failures", type=int, default=25)
    parser.add_argument(
        "--max-spend-usd",
        type=float,
        default=1.0,
        help="hard stop when tracked OpenRouter spend reaches this USD amount",
    )
    parser.add_argument(
        "--allow-config-change",
        action="store_true",
        help="resume an existing work-dir after model/budget flag changes",
    )
    args = parser.parse_args(argv)
    try:
        return run_pipeline(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
