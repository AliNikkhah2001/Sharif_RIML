"""Generate synthetic prompt pools for mapper data scaling.

This tool does not alter held-out evaluation. It builds candidate prompt pools
for teacher generation, either by controlled template recombination from the
pinned T2I-CompBench prompt corpus or, optionally, by calling an OpenAI-
compatible chat-completions API when credentials are available.

The output is a candidate pool, not an approved split. Use lexical and
semantic review before promoting any synthetic prompts into teacher generation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from . import t2i_prompt_manifest as base
else:
    import t2i_prompt_manifest as base


SCHEMA = "synthetic-prompt-pool-v1"
LIMITATIONS = [
    "Synthetic prompts are candidate training data only; not an approved held-out protocol.",
    "Lexical dedup does not guarantee semantic novelty or quality.",
    "API-generated prompts inherit provider/model bias and can hallucinate implausible object combinations.",
]

PROMPT_RE = re.compile(
    r"^\s*(?:a|an)\s+(.+?)\s+and\s+(?:a|an)\s+(.+?)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PromptParts:
    left: str
    right: str


def parse_pair_prompt(text: str) -> PromptParts | None:
    match = PROMPT_RE.fullmatch(text)
    if not match:
        return None
    return PromptParts(match.group(1).strip(), match.group(2).strip())


def load_category_parts(source_root: Path) -> dict[str, list[PromptParts]]:
    rows, _ = base.load_sources(source_root)
    by_category = {category: [] for category in base.CATEGORIES}
    for row in rows:
        parts = parse_pair_prompt(row["text"])
        if parts is not None:
            by_category[row["category"]].append(parts)
    return by_category


def _article(phrase: str) -> str:
    return "an" if phrase[:1].lower() in {"a", "e", "i", "o", "u"} else "a"


def _render(parts: PromptParts) -> str:
    return f"{_article(parts.left)} {parts.left} and {_article(parts.right)} {parts.right}"


def generate_template_candidates(source_root: Path, *, per_category: int, seed: int) -> list[dict]:
    if type(per_category) is not int or per_category < 1:
        raise ValueError("per_category must be a positive integer")
    rng = random.Random(seed)
    rows, _ = base.load_sources(source_root)
    existing = {base.normalize(row["text"]) for row in rows}
    parts = load_category_parts(source_root)
    records = []
    for category in base.CATEGORIES:
        seen = set()
        lefts = [pair.left for pair in parts[category]]
        rights = [pair.right for pair in parts[category]]
        attempts = 0
        while len(seen) < per_category and attempts < per_category * 200:
            attempts += 1
            text = _render(PromptParts(rng.choice(lefts), rng.choice(rights)))
            norm = base.normalize(text)
            if norm in existing or norm in seen:
                continue
            seen.add(norm)
            records.append({
                "id": f"template:{category}:{len(seen):04d}",
                "category": category,
                "prompt": text,
                "normalized_sha256": base.sha(norm.encode("utf-8")),
                "generator": "template-recombination",
            })
        if len(seen) < per_category:
            raise ValueError(f"could only create {len(seen)} template prompts for {category}")
    return sorted(records, key=lambda row: (row["category"], row["id"]))


def _api_request(base_url: str, api_key: str, model: str, prompt: str) -> list[str]:
    payload = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": (
                "You generate concise compositional text-to-image prompts for one of three categories: "
                "color, shape, or texture. Return strict JSON with key 'prompts' containing a list of strings. "
                "Each prompt must follow the pattern 'a ... and a ...'. Avoid underscores, slashes, quotes, and numbering."
            )},
            {"role": "user", "content": prompt},
        ],
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"API request failed: {exc}") from exc
    try:
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        prompts = parsed["prompts"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("API response did not contain valid JSON prompts") from exc
    if not isinstance(prompts, list) or not all(isinstance(item, str) for item in prompts):
        raise RuntimeError("API prompts field must be a list of strings")
    return prompts


def generate_api_candidates(
    source_root: Path,
    *,
    per_category: int,
    seed: int,
    api_base: str,
    api_key: str,
    model: str,
) -> list[dict]:
    rows, _ = base.load_sources(source_root)
    existing = {base.normalize(row["text"]) for row in rows}
    rng = random.Random(seed)
    records = []
    for category in base.CATEGORIES:
        seen = set()
        request_count = 0
        while len(seen) < per_category and request_count < 20:
            request_count += 1
            batch = min(25, per_category - len(seen))
            prompt = (
                f"Generate {batch} novel {category} prompts for a compositional text-to-image benchmark. "
                f"Each prompt must be one short sentence in the form 'a ... and a ...'. "
                f"Make them visually plausible, diverse, and distinct from common benchmark examples."
            )
            for text in _api_request(api_base, api_key, model, prompt):
                norm = base.normalize(text)
                if not norm or norm in existing or norm in seen:
                    continue
                if parse_pair_prompt(text) is None:
                    continue
                seen.add(norm)
                records.append({
                    "id": f"api:{category}:{len(seen):04d}",
                    "category": category,
                    "prompt": text.strip(),
                    "normalized_sha256": base.sha(norm.encode("utf-8")),
                    "generator": "openai-compatible-api",
                    "request_nonce": rng.randrange(1 << 63),
                })
                if len(seen) >= per_category:
                    break
        if len(seen) < per_category:
            raise RuntimeError(f"API mode produced only {len(seen)} prompts for {category}")
    return sorted(records, key=lambda row: (row["category"], row["id"]))


def build_pool(records: list[dict], *, source_root: Path, mode: str, seed: int) -> dict:
    _, provenance = base.load_sources(source_root)
    return {
        "schema": SCHEMA,
        "status": "CANDIDATE_SYNTHETIC_PROMPT_POOL_NOT_YET_TEACHER_DATA",
        "mode": mode,
        "selection_seed": str(seed),
        "source": provenance,
        "counts": {category: sum(row["category"] == category for row in records) for category in base.CATEGORIES},
        "limitations": list(LIMITATIONS),
        "prompts": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned local T2I-CompBench checkout")
    parser.add_argument("--output", type=Path, required=True, help="New candidate pool path")
    parser.add_argument("--mode", choices=("template", "api"), default="template")
    parser.add_argument("--per-category", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--api-model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    args = parser.parse_args(argv)
    try:
        if args.mode == "template":
            records = generate_template_candidates(args.source, per_category=args.per_category, seed=args.seed)
        else:
            if not args.api_key:
                raise RuntimeError("API mode requires OPENAI_API_KEY or --api-key")
            records = generate_api_candidates(
                args.source,
                per_category=args.per_category,
                seed=args.seed,
                api_base=args.api_base,
                api_key=args.api_key,
                model=args.api_model,
            )
        pool = build_pool(records, source_root=args.source, mode=args.mode, seed=args.seed)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(pool, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.output} with counts {pool['counts']} in mode={args.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
