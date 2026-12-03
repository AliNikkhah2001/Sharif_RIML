#!/usr/bin/env python3
"""Resumable local-CUDA massive clear-feat campaign (SD×N → CLIP → BLIP subprocess).

Target ≥5000 successful labeled samples. Not Equal-cat BLIP-VQA.
Laptop path: SD on CUDA, CLIP+BLIP on CPU (BLIP subprocess forces CUDA_VISIBLE_DEVICES="").
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
COMPBENCH_EX = ROOT / "data/external/T2I-CompBench/examples/dataset"
LOCAL_EX = ROOT / "examples/dataset"
BLIP_PY = ROOT / ".venv-blip/bin/python"
BLIP_SCRIPT = ROOT / "src/massive_clear_feat_blip_score.py"
BLIP_SERVER = ROOT / "src/massive_clear_feat_blip_server.py"
_BLIP_PROC = None
DEFAULT_OUT = ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03"
CATEGORIES = ("color", "shape", "texture")
LEDGER_SCHEMA = "massive-clear-feat-ledger-v1"
STATUS_SCHEMA = "massive-clear-feat-status-v1"
BASE_SEED = 20261203

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))
sys.path.insert(0, str(RENO))

from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402
from short_reno_gate_entry import ATTRIBUTE_SLOTS, GATE_PROMPTS  # noqa: E402

GATE_TEXT = {row["prompt_id"]: row["text"] for row in GATE_PROMPTS}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_id(prompt_id: str) -> str:
    return prompt_id.replace(":", "_")


def dataset_dir() -> Path:
    if COMPBENCH_EX.is_dir():
        return COMPBENCH_EX
    if LOCAL_EX.is_dir():
        return LOCAL_EX
    raise FileNotFoundError("missing CompBench examples/dataset")


def _rel_to(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path)


def load_prompt_bank(split: str) -> list[dict]:
    if split == "train":
        want = ["train"]
    elif split == "val":
        want = ["val"]
    elif split == "all":
        want = ["train", "val"]
    else:
        raise ValueError(f"unknown split {split!r}")
    base = dataset_dir()
    rows: list[dict] = []
    for category in CATEGORIES:
        for sp in want:
            path = base / f"{category}_{sp}.txt"
            if not path.is_file():
                raise FileNotFoundError(path)
            for line_idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines()):
                text = raw.strip()
                if not text:
                    continue
                rows.append(
                    {
                        "prompt_id": f"{category}_{sp}:{line_idx}",
                        "category": category,
                        "split": sp,
                        "text": text,
                        "line": line_idx,
                    }
                )
    return rows


_MATERIAL_NOUN = re.compile(
    r"\b(metallic|wooden|plastic|fluffy|leather|glass|rubber|fabric|ceramic|paper|marble|metal|wood)\s+"
    r"([a-zA-Z][a-zA-Z\-]*)",
    re.IGNORECASE,
)
_COLOR = (
    r"black|white|brown|green|yellow|red|blue|pink|purple|orange|gray|grey|gold|silver|tan|beige"
)
_SHAPE = (
    r"pyramidal|spherical|triangular|cubic|cylindrical|rectangular|oblong|oval|"
    r"circular|round|square|diamond|pentagonal|hexagonal|conical|crescent|teardrop|"
    r"cube|cylinder|sphere|triangle|rectangle"
)
_COLOR_SPATIAL = re.compile(
    rf"\b(?:a|an|some|the|a large|a very small)\s+"
    rf"((?:{_COLOR})\s+(?:colored\s+)?[a-zA-Z\-]+)"
    rf".{{0,80}}?"
    rf"(?:a|an|the|an?\s+upside\s+down)?\s*"
    rf"((?:{_COLOR})\s+(?:colored\s+)?[a-zA-Z\-]+)",
    re.IGNORECASE,
)
_STOP_NOUNS = {
    "the",
    "a",
    "an",
    "and",
    "while",
    "as",
    "on",
    "in",
    "with",
    "under",
    "into",
    "against",
    "next",
}


def derive_slots(text: str) -> list[str]:
    t = text.strip().rstrip(".")
    lower = t.lower()
    for needle in (" and a ", " and an ", " and the "):
        idx = lower.find(needle)
        if idx < 0:
            continue
        left = t[:idx].strip()
        right = t[idx + len(needle) :].strip().rstrip(".")
        left = re.sub(r"^(?:many\s+)?(?:the\s+)?(?:a|an)\s+", "", left, flags=re.IGNORECASE)
        right = re.sub(r"^(?:the\s+)?(?:a|an)\s+", "", right, flags=re.IGNORECASE)
        right = re.split(r"\s+made\s+", right, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        left = re.sub(r"^(?:the\s+)", "", left, flags=re.IGNORECASE)
        if left and right and len(left.split()) <= 8 and len(right.split()) <= 10:
            return [left, right]
    # CompBench texture sentences: "The metallic X ... the wooden Y ..."
    mats: list[str] = []
    for m in _MATERIAL_NOUN.finditer(t):
        noun = m.group(2).strip().lower()
        if noun in _STOP_NOUNS:
            continue
        slot = f"{m.group(1).lower()} {noun}".strip()
        if slot and slot not in mats:
            mats.append(slot)
        if len(mats) >= 2:
            return mats[:2]
    # Color spatial sentences: "A black cat is inside a white toilet."
    m = _COLOR_SPATIAL.search(t)
    if m:
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    m = re.search(
        r"\b((?:black|white|brown|green|yellow|red|blue|pink|purple|orange|gray|grey|gold)\s+[a-zA-Z\-]+)"
        r"\s+with\s+"
        r"((?:black|white|brown|green|yellow|red|blue|pink|purple|orange|gray|grey|gold)\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    m = re.search(
        r"\b((?:black|white|brown|green|yellow|red|blue|pink|purple|orange|gray|grey|gold)\s+colored\s+[a-zA-Z\-]+)"
        r".{0,30}?"
        r"(?:a|an)\s+"
        r"((?:black|white|brown|green|yellow|red|blue|pink|purple|orange|gray|grey|gold)\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    # "A tan bath tub sits empty in a white, clean bathroom."
    m = re.search(
        rf"\b((?:{_COLOR})\s+[a-zA-Z\-]+(?:\s+[a-zA-Z\-]+)?)"
        r"\s+sits\s+(?:empty\s+)?in\s+(?:a|an)\s+"
        rf"((?:{_COLOR})\b)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return [m.group(1).strip().lower(), f"{m.group(2).strip().lower()} bathroom"]
    # "two women ... one with a black shirt the other blue"
    m = re.search(
        rf"one with (?:a|an)\s+((?:{_COLOR})\s+[a-zA-Z\-]+)\s+the other\s+((?:{_COLOR}))\b",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        noun = m.group(1).strip().split()[-1].lower()
        return [m.group(1).strip().lower(), f"{m.group(2).strip().lower()} {noun}"]
    # "A wood framed mirror hangs over a silver, square sink ..."
    m = re.search(
        r"\b((?:wood|wooden|metallic|silver|glass)\s+framed\s+[a-zA-Z\-]+)"
        r".{0,40}?"
        rf"((?:{_COLOR}|silver)\s*,?\s*(?:square\s+)?[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        left = re.sub(r"\s+", " ", m.group(1).strip().lower())
        right = re.sub(r"\s*,\s*", " ", m.group(2).strip().lower())
        return [left, right]
    # "The fluffy clouds drift over the glassy lake."
    m = re.search(
        r"\b((?:fluffy|glassy|metallic|wooden|plastic|leather|rubber|fabric)\s+[a-zA-Z\-]+)"
        r".{0,40}?"
        r"\b((?:fluffy|glassy|metallic|wooden|plastic|leather|rubber|fabric)\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m and m.group(1).lower() != m.group(2).lower():
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    # "Some yellow objects are floating in red liquid in a jar."
    m = re.search(
        r"\b((?:black|white|brown|green|yellow|red|blue|pink|purple|orange|gray|grey|gold|silver|tan|beige)\s+[a-zA-Z\-]+)"
        r"\s+.{0,50}?"
        r"\b((?:black|white|brown|green|yellow|red|blue|pink|purple|orange|gray|grey|gold|silver|tan|beige)\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m and m.group(1).lower() != m.group(2).lower():
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    # Shape CompBench: "The pyramidal terrarium with its spherical cactus ... and triangular succulents"
    shape_slots: list[str] = []
    for m in re.finditer(
        rf"\b((?:{_SHAPE})\s+[a-zA-Z][a-zA-Z\-]*)",
        t,
        flags=re.IGNORECASE,
    ):
        slot = re.sub(r"\s+", " ", m.group(1).strip().lower())
        # drop trailing plural junk already single token noun
        if slot not in shape_slots:
            shape_slots.append(slot)
        if len(shape_slots) >= 2:
            return shape_slots[:2]
    # "A plain kitchen with beige cabinets and brown floors."
    m = re.search(
        rf"\bwith\s+((?:{_COLOR})\s+[a-zA-Z\-]+)\s+and\s+((?:{_COLOR})\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    # "A room with its beige walls and wooden floor." (color NP + material NP)
    m = re.search(
        rf"\bwith(?:\s+its)?\s+((?:{_COLOR})\s+[a-zA-Z\-]+)\s+and\s+"
        rf"((?:metallic|wooden|plastic|fluffy|leather|glass|rubber|fabric|ceramic|paper|marble|metal|wood)\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    m = re.search(
        rf"\bwith(?:\s+its)?\s+"
        rf"((?:metallic|wooden|plastic|fluffy|leather|glass|rubber|fabric|ceramic|paper|marble|metal|wood)\s+[a-zA-Z\-]+)\s+and\s+"
        rf"((?:{_COLOR})\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    # "A kitchen has red cabinets, and white appliances."
    m = re.search(
        rf"\bhas\s+((?:{_COLOR})\s+[a-zA-Z\-]+)\s*,?\s+and\s+((?:{_COLOR})\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return [m.group(1).strip().lower(), m.group(2).strip().lower()]
    # "a fire truck and red black ladder" / missing article after and
    m = re.search(
        r"^(?:a|an|the)\s+(.+?)\s+and\s+((?:(?:black|white|brown|green|yellow|red|blue|pink|purple|orange|gray|grey|gold|silver|tan|beige)\s+)+[a-zA-Z\-]+(?:\s+[a-zA-Z\-]+)?)\s*$",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        left = re.sub(r"\s+", " ", m.group(1).strip().lower())
        right = re.sub(r"\s+", " ", m.group(2).strip().lower())
        if left and right:
            return [left, right]
    # "Many stoplights flash yellow on a snow covered street."
    m = re.search(
        rf"\b(many\s+[a-zA-Z\-]+)\s+flash\s+((?:{_COLOR}))\b.{{0,40}}?\b((?:snow(?:y)?|white|black|brown|gray|grey)\s+[a-zA-Z\-]+)",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        return [f"{m.group(2).strip().lower()} {m.group(1).split()[-1].lower()}", m.group(3).strip().lower()]
    raise ValueError(f"cannot derive slots from prompt: {text!r}")


def load_overlay(path: Path | None) -> dict[str, dict]:
    """Map prompt_id (+ gate_alias) → overlay entry for Idea B gen_text."""
    if path is None or not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    overlays = raw.get("overlays") or {}
    by_id: dict[str, dict] = {}
    for pid, entry in overlays.items():
        if not isinstance(entry, dict):
            continue
        by_id[pid] = entry
        alias = entry.get("gate_alias")
        if isinstance(alias, str) and alias:
            by_id[alias] = entry
    return by_id


def _attribute_slots_for(prompt_id: str) -> list[str] | None:
    if prompt_id in ATTRIBUTE_SLOTS:
        return list(ATTRIBUTE_SLOTS[prompt_id])
    # Historical gate shape_val:181 ↔ CompBench 0-based shape_val:180
    if prompt_id.endswith(":181"):
        alt = prompt_id[:-3] + "180"
        if alt in ATTRIBUTE_SLOTS:
            return list(ATTRIBUTE_SLOTS[alt])
    if prompt_id.endswith(":180"):
        alt = prompt_id[:-3] + "181"
        if alt in ATTRIBUTE_SLOTS:
            return list(ATTRIBUTE_SLOTS[alt])
    return None


def slots_for_prompt(prompt_id: str, text: str) -> list[str]:
    slots = _attribute_slots_for(prompt_id)
    if slots is not None:
        return slots
    return derive_slots(text)


@torch.no_grad()
def clip_sims(model, preprocess, pil: Image.Image, texts: list[str], device) -> list[float]:
    image = preprocess(pil).unsqueeze(0).to(device)
    tokens = clip.tokenize(list(texts), truncate=True).to(device)
    image_f = F.normalize(model.encode_image(image).float(), dim=-1)
    text_f = F.normalize(model.encode_text(tokens).float(), dim=-1)
    return [float(x) for x in (image_f @ text_f.T).squeeze(0).cpu()]


def attempt_key(prompt_id: str, stream: int, n: int, idea: str) -> str:
    return f"{idea}|{prompt_id}|stream{stream}|N{n}"


def read_ledger(ledger_path: Path) -> tuple[set[str], int, int]:
    """Return completed keys, train-quota successes (toward 5k), and total successes."""
    completed: set[str] = set()
    n_quota = 0
    n_total = 0
    if not ledger_path.is_file():
        return completed, n_quota, n_total
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        key = row.get("attempt_key") or str(row.get("prompt_id"))
        # Allow retry after derive_slots improvements (sentence-style texture prompts).
        err = str(row.get("error") or "")
        if (not row.get("success")) and "cannot derive slots" in err:
            continue
        completed.add(str(key))
        if row.get("success"):
            n_total += 1
            # Split policy: only train (and gate holdouts labeled train) count toward 5k.
            if str(row.get("split") or "") == "train":
                n_quota += 1
    return completed, n_quota, n_total


def summarize_ledger(ledger_path: Path) -> dict:
    counts = {
        "success_total": 0,
        "success_train": 0,
        "success_val": 0,
        "major_total": 0,
        "major_train": 0,
        "major_val": 0,
        "attempts": 0,
        "errors": 0,
        "train_attempts": 0,
        "val_attempts": 0,
    }
    if not ledger_path.is_file():
        return counts
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        counts["attempts"] += 1
        sp = row.get("split", "train")
        if sp == "val":
            counts["val_attempts"] += 1
        else:
            counts["train_attempts"] += 1
        if row.get("error"):
            counts["errors"] += 1
        if not row.get("success"):
            continue
        counts["success_total"] += 1
        if sp == "val":
            counts["success_val"] += 1
        else:
            counts["success_train"] += 1
        if row.get("major_improvement") or float(row.get("delta_blip_vs_identity") or 0) >= 0.20:
            counts["major_total"] += 1
            if sp == "val":
                counts["major_val"] += 1
            else:
                counts["major_train"] += 1
    return counts


def append_ledger(ledger_path: Path, record: dict) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=True) + "\n")


def write_status(status_path: Path, payload: dict) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(status_path)


def run_blip_subprocess(slots: list[str], items: list[dict], device: str) -> list[dict]:
    global _BLIP_PROC
    if not BLIP_PY.is_file():
        raise FileNotFoundError(f"missing BLIP venv interpreter: {BLIP_PY}")
    # Prefer persistent server to avoid ~8-12s BLIP reload per prompt.
    if BLIP_SERVER.is_file():  # persistent server; load chatter redirected in load_blip
        if _BLIP_PROC is None or _BLIP_PROC.poll() is not None:
            env = dict(os.environ)
            if not str(device).startswith("cuda"):
                env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
            env["RIML_BLIP_DEVICE"] = device
            err_log = open(ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03/logs/blip_server.err", "ab")
            _BLIP_PROC = subprocess.Popen(
                [str(BLIP_PY), str(BLIP_SERVER)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_log,
                text=True,
                cwd=str(ROOT),
                env=env,
                bufsize=1,
            )
            ready = _BLIP_PROC.stdout.readline()
            if not ready or "ready" not in ready:
                raise RuntimeError(f"BLIP server failed to start: {ready!r}")
        payload = json.dumps({"slots": slots, "items": items}, ensure_ascii=True) + "\n"
        assert _BLIP_PROC.stdin is not None and _BLIP_PROC.stdout is not None
        _BLIP_PROC.stdin.write(payload)
        _BLIP_PROC.stdin.flush()
        line = _BLIP_PROC.stdout.readline()
        if not line:
            raise RuntimeError("BLIP server died (empty stdout)")
        data = json.loads(line)
        by_k = {int(x["k"]): x for x in data["items"]}
        return [by_k[int(it["k"])] for it in items]

    # Fallback one-shot script
    if not BLIP_SCRIPT.is_file():
        raise FileNotFoundError(BLIP_SCRIPT)
    with tempfile.TemporaryDirectory(prefix="massive_blip_") as tmp:
        req = Path(tmp) / "request.json"
        resp = Path(tmp) / "response.json"
        req.write_text(json.dumps({"slots": slots, "items": items}, ensure_ascii=True), encoding="utf-8")
        env = dict(os.environ)
        if not str(device).startswith("cuda"):
            env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        env.setdefault("HF_DATASETS_OFFLINE", "1")
        subprocess.run(
            [
                str(BLIP_PY),
                str(BLIP_SCRIPT),
                "--request",
                str(req),
                "--response",
                str(resp),
                "--device",
                device,
            ],
            check=True,
            cwd=str(ROOT),
            env=env,
        )
        data = json.loads(resp.read_text(encoding="utf-8"))
    by_k = {int(x["k"]): x for x in data["items"]}
    return [by_k[int(it["k"])] for it in items]



def generate_candidates(
    pipe,
    clip_model,
    clip_pre,
    *,
    prompt_id: str,
    text: str,
    slots: list[str],
    n: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    clip_device: torch.device,
    gen_dir: Path,
) -> list[dict]:
    from diffusers import DiffusionPipeline

    gen_dir.mkdir(parents=True, exist_ok=True)
    id_salt = sum(ord(c) for c in prompt_id) * 97
    cands: list[dict] = []
    for k in range(n):
        path = (gen_dir / f"k{k:02d}.png").resolve()
        if path.is_file():
            pil = Image.open(path).convert("RGB")
        else:
            g = torch.Generator(device=device).manual_seed(seed + id_salt + k)
            z = torch.randn(1, 4, 64, 64, device=device, dtype=dtype, generator=g)
            g2 = torch.Generator(device=device).manual_seed(seed + id_salt + k)
            with torch.inference_mode():
                img_t = pipe.apply(
                    latents=z,
                    prompt=text,
                    num_inference_steps=1,
                    guidance_scale=0.0,
                    generator=g2,
                )
            pil = DiffusionPipeline.numpy_to_pil(
                img_t.detach().float().cpu().permute(0, 2, 3, 1).numpy()
            )[0]
            pil.save(path)
            del z, g, g2, img_t
            if device.type == "cuda" and (k + 1) % 4 == 0:
                torch.cuda.empty_cache()
        noun_sims = clip_sims(clip_model, clip_pre, pil, slots, clip_device)
        noun_min = min(noun_sims)
        noun_prod = 1.0
        for s in noun_sims:
            noun_prod *= max(float(s), 1e-8)
        try:
            rel = str(path.relative_to(ROOT.resolve()))
        except ValueError:
            rel = str(path)
        cands.append(
            {
                "k": k,
                "path": rel,
                "abs_path": str(path),
                "noun_sims": noun_sims,
                "noun_min": noun_min,
                "noun_product": noun_prod,
            }
        )
        del pil
    return cands


def slim_cand(c: dict) -> dict:
    return {
        "k": c["k"],
        "path": c.get("path"),
        "noun_sims": c.get("noun_sims"),
        "noun_min": c.get("noun_min"),
        "noun_product": c.get("noun_product"),
        "blip_slots": c.get("blip_slots"),
        "blip_product": c.get("blip_product"),
    }


def expand_gen_text(text: str, idea: str, overlay_entry: dict | None = None) -> str:
    if overlay_entry and isinstance(overlay_entry.get("gen_text"), str) and overlay_entry["gen_text"].strip():
        return overlay_entry["gen_text"].strip()
    if idea == "B":
        return (
            f"{text}, each mentioned object clearly shows its stated attribute, "
            "distinct subjects, no swapped attributes"
        )
    if idea == "C":
        return f"{text}, sharp attribute binding, photorealistic"
    return text


def process_prompt(
    row: dict,
    *,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    clip_device: torch.device,
    pipe,
    clip_model,
    clip_pre,
    out: Path,
    blip_device: str,
    stream: int = 0,
    overlay_by_id: dict[str, dict] | None = None,
) -> tuple[dict, object]:
    prompt_id = row["prompt_id"]
    text = GATE_TEXT.get(prompt_id, row["text"])
    overlay_entry = (overlay_by_id or {}).get(prompt_id)
    if overlay_entry and isinstance(overlay_entry.get("original_text"), str) and overlay_entry["original_text"].strip():
        # Score original CompBench wording; generate with overlay gen_text when present.
        text = overlay_entry["original_text"].strip()
    gen_text = expand_gen_text(text, args.idea, overlay_entry)
    slots = slots_for_prompt(prompt_id, text)
    key = attempt_key(prompt_id, stream, args.n, args.idea)
    gen_dir = out / "generated" / f"{safe_id(prompt_id)}_s{stream}_{args.idea}"
    t0 = time.time()
    stream_seed = args.seed + stream * 100_003
    cands = generate_candidates(
        pipe,
        clip_model,
        clip_pre,
        prompt_id=prompt_id,
        text=gen_text,
        slots=slots,
        n=args.n,
        seed=stream_seed,
        device=device,
        dtype=dtype,
        clip_device=clip_device,
        gen_dir=gen_dir,
    )
    ranked = sorted(cands, key=lambda c: c["noun_product"], reverse=True)
    short: list[dict] = []
    for c in cands:
        if c["k"] == 0:
            short.append(c)
            break
    for c in ranked:
        if c["k"] == 0:
            continue
        short.append(c)
        if len(short) >= args.shortlist:
            break
    identity = cands[0]

    unloaded = False
    if str(blip_device).startswith("cuda"):
        del pipe
        pipe = None
        unloaded = True
        if device.type == "cuda":
            torch.cuda.empty_cache()
            gc.collect()

    unique_items = []
    seen_k = set()
    for c in short:
        if c["k"] in seen_k:
            continue
        seen_k.add(c["k"])
        unique_items.append({"k": c["k"], "path": c["abs_path"]})

    scored = run_blip_subprocess(slots, unique_items, blip_device)
    by_k = {int(s["k"]): s for s in scored}
    for c in cands:
        if c["k"] in by_k:
            c["blip_slots"] = by_k[c["k"]]["blip_slots"]
            c["blip_product"] = by_k[c["k"]]["blip_product"]
    identity["blip_slots"] = by_k[identity["k"]]["blip_slots"]
    identity["blip_product"] = by_k[identity["k"]]["blip_product"]

    short_scored = [c for c in short if "blip_product" in c]
    best = max(short_scored, key=lambda c: c["blip_product"]) if short_scored else identity
    delta = float(best["blip_product"]) - float(identity["blip_product"])
    slot_ok = all(float(p) >= args.slot_min for p in best.get("blip_slots") or [])
    success = (best["k"] != identity["k"]) and (delta >= args.delta_min) and slot_ok

    record: dict = {
        "schema": LEDGER_SCHEMA,
        "ts": utc_now(),
        "attempt_key": key,
        "prompt_id": prompt_id,
        "category": row["category"],
        "split": row["split"],
        "text": text,
        "gen_text": gen_text,
        "idea": args.idea,
        "stream": stream,
        "slots": slots,
        "slots_source": ("ATTRIBUTE_SLOTS" if _attribute_slots_for(prompt_id) is not None else "derived"),
        "overlay_used": bool(overlay_entry),
        "gen_text_source": "overlay" if overlay_entry and overlay_entry.get("gen_text") else args.idea,
        "n": args.n,
        "shortlist": args.shortlist,
        "delta_min": args.delta_min,
        "slot_min": args.slot_min,
        "seed": stream_seed,
        "identity": slim_cand(identity),
        "best": slim_cand(best),
        "delta_blip_vs_identity": delta,
        "major_improvement": bool(success and delta >= 0.20),
        "success": success,
        "not_equal_cat_blip": True,
        "identity_image_path": identity["path"],
        "best_image_path": best["path"],
        "wall_sec": time.time() - t0,
        "generated_dir": _rel_to(gen_dir, out),
        "sd_unloaded_for_blip": unloaded,
    }

    if success:
        succ_dir = out / "successes" / row["split"] / row["category"]
        succ_dir.mkdir(parents=True, exist_ok=True)
        dest = succ_dir / f"{safe_id(prompt_id)}_s{stream}_{args.idea}_d{delta:.3f}_k{best['k']}.png"
        shutil.copy2(best["abs_path"], dest)
        id_dest = succ_dir / f"{safe_id(prompt_id)}_s{stream}_{args.idea}_identity.png"
        shutil.copy2(identity["abs_path"], id_dest)
        meta = dest.with_suffix(".json")
        meta.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        record["success_image_path"] = str(dest.relative_to(ROOT.resolve()))
        record["identity_success_image_path"] = str(id_dest.relative_to(ROOT.resolve()))
        if row["split"] == "val":
            eval_dir = out / "eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            (eval_dir / f"{safe_id(prompt_id)}_s{stream}_{args.idea}.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )

    # Persist shortlist BLIP scores for offline H3 min-slot re-rank (tiny JSON; PNGs still deleted).
    score_rows = []
    for c in short_scored or []:
        slots_c = list(c.get("blip_slots") or [])
        score_rows.append(
            {
                "k": c["k"],
                "path": c.get("path"),
                "blip_slots": slots_c,
                "blip_product": c.get("blip_product"),
                "blip_min": (min(float(x) for x in slots_c) if slots_c else None),
            }
        )
    best_min_k = None
    if score_rows and all(r.get("blip_min") is not None for r in score_rows):
        best_min_k = max(score_rows, key=lambda r: float(r["blip_min"])).get("k")
    scores_path = gen_dir / "shortlist_scores.json"
    scores_path.write_text(
        json.dumps(
            {
                "prompt_id": prompt_id,
                "attempt_key": key,
                "slots": slots,
                "identity_k": identity["k"],
                "best_product_k": best["k"],
                "best_min_k": best_min_k,
                "product_min_disagree": bool(best_min_k is not None and best_min_k != best["k"]),
                "rows": score_rows,
                "not_equal_cat_blip": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    record["shortlist_scores_path"] = _rel_to(scores_path, out)
    record["product_min_disagree"] = bool(best_min_k is not None and best_min_k != best["k"])

    # Disk discipline: drop non-kept candidate PNGs after scoring (6GB laptop + multi-k run).
    keep = {Path(identity["abs_path"]).resolve(), Path(best["abs_path"]).resolve()}
    for c in cands:
        p = Path(c["abs_path"])
        if p.resolve() not in keep and p.is_file():
            try:
                p.unlink()
            except OSError:
                pass

    return record, pipe


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Massive clear-feat campaign runner")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--shortlist", type=int, default=4)
    ap.add_argument("--delta-min", type=float, default=0.05)
    ap.add_argument("--slot-min", type=float, default=0.55)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--clip-device", default="cpu")
    ap.add_argument("--blip-device", default="cpu")
    ap.add_argument("--target-successes", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--split", choices=("train", "val", "all"), default="all")
    ap.add_argument("--streams", type=int, default=3)
    ap.add_argument("--idea", default="A", choices=("A", "B", "C", "D"))
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument(
        "--prompt-ids",
        type=str,
        default="",
        help="Comma-separated prompt_ids; if set, only these ids (idle amplify / Idea B). Does not invent prompts.",
    )
    ap.add_argument(
        "--overlay-json",
        type=Path,
        default=None,
        help="Idea B attribute_slots_overlay.json (gen_text + score original slots)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    ledger_path = out / "ledger.jsonl"
    status_path = out / "status.json"

    completed, n_success, n_success_total = read_ledger(ledger_path)
    bank = load_prompt_bank(args.split)
    overlay_by_id = load_overlay(args.overlay_json)
    want_ids = {x.strip() for x in str(args.prompt_ids or "").split(",") if x.strip()}
    if want_ids:
        by_id = {r["prompt_id"]: r for r in bank}
        filtered = []
        for pid in want_ids:
            if pid in by_id:
                filtered.append(by_id[pid])
            elif pid in GATE_TEXT:
                cat = pid.split("_", 1)[0]
                sp = "val" if "_val:" in pid else "train"
                filtered.append(
                    {
                        "prompt_id": pid,
                        "category": cat,
                        "split": sp if sp in ("train", "val") else "val",
                        "text": GATE_TEXT[pid],
                        "line": -1,
                    }
                )
            else:
                raise SystemExit(f"unknown --prompt-ids entry (not in CompBench bank/GATE): {pid}")
        bank = filtered
    train_rows = [r for r in bank if r["split"] == "train"]
    val_rows = [r for r in bank if r["split"] == "val"]
    train_rows.sort(key=lambda r: (r["category"], r["line"]))
    val_rows.sort(key=lambda r: (r["category"], r["line"]))
    # Interleave val early so persistence can be measured before 5k train-only stop.
    queue: list[tuple[dict, int]] = []
    val_i = 0
    val_every = 5  # one val attempt after every 5 new train attempts
    train_added = 0
    for stream in range(max(1, args.streams)):
        for row in train_rows:
            key = attempt_key(row["prompt_id"], stream, args.n, args.idea)
            if key not in completed:
                queue.append((row, stream))
                train_added += 1
                if val_rows and train_added % val_every == 0:
                    v = val_rows[val_i % len(val_rows)]
                    vkey = attempt_key(v["prompt_id"], 0, args.n, args.idea)
                    if vkey not in completed and (v, 0) not in queue:
                        queue.append((v, 0))
                    val_i += 1
    # Remaining val streams after train volume
    for stream in range(max(1, args.streams)):
        for row in val_rows:
            key = attempt_key(row["prompt_id"], stream, args.n, args.idea)
            if key not in completed and (row, stream) not in queue:
                queue.append((row, stream))
    # Priority front-load: gate prompts + early val probes (persistence evidence).
    priority: list[tuple[dict, int]] = []
    by_id = {r["prompt_id"]: r for r in bank}
    for gid in GATE_TEXT:
        row = by_id.get(gid)
        if row is None:
            # synthesize row from GATE text if id not in CompBench line map
            cat = gid.split("_", 1)[0]
            sp = "val" if "_val:" in gid else "train"
            row = {
                "prompt_id": gid,
                "category": cat,
                "split": sp if sp in ("train", "val") else "val",
                "text": GATE_TEXT[gid],
                "line": -1,
            }
        key = attempt_key(row["prompt_id"], 0, args.n, args.idea)
        if key not in completed:
            priority.append((row, 0))
    for row in val_rows[:40]:
        key = attempt_key(row["prompt_id"], 0, args.n, args.idea)
        if key not in completed and (row, 0) not in priority:
            priority.append((row, 0))
    # Front-load texture_val only until ~50 stream0 attempts (H5 ≥30 met); then resume train-heavy.
    texture_val_done = sum(
        1
        for k in completed
        if "|texture_val:" in str(k) and "|stream0|" in str(k)
    )
    texture_val_priority: list[tuple[dict, int]] = []
    texture_val_target = 50
    if texture_val_done < texture_val_target:
        for row in val_rows:
            if row.get("category") != "texture":
                continue
            key = attempt_key(row["prompt_id"], 0, args.n, args.idea)
            if key not in completed:
                texture_val_priority.append((row, 0))
            if texture_val_done + len(texture_val_priority) >= texture_val_target:
                break
    # Dedupe preserving order: texture_val (capped) + gates + early val, then remainder
    seen = set()
    merged: list[tuple[dict, int]] = []
    for item in texture_val_priority + priority + queue:
        k = attempt_key(item[0]["prompt_id"], item[1], args.n, args.idea)
        if k in seen:
            continue
        seen.add(k)
        merged.append(item)
    queue = merged
    if want_ids:
        queue = [(r, s) for (r, s) in queue if r["prompt_id"] in want_ids]

    if args.max_prompts is not None:
        queue = queue[: args.max_prompts]

    write_status(
        status_path,
        {
            "schema": STATUS_SCHEMA,
            "ts": utc_now(),
            "split": args.split,
            "idea": args.idea,
            "streams": args.streams,
            "n": args.n,
            "shortlist": args.shortlist,
            "target_successes": args.target_successes,
            "n_success": n_success,
            "n_success_quota_train": n_success,
            "n_success_total": n_success_total,
            "quota_excludes_val": True,
            "n_completed": len(completed),
            "n_pending_this_run": len(queue),
            "texture_val_priority": len(texture_val_priority),
            "out": str(out),
            "not_equal_cat_blip": True,
        },
    )

    if not queue:
        print("no pending prompts", flush=True)
        return
    if n_success >= args.target_successes:
        print("target already met (train quota)", n_success, flush=True)
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but unavailable")
    device = torch.device(args.device)
    clip_device = torch.device(args.clip_device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    if not (STAGING / "sd_turbo").is_dir():
        raise FileNotFoundError(STAGING / "sd_turbo")

    clip_model, clip_pre = clip.load("ViT-B/32", device=clip_device, jit=False)
    clip_model.eval()
    print("sd_clip_ready", flush=True)

    def load_sd_pipeline():
        sd = RewardStableDiffusion.from_pretrained(
            str(STAGING / "sd_turbo"),
            local_files_only=True,
            torch_dtype=dtype,
            variant="fp16",
            safety_checker=None,
            requires_safety_checker=False,
        ).to(device)
        sd.set_progress_bar_config(disable=True)
        return sd

    processed = 0
    pipe = load_sd_pipeline()
    for row, stream in queue:
        if n_success >= args.target_successes:
            break
        key = attempt_key(row["prompt_id"], stream, args.n, args.idea)
        print(f"prompt {key}: {GATE_TEXT.get(row['prompt_id'], row['text'])[:80]}", flush=True)
        try:
            if pipe is None:
                pipe = load_sd_pipeline()
            record, pipe = process_prompt(
                row,
                args=args,
                device=device,
                dtype=dtype,
                clip_device=clip_device,
                pipe=pipe,
                clip_model=clip_model,
                clip_pre=clip_pre,
                out=out,
                blip_device=args.blip_device,
                stream=stream,
                overlay_by_id=overlay_by_id,
            )
        except Exception as exc:
            record = {
                "schema": LEDGER_SCHEMA,
                "ts": utc_now(),
                "attempt_key": key,
                "prompt_id": row["prompt_id"],
                "text": row["text"],
                "split": row["split"],
                "category": row["category"],
                "stream": stream,
                "idea": args.idea,
                "success": False,
                "error": f"{type(exc).__name__}: {exc}",
                "not_equal_cat_blip": True,
            }
            pipe = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
                gc.collect()

        append_ledger(ledger_path, record)
        completed.add(key)
        if record.get("success"):
            n_success_total += 1
            if str(record.get("split") or row.get("split") or "") == "train":
                n_success += 1
        processed += 1
        counts = summarize_ledger(ledger_path)
        write_status(
            status_path,
            {
                "schema": STATUS_SCHEMA,
                "ts": utc_now(),
                "split": args.split,
                "idea": args.idea,
                "target_successes": args.target_successes,
                "n_success": n_success,
                "n_success_quota_train": n_success,
                "n_success_total": n_success_total,
                "quota_excludes_val": True,
                "counts": counts,
                "n_completed": len(completed),
                "last_attempt_key": key,
                "last_success": bool(record.get("success")),
                "last_delta": record.get("delta_blip_vs_identity"),
                "last_wall_sec": record.get("wall_sec"),
                "not_equal_cat_blip": True,
            },
        )
        print(
            json.dumps(
                {
                    "attempt_key": key,
                    "success": record.get("success"),
                    "major": record.get("major_improvement"),
                    "delta": record.get("delta_blip_vs_identity"),
                    "n_success": n_success,
                    "n_success_total": n_success_total,
                    "val_success": counts["success_val"],
                    "wall_sec": record.get("wall_sec"),
                    "error": record.get("error"),
                }
            ),
            flush=True,
        )

    counts = summarize_ledger(ledger_path)
    summary = {
        "updated": utc_now(),
        "idea": args.idea,
        "counts": counts,
        "train_success_rate": (
            counts["success_train"] / counts["train_attempts"] if counts["train_attempts"] else None
        ),
        "val_success_rate": (
            counts["success_val"] / counts["val_attempts"] if counts["val_attempts"] else None
        ),
        "target_successes": args.target_successes,
        "reached": counts["success_train"] >= args.target_successes,
        "quota_excludes_val": True,
        "not_equal_cat_blip": True,
    }
    (out / "eval").mkdir(parents=True, exist_ok=True)
    (out / "eval" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "REPORT.md").write_text(
        f"""# Massive clear-feat campaign report

Updated: {summary['updated']}
Idea: `{args.idea}`

## Counts
- **Train quota (toward 5k):** **{counts['success_train']}** / {args.target_successes}
- All labeled successes (incl. val diagnostic): {counts['success_total']} (val={counts['success_val']})
- majors (Δ≥0.20): {counts['major_total']} (train={counts['major_train']}, val={counts['major_val']})
- attempts: {counts['attempts']} (errors={counts['errors']})
- train success rate: {summary['train_success_rate']}
- val success rate: {summary['val_success_rate']}

## Honesty
BLIP-rr diagnostic only (`not_equal_cat_blip`). Val successes are **not** counted toward the 5k quota.
Metric val persistence ≠ Read/Tier B ≠ Equal-cat > 0.6135. See `analysis/EVAL_TRANSFER_AUDIT.md`.
"""
    )
    print("done", summary, flush=True)


if __name__ == "__main__":
    main()
