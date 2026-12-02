#!/usr/bin/env python3
"""Local MPS smoke: joint four-reward ReNO on 1–N gate prompts.

This is a **device/path probe**, not Phase A (Phase A is CUDA 50-pt on
Kaggle/Colab). Default n_points=10 to fit laptop unified memory; pass
--n-points 50 to match the teacher recipe when VRAM allows.

Does not score Equal-cat BLIP-VQA. Does not claim a noun-gate pass.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize
from torchvision.transforms.functional import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
GATE = ROOT / "notebooks/kaggle_short_reno_gate"
OUT = ROOT / "artifacts/local_joint_mps_gate_smoke"

sys.path.insert(0, str(GATE))
sys.path.insert(0, str(RENO))

from reno_teacher import REWARD_WEIGHTS, run_trajectory  # noqa: E402


def clip_img_transform(size: int = 224):
    return Compose(
        [
            Resize(size, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(size),
            Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


def load_class(mod_file: Path, class_name: str):
    spec = importlib.util.spec_from_file_location(mod_file.stem, mod_file)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # package-style imports inside reno rewards use `from rewards.x`
    pkg = "rewards" if "rewards" in str(mod_file) else None
    if pkg:
        if pkg not in sys.modules:
            import types

            sys.modules[pkg] = types.ModuleType(pkg)
            sys.modules[pkg].__path__ = [str(RENO / "rewards")]
        sys.modules[f"{pkg}.{mod_file.stem}"] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, class_name)


def gate_prompts(n: int) -> list[dict]:
    # Prefer binding-failure IDs first.
    priority = [
        "color_val:281",
        "color_val:136",
        "shape_val:83",
        "shape_val:181",
        "texture_val:15",
    ]
    entry = GATE / "short_reno_gate_entry.py"
    spec = importlib.util.spec_from_file_location("short_reno_gate_entry", entry)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Avoid running main; only need GATE_PROMPTS — load via runpy-less exec of constants
    # Safer: import after path insert
    import short_reno_gate_entry as srg  # type: ignore

    by_id = {r["prompt_id"]: r for r in srg.GATE_PROMPTS}
    rows = []
    for pid in priority:
        if pid in by_id:
            rows.append(by_id[pid])
        if len(rows) >= n:
            return rows
    for r in srg.GATE_PROMPTS:
        if r["prompt_id"] not in {x["prompt_id"] for x in rows}:
            rows.append(r)
        if len(rows) >= n:
            break
    return rows


def _stub_hpsv2_turtle() -> None:
    """hpsv2 open_clip does `from turtle import forward`, which needs Tk on macOS Homebrew Python."""
    import types

    if "turtle" not in sys.modules:
        turtle = types.ModuleType("turtle")

        def forward(*_a, **_k):
            raise RuntimeError("stub turtle.forward should not run")

        turtle.forward = forward  # type: ignore[attr-defined]
        sys.modules["turtle"] = turtle


def build_stack(device: torch.device, dtype: torch.dtype):
    _stub_hpsv2_turtle()
    # Import reward classes without rewards/__init__ (avoids pytorch_lightning).
    RewardStableDiffusion = load_class(
        RENO / "models" / "RewardStableDiffusion.py", "RewardStableDiffusion"
    )
    # Ensure base_reward is importable for subclass modules
    load_class(RENO / "rewards" / "base_reward.py", "BaseRewardLoss")
    HPSLoss = load_class(RENO / "rewards" / "hps.py", "HPSLoss")
    ImageRewardLoss = load_class(RENO / "rewards" / "imagereward.py", "ImageRewardLoss")
    CLIPLoss = load_class(RENO / "rewards" / "clip.py", "CLIPLoss")
    PickScoreLoss = load_class(RENO / "rewards" / "pickscore.py", "PickScoreLoss")
    BaseRewardLoss = load_class(RENO / "rewards" / "base_reward.py", "BaseRewardLoss")

    import os

    # Prefer staging HF cache so HPS/CLIP do not re-download ViT-H-14 (~GB).
    os.environ.setdefault("HF_HOME", str(STAGING))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(STAGING))
    cache = str(STAGING)

    pipe = RewardStableDiffusion.from_pretrained(
        str(STAGING / "sd_turbo"),
        local_files_only=True,
        torch_dtype=dtype,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    # Build HPS: architecture only (no 3.9GB LAION preload), then local HPS head.
    from hpsv2.src.open_clip import create_model, get_tokenizer

    hps_ckpt = STAGING / "hps" / "HPS_v2.1_compressed.pt"
    if not hps_ckpt.is_file():
        raise FileNotFoundError(f"missing local HPS checkpoint: {hps_ckpt}")
    print(f"loading HPS architecture + {hps_ckpt.name} …", flush=True)
    hps = HPSLoss.__new__(HPSLoss)
    # pretrained=None → random init skeleton; HPS state_dict overwrites fully.
    hps.hps_model = create_model(
        "ViT-H-14",
        pretrained=None,
        precision=dtype,
        device="cpu",
        cache_dir=cache,
    )
    state = torch.load(hps_ckpt, map_location="cpu", weights_only=False)
    sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    hps.hps_model.load_state_dict(sd)
    del state, sd
    hps.hps_tokenizer = get_tokenizer("ViT-H-14")
    hps.hps_model = hps.hps_model.to(device, dtype=dtype)
    hps.hps_model.eval()
    BaseRewardLoss.freeze_parameters(hps.hps_model.parameters())
    BaseRewardLoss.__init__(hps, "HPS", 5.0)
    try:
        hps.hps_model.set_grad_checkpointing(True)
    except Exception:
        pass

    def get_text_features(prompt: str):
        hps_text = hps.hps_tokenizer(prompt).to(device)
        return hps.hps_model.encode_text(hps_text)

    hps.get_text_features = get_text_features  # type: ignore
    hps.get_image_features = lambda image: hps.hps_model.encode_image(image)  # type: ignore
    hps.compute_loss = lambda image_features, text_features: (  # type: ignore
        1 - torch.diagonal(image_features @ text_features.T)[0]
    )
    print("HPS ready", flush=True)

    import ImageReward as RM

    ir_pt = STAGING / "image_reward" / "ImageReward.pt"
    ir_med = STAGING / "image_reward" / "med_config.json"
    if not ir_pt.is_file():
        raise FileNotFoundError(f"missing local ImageReward: {ir_pt}")
    print(f"loading ImageReward from {ir_pt} …", flush=True)
    image_reward = ImageRewardLoss.__new__(ImageRewardLoss)
    image_reward.name = "ImageReward"
    image_reward.weighting = 1.0
    image_reward.dtype = dtype
    # Pass checkpoint path as name to skip HF re-download of ImageReward.pt.
    image_reward.imagereward_model = RM.load(
        str(ir_pt),
        device=str(device),
        download_root=cache,
        med_config=str(ir_med) if ir_med.is_file() else None,
    )
    image_reward.imagereward_model = image_reward.imagereward_model.to(device=device, dtype=dtype)
    image_reward.imagereward_model.eval()
    BaseRewardLoss.freeze_parameters(image_reward.imagereward_model.parameters())
    # Bind score methods from class
    image_reward.__call__ = ImageRewardLoss.__call__.__get__(image_reward, ImageRewardLoss)
    image_reward.score_diff = ImageRewardLoss.score_diff.__get__(image_reward, ImageRewardLoss)
    print("ImageReward ready", flush=True)

    from transformers import AutoProcessor, CLIPModel

    print("loading CLIP processor/model from staging …", flush=True)
    laion_local = STAGING / "laion_clip"
    if not (laion_local / "config.json").exists():
        raise FileNotFoundError(f"missing local CLIP dir: {laion_local}")
    processor = AutoProcessor.from_pretrained(str(laion_local), local_files_only=True)
    clip = CLIPLoss.__new__(CLIPLoss)
    clip.tokenizer = processor
    clip.clip_model = CLIPModel.from_pretrained(
        str(laion_local), local_files_only=True, use_safetensors=True
    )
    clip.clip_model = clip.clip_model.to(device, dtype=dtype)
    clip.clip_model.eval()
    BaseRewardLoss.freeze_parameters(clip.clip_model.parameters())
    BaseRewardLoss.__init__(clip, "CLIP", 1.0)
    try:
        clip.clip_model.gradient_checkpointing_enable()
    except Exception:
        pass

    def clip_text_features(prompt: str):
        prompt_token = clip.tokenizer(
            prompt, return_tensors="pt", padding=True, max_length=77, truncation=True
        ).to(device)
        return clip.clip_model.get_text_features(**prompt_token)

    clip.get_text_features = clip_text_features  # type: ignore
    clip.get_image_features = lambda image: clip.clip_model.get_image_features(image)  # type: ignore
    clip.compute_loss = (  # type: ignore
        lambda image_features, text_features: 100
        - (image_features @ text_features.T).mean() * clip.clip_model.logit_scale.exp()
    )
    print("CLIP ready", flush=True)

    print("loading PickScore from staging …", flush=True)
    pick = PickScoreLoss.__new__(PickScoreLoss)
    BaseRewardLoss.__init__(pick, "PickScore", 0.05)
    pick.tokenizer = processor
    pick_path = STAGING / "pickscore"
    if not (pick_path / "config.json").exists():
        raise FileNotFoundError(f"missing local PickScore: {pick_path}")
    pick_model = CLIPModel.from_pretrained(
        str(pick_path), local_files_only=True, use_safetensors=True
    )
    pick.pickscore_model = pick_model.to(device, dtype=dtype)
    pick.pickscore_model.eval()
    BaseRewardLoss.freeze_parameters(pick.pickscore_model.parameters())

    def pick_text_features(prompt: str):
        prompt_token = pick.tokenizer(
            prompt, return_tensors="pt", padding=True, max_length=77, truncation=True
        ).to(device)
        return pick.pickscore_model.get_text_features(**prompt_token)

    pick.get_text_features = pick_text_features  # type: ignore
    pick.get_image_features = lambda image: pick.pickscore_model.get_image_features(image)  # type: ignore
    pick.compute_loss = (  # type: ignore
        lambda image_features, text_features: 30
        - (pick.pickscore_model.logit_scale.exp() * (image_features @ text_features.T)).mean()
    )
    print("PickScore ready", flush=True)

    scorers = {
        "HPS": hps,
        "ImageReward": image_reward,
        "CLIP": clip,
        "PickScore": pick,
    }
    for name, w in REWARD_WEIGHTS:
        assert scorers[name].name == name and float(scorers[name].weighting) == w

    def generate(latent, prompt):
        gen = torch.Generator(device="mps" if device.type == "mps" else "cpu").manual_seed(0)
        return pipe.apply(
            latents=latent,
            prompt=prompt,
            generator=gen,
            num_inference_steps=1,
            guidance_scale=0.0,
            height=512,
            width=512,
        )

    def make_score(name):
        def _score(image, prompt):
            return scorers[name](image, prompt)

        return _score

    rewards = {name: make_score(name) for name, _ in REWARD_WEIGHTS}
    return generate, clip_img_transform(224), rewards, pipe


def to_pil(t: torch.Tensor):
    from diffusers import DiffusionPipeline

    arr = t.detach().cpu().permute(0, 2, 3, 1).float().numpy()
    return DiffusionPipeline.numpy_to_pil(arr)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-prompts", type=int, default=1)
    ap.add_argument("--n-points", type=int, default=10)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    device = torch.device(
        args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    )
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)

    print(f"device={device} dtype={dtype} n_points={args.n_points}", flush=True)
    t0 = time.time()
    generate, preprocess, rewards, _pipe = build_stack(device, dtype)
    print("stack_ready", flush=True)

    prompts = gate_prompts(args.n_prompts)
    results = []
    for i, row in enumerate(prompts):
        print(f"\n=== [{i+1}/{len(prompts)}] {row['prompt_id']}: {row['text']} ===", flush=True)
        seed = 0 + 17 * i
        # MPS requires an MPS generator when sampling on device; CPU then .to() is safer.
        g = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(1, 4, 64, 64, generator=g, dtype=dtype).to(device)
        try:
            result = run_trajectory(
                z,
                row["text"],
                generate,
                preprocess,
                rewards,
                mode="joint",
                n_points=args.n_points,
            )
        except Exception as e:
            print("FAIL", type(e).__name__, e, flush=True)
            results.append({"ok": False, "prompt_id": row["prompt_id"], "error": str(e)})
            continue

        to_pil(result.initial_image).save(out / "images" / f"{i:02d}_identity.png")
        to_pil(result.best_image).save(out / "images" / f"{i:02d}_best.png")
        torch.save(
            {
                "z0": result.initial_latent.cpu(),
                "z_best": result.best_latent.cpu(),
                "prompt_id": row["prompt_id"],
                "text": row["text"],
                "best_index": result.best_index,
                "n_points": args.n_points,
            },
            out / "images" / f"{i:02d}_latents.pt",
        )
        ir = [float(t["losses"]["ImageReward"]) for t in result.trace]
        ir_best = int(min(range(len(ir)), key=lambda j: ir[j]))
        rec = {
            "ok": True,
            "prompt_id": row["prompt_id"],
            "text": row["text"],
            "seed": seed,
            "best_index_joint": result.best_index,
            "best_index_ir_only": ir_best,
            "indices_differ": result.best_index != ir_best,
            "identity_weighted_loss": float(result.trace[0]["weighted_reward_loss"]),
            "best_weighted_loss": float(result.trace[result.best_index]["weighted_reward_loss"]),
            "identity_losses": {k: float(result.trace[0]["losses"][k]) for k, _ in REWARD_WEIGHTS},
            "best_losses": {
                k: float(result.trace[result.best_index]["losses"][k]) for k, _ in REWARD_WEIGHTS
            },
            "trace": [
                {
                    "index": t["index"],
                    "weighted_reward_loss": float(t["weighted_reward_loss"]),
                    "losses": {k: float(t["losses"][k]) for k, _ in REWARD_WEIGHTS},
                }
                for t in result.trace
            ],
        }
        results.append(rec)
        print(
            f"  joint_best={result.best_index} ir_best={ir_best} differ={rec['indices_differ']} "
            f"wloss {rec['identity_weighted_loss']:.4f}->{rec['best_weighted_loss']:.4f}",
            flush=True,
        )

    ok = [r for r in results if r.get("ok")]
    summary = {
        "schema": "local-joint-mps-gate-smoke-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "dtype": str(dtype),
        "n_points": args.n_points,
        "n_prompts": len(prompts),
        "n_ok": len(ok),
        "phase_a_equivalent": args.n_points == 50 and len(ok) >= 15,
        "held_out_vqa": False,
        "clears_random_0_6135": False,
        "elapsed_sec": time.time() - t0,
        "frac_joint_differs_from_ir": float(sum(1 for r in ok if r["indices_differ"]) / max(len(ok), 1)),
        "results": results,
        "note": "MPS smoke. Not sealed BLIP-VQA. Not a noun-gate pass. Prefer CUDA Phase A at 50 points.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
