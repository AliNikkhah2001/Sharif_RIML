#!/usr/bin/env python3
"""Kaggle short ImageReward TTO entry.

CPU (this machine, or a Kaggle CPU kernel): write the prompt plan and exit
before any model download. CUDA: 10-step ImageReward ascent on the 15 mapper
validation prompts that make up the vqav9 rows (5 prompts x 12 seeds = 60
images per category). One seed per prompt here. Not a held-out VQA score.

Do not push this kernel while the GPU quota is 0. Last measurement in the
durable log: 0.00h until 2026-12-05T00:00:00. This file does not poll Kaggle.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Mapper validation prompts, category order color then shape then texture.
# Exploratory teacher shards contain only texture_val:30 of these 15.
GATE_PROMPTS = (
    {"prompt_id": "color_val:12", "category": "color", "text": "a red bear and a brown book"},
    {"prompt_id": "color_val:134", "category": "color", "text": "a yellow book and a red vase"},
    {"prompt_id": "color_val:136", "category": "color", "text": "a brown bird and a blue bear"},
    {"prompt_id": "color_val:193", "category": "color", "text": "a yellow leaf and a green butterfly"},
    {"prompt_id": "color_val:281", "category": "color", "text": "Many stoplights flash yellow on a snow covered street."},
    {"prompt_id": "shape_val:181", "category": "shape", "text": "a pyramidal mountain and a conical volcano"},
    {"prompt_id": "shape_val:297", "category": "shape", "text": "The big elephant and the small mouse made an unlikely pair."},
    {"prompt_id": "shape_val:83", "category": "shape", "text": "a round cookie and a square tin"},
    {"prompt_id": "shape_val:91", "category": "shape", "text": "a big tiger and a small kitten"},
    {"prompt_id": "shape_val:96", "category": "shape", "text": "a big elephant and a small cricket"},
    {"prompt_id": "texture_val:132", "category": "texture", "text": "a rubber tire and a fluffy rug"},
    {"prompt_id": "texture_val:15", "category": "texture", "text": "a leather wallet and a glass window"},
    {"prompt_id": "texture_val:207", "category": "texture", "text": "a metallic bracelet and a fabric jacket"},
    {"prompt_id": "texture_val:30", "category": "texture", "text": "a plastic container and a glass jar"},
    {"prompt_id": "texture_val:72", "category": "texture", "text": "a rubber tire and a plastic bottle"},
)

# Second wave only. Four complete exploratory seeds, rank(latent MSE)+rank(IR loss at step 0).
# Not the sealed VQA set. texture_val:267 was skipped because only one seed landed.
EXPLORATORY_SECOND_WAVE = (
    {"prompt_id": "color_val:158", "category": "color", "text": "a yellow pen and a blue highlighter", "latent_mse": 0.047204278224388815, "ir_loss_start": 3.9365234375, "n_seeds": 4},
    {"prompt_id": "color_val:210", "category": "color", "text": "a brown snake and a green log", "latent_mse": 0.04612608885377139, "ir_loss_start": 3.54150390625, "n_seeds": 4},
    {"prompt_id": "color_val:205", "category": "color", "text": "a blue bird and a yellow canary", "latent_mse": 0.04720911147169896, "ir_loss_start": 2.69775390625, "n_seeds": 4},
    {"prompt_id": "color_val:181", "category": "color", "text": "a yellow frog and a green fly", "latent_mse": 0.04223452691292086, "ir_loss_start": 2.6962890625, "n_seeds": 4},
    {"prompt_id": "shape_val:215", "category": "shape", "text": "a short book and a long bookmark", "latent_mse": 0.045249834855183996, "ir_loss_start": 2.357421875, "n_seeds": 4},
    {"prompt_id": "shape_val:12", "category": "shape", "text": "a pentagonal postbox and a pyramidal obelisk", "latent_mse": 0.04665278491044843, "ir_loss_start": 1.779541015625, "n_seeds": 4},
    {"prompt_id": "shape_val:189", "category": "shape", "text": "a round doughnut and a square napkin.", "latent_mse": 0.047139299686078384, "ir_loss_start": 1.673095703125, "n_seeds": 4},
    {"prompt_id": "color_val:20", "category": "color", "text": "a red cake and a blue suitcase", "latent_mse": 0.04198341397208349, "ir_loss_start": 2.40380859375, "n_seeds": 4},
)

STEPS = 10
LR = 0.05
BASE_SEED = 1
SD_TURBO_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
# sha256 of the 15 {prompt_id, category, text} rows. Local dry run also checks
# artifacts/mapper_real_export_v1/manifest.json when that file is present.
GATE_DIGEST = "1baef4609b6c51f05305304f4d4c1e7453500ac7e3171d510f3ca9d447a4910a"
# Optional. dataset_sources stays empty: these 15 prompts are embedded, and 14
# of them are absent from the landed teacher shards. A mount is used only when
# model_index.json is already under one of these directories.
SD_MOUNT_CANDIDATES = (
    Path("/kaggle/input/sd-turbo"),
    Path("/kaggle/input/stabilityai/sd-turbo"),
    Path("/kaggle/input/datasets/stabilityai/sd-turbo"),
)


def output_dir() -> Path:
    kaggle = Path("/kaggle/working")
    if kaggle.is_dir():
        return kaggle / "short_tto_priority"
    root = HERE.parents[1]
    return root / "artifacts/kaggle_short_tto_priority_dryrun"


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def gate_digest() -> str:
    blob = json.dumps(
        [{"prompt_id": row["prompt_id"], "category": row["category"], "text": row["text"]} for row in GATE_PROMPTS],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def assert_matches_local_manifest() -> bool:
    manifest = HERE.parents[1] / "artifacts/mapper_real_export_v1/manifest.json"
    if not manifest.is_file():
        return False
    rows = [p for p in json.loads(manifest.read_text())["prompts"] if p.get("split") == "validation"]
    got = [(p["id"], p["category"], p["text"]) for p in rows]
    expected = [(row["prompt_id"], row["category"], row["text"]) for row in GATE_PROMPTS]
    if got != expected:
        raise ValueError("gate list drifted from mapper validation manifest order")
    return True


def assert_plan() -> None:
    if len(GATE_PROMPTS) != 15:
        raise ValueError("gate prompt list must stay the 15 mapper validation prompts")
    categories = [row["category"] for row in GATE_PROMPTS]
    if categories != ["color"] * 5 + ["shape"] * 5 + ["texture"] * 5:
        raise ValueError(f"gate order must be 5 color, 5 shape, 5 texture; got {categories}")
    ids = [row["prompt_id"] for row in GATE_PROMPTS]
    if len(set(ids)) != 15:
        raise ValueError("duplicate gate prompt id")
    digest = gate_digest()
    if digest != GATE_DIGEST:
        raise ValueError(f"gate digest {digest} != {GATE_DIGEST}")
    assert_matches_local_manifest()


def kaggle_input_listing() -> dict:
    root = Path("/kaggle/input")
    if not root.is_dir():
        return {"present": False, "children": []}
    return {"present": True, "children": sorted(path.name for path in root.iterdir())[:200]}


def find_sd_turbo_dir() -> Path | None:
    for root in SD_MOUNT_CANDIDATES:
        if (root / "model_index.json").is_file():
            return root
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "model_index.json").is_file():
                return child
    return None


def _atomic_torch_save(payload: dict, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def plan_payload(cuda: bool) -> dict:
    return {
        "schema": "short-tto-kaggle-plan-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "held_out_vqa": False,
        "not_a_promotion": True,
        "do_not_push_before": "2026-12-05T00:00:00",
        "status": "cuda_ready" if cuda else "cpu_dry_run",
        "gpu_path_executed": False,
        "cuda": cuda,
        "steps": STEPS,
        "lr": LR,
        "base_seed": BASE_SEED,
        "sd_turbo_revision": SD_TURBO_REVISION,
        "gate_digest_sha256": GATE_DIGEST,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "dataset_mount_policy": (
            "dataset_sources is empty on purpose. The 15 prompts are embedded. "
            "14 of 15 are absent from the landed expscale teacher shards, so those "
            "shards are not mounted. SD-Turbo uses a mounted model_index.json when "
            "one of the candidate directories exists, otherwise the pinned Hugging Face revision."
        ),
        "kaggle_input": kaggle_input_listing(),
        "sd_turbo_mount": str(find_sd_turbo_dir() or ""),
        "reward": "ImageReward-only",
        "protocol_gap": (
            "This kernel is ImageReward-only Adam (lr 0.05, grad clip 0.1, 10 steps). "
            "The 0.7427 teacher is ReNO: HPS 5, ImageReward 1, CLIP 1, PickScore 0.05, "
            "SGD lr 5, 50 points. Fifteen images are not the 60-per-category Equal-cat score. "
            "Do not compare this kernel's ImageReward deltas to 0.6135."
        ),
        "prompt_order_reason": (
            "The 15 mapper validation prompts are the vqav9 rows "
            "(5 prompts x 12 seeds = 60 images per category). "
            "14 of 15 have no pair in the landed expscale shards, so they cannot be "
            "ranked by teacher latent MSE. Color is first because exploratory validation "
            "identity ImageReward loss is 2.011 color, 1.714 shape, 1.633 texture."
        ),
        "gate_prompts": list(GATE_PROMPTS),
        "exploratory_second_wave_not_this_kernel": list(EXPLORATORY_SECOND_WAVE),
        "only_gate_prompt_with_teacher_pair": {
            "prompt_id": "texture_val:30",
            "n_seeds_landed": 1,
            "latent_mse": 0.04017571661415758,
            "ir_loss_start": 2.0625,
            "ir_lift": 1.8037109375,
            "clip_lift": 22.90625,
            "note": "Latent MSE is typical. CLIP lift is high. Pixel MSE was not decoded.",
        },
        "pixel_latent_calibration_n3": [
            {"prompt_id": "color_val:202", "pixel_mse": 0.14236004650592804, "latent_mse": 0.0402182540546923, "ir_loss_start": 1.3505859375},
            {"prompt_id": "shape_val:184", "pixel_mse": 0.09241916239261627, "latent_mse": 0.040188497529183735, "ir_loss_start": 0.86328125},
            {"prompt_id": "texture_val:147", "pixel_mse": 0.06356983631849289, "latent_mse": 0.03877998462004077, "ir_loss_start": 0.1689453125},
        ],
        "calibration_note": (
            "On these three decoded seeds, pixel MSE and latent MSE have the same order, "
            "but latent MSE only moves from 0.04022 to 0.03878 while pixel MSE moves from "
            "0.142 to 0.064. Do not spend TTO budget by latent MSE rank."
        ),
    }


def write_plan(cuda: bool) -> Path:
    assert_plan()
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    path.write_text(json.dumps(plan_payload(cuda), indent=2) + "\n")
    print(f"wrote {path} cuda={cuda}", flush=True)
    return path


def regularizer(latents, weight: float = 0.01):
    import torch

    latent_norm = torch.linalg.vector_norm(latents).to(torch.float32)
    dim = math.prod(latents.shape[1:])
    return weight * (0.5 * latent_norm**2 - (dim - 1) * torch.log(latent_norm))


class LocalImageRewardLoss:
    def __init__(self, device, ckpt_name: str = "ImageReward-v1.0"):
        import ImageReward as RM

        self.weighting = 1.0
        self.reward_device = device
        self.model = RM.load(ckpt_name, device=str(device))
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def __call__(self, image, prompt: str):
        import torch

        img = image.to(self.reward_device, dtype=torch.float32)
        text_input = self.model.blip.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=35,
            return_tensors="pt",
        ).to(self.reward_device)
        image_embeds = self.model.blip.visual_encoder(img)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.reward_device)
        text_output = self.model.blip.text_encoder(
            text_input.input_ids,
            attention_mask=text_input.attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        txt_features = text_output.last_hidden_state[:, 0, :].to(dtype=torch.float32)
        rewards = self.model.mlp(txt_features)
        rewards = (rewards - self.model.mean) / self.model.std
        return (2 - rewards).mean()


def clip_img_transform(size: int = 224):
    from torchvision.transforms import CenterCrop, Compose, Normalize, Resize
    from torchvision.transforms.functional import InterpolationMode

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


def optimize_one(
    pipe,
    reward_loss,
    preprocess,
    prompt: str,
    steps: int,
    lr: float,
    seed: int,
    checkpoint_path: Path | None = None,
    prompt_id: str = "",
):
    import time

    import torch
    from diffusers import DiffusionPipeline

    device = torch.device("cuda")
    dtype = torch.float32
    generator = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn(1, 4, 64, 64, generator=generator, dtype=dtype, device=device)
    z = z.detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr, eps=1e-2)
    z0 = z.detach().clone()
    history = []
    best = {"loss": float("inf"), "step": -1, "z": None, "image": None}
    img0 = None
    for step in range(steps):
        started = time.time()
        opt.zero_grad(set_to_none=True)
        image = pipe.apply(
            latents=z,
            prompt=prompt,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            num_inference_steps=1,
            guidance_scale=0.0,
        )
        if img0 is None:
            img0 = image.detach().clone()
        loss_r = reward_loss(preprocess(image), prompt)
        loss = loss_r * reward_loss.weighting + regularizer(z)
        score = 2.0 - float(loss_r.detach().cpu())
        history.append(
            {
                "step": step,
                "loss_reward": float(loss_r.detach().cpu()),
                "image_reward_score_proxy": score,
                "latent_mse_to_z0": float(torch.mean((z.detach() - z0) ** 2).cpu()),
                "seconds": time.time() - started,
            }
        )
        if float(loss_r.detach().cpu()) < best["loss"]:
            best = {
                "loss": float(loss_r.detach().cpu()),
                "step": step,
                "z": z.detach().cpu().clone(),
                "image": image.detach().clone(),
                "score": score,
            }
            if checkpoint_path is not None:
                _atomic_torch_save(
                    {
                        "z0": z0.cpu(),
                        "z_best": best["z"],
                        "prompt": prompt,
                        "prompt_id": prompt_id,
                        "step": step,
                        "partial": True,
                    },
                    checkpoint_path,
                )
        if step != steps - 1:
            loss.backward()
            torch.nn.utils.clip_grad_norm_([z], 0.1)
            opt.step()
        print(f"    step {step}/{steps - 1} IR={score:.4f} ({history[-1]['seconds']:.1f}s)", flush=True)

    def to_pil(tensor):
        arr = tensor.detach().cpu().permute(0, 2, 3, 1).float().numpy()
        return DiffusionPipeline.numpy_to_pil(arr)[0]

    return {
        "history": history,
        "identity_score": history[0]["image_reward_score_proxy"],
        "best_score": best["score"],
        "delta_score": best["score"] - history[0]["image_reward_score_proxy"],
        "best_step": best["step"],
        "images": {"identity": to_pil(img0), "best": to_pil(best["image"])},
        "z0": z0.cpu(),
        "z_best": best["z"],
    }


def run_cuda(out: Path) -> None:
    import subprocess

    import torch
    from reward_stable_diffusion import RewardStableDiffusion

    if not torch.cuda.is_available():
        raise RuntimeError("run_cuda called without CUDA")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "diffusers==0.32.2",
            "transformers==4.49.0",
            "tokenizers==0.21.1",
            "accelerate==1.3.0",
            "huggingface-hub==0.29.3",
            "safetensors==0.5.3",
            "image-reward==1.5",
        ],
        check=True,
        timeout=600,
    )
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    mounted = find_sd_turbo_dir()
    pretrained = str(mounted) if mounted is not None else "stabilityai/sd-turbo"
    load_kwargs = {
        "torch_dtype": torch.float32,
        "variant": "fp16",
        "safety_checker": None,
        "requires_safety_checker": False,
    }
    if mounted is None:
        load_kwargs["revision"] = SD_TURBO_REVISION
    else:
        load_kwargs["local_files_only"] = True
    pipe = RewardStableDiffusion.from_pretrained(pretrained, **load_kwargs)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    reward = LocalImageRewardLoss(torch.device("cuda"))
    preprocess = clip_img_transform(224)
    results = []
    for index, row in enumerate(GATE_PROMPTS):
        seed = BASE_SEED + 17 * index
        partial = images / f"{index:02d}_latents.partial.pt"
        print(f"\n=== [{index + 1}/{len(GATE_PROMPTS)}] {row['prompt_id']}: {row['text']} ===", flush=True)
        optimized = optimize_one(
            pipe, reward, preprocess, row["text"], STEPS, LR, seed,
            checkpoint_path=partial, prompt_id=row["prompt_id"],
        )
        optimized["images"]["identity"].save(images / f"{index:02d}_identity.png")
        optimized["images"]["best"].save(images / f"{index:02d}_best.png")
        torch.save(
            {
                "z0": optimized["z0"],
                "z_best": optimized["z_best"],
                "prompt": row["text"],
                "prompt_id": row["prompt_id"],
            },
            images / f"{index:02d}_latents.pt",
        )
        partial.unlink(missing_ok=True)
        results.append(
            {
                "ok": True,
                "prompt_id": row["prompt_id"],
                "text": row["text"],
                "seed": seed,
                "identity_score": optimized["identity_score"],
                "best_score": optimized["best_score"],
                "delta_score": optimized["delta_score"],
                "best_step": optimized["best_step"],
                "history": optimized["history"],
            }
        )
    payload = plan_payload(True)
    payload["gpu_path_executed"] = True
    payload["status"] = "cuda_complete"
    payload["n_ok"] = len(results)
    payload["results"] = results
    payload["mean_delta_score"] = sum(row["delta_score"] for row in results) / len(results)
    (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in ("status", "n_ok", "mean_delta_score")}, indent=2), flush=True)


def main() -> None:
    cuda = cuda_available()
    path = write_plan(cuda)
    if not cuda:
        print("cpu_dry_run_stop_before_model_download", flush=True)
        return
    run_cuda(path.parent)


if __name__ == "__main__":
    main()
