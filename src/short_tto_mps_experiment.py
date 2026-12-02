#!/usr/bin/env python3
"""Short test-time optimization experiment on Apple MPS (ImageReward + SD-Turbo).

This is an ablation path probe, not protocol-equivalent full ReNO (HPS+IR+CLIP+PickScore, 50 steps).
It measures whether reward ascent on z0 improves ImageReward / decoded quality vs identity
on a small CompBench prompt sample using local reno-staging weights.

Outputs: artifacts/short_tto_mps_v1/
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
sys.path.insert(0, str(RENO))

from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402
import ImageReward as RM  # noqa: E402
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize
from torchvision.transforms.functional import InterpolationMode


def clip_img_transform(size: int = 224):
    # Inline to avoid rewards/__init__ pulling pytorch_lightning / full reward suite.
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


class LocalImageRewardLoss:
    def __init__(self, device, dtype, ckpt: Path, med_config: Path, weighting: float = 1.0):
        self.name = "ImageReward"
        self.weighting = weighting
        self.dtype = dtype
        # Keep reward on same device as the diffusion image so grads flow.
        self.reward_device = device
        self.model = RM.load(
            str(ckpt),
            device=str(device),
            med_config=str(med_config),
            download_root=str(ckpt.parent),
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __call__(self, image: torch.Tensor, prompt: str) -> torch.Tensor:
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


def regularizer(latents: torch.Tensor, weight: float = 0.01) -> torch.Tensor:
    latent_norm = torch.linalg.vector_norm(latents).to(torch.float32)
    dim = math.prod(latents.shape[1:])
    return weight * (0.5 * latent_norm**2 - (dim - 1) * torch.log(latent_norm))


def load_prompts(n: int, seed: int = 0) -> list[dict]:
    man = json.loads((ROOT / "artifacts/mapper_real_export_v1/manifest.json").read_text())
    prompts = [p for p in man["prompts"] if p.get("split") == "validation"]
    if len(prompts) < n:
        prompts = man["prompts"]
    rng = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(prompts), generator=rng)[:n].tolist()
    return [prompts[i] for i in idx]


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def optimize_one(
    pipe,
    reward_loss: LocalImageRewardLoss,
    prompt: str,
    steps: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    preprocess,
    checkpoint_path: Path | None = None,
) -> dict:
    """Match ReNO LatentNoiseTrainer: Adam on z0, 1-step SD-Turbo decode, reward + latent regularizer."""
    from diffusers import DiffusionPipeline

    gen_device = "mps" if device.type == "mps" else "cpu"
    g = torch.Generator(device=gen_device).manual_seed(seed)
    z = torch.randn(1, 4, 64, 64, generator=g, dtype=dtype, device=device)
    z = z.detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr, eps=1e-2)
    history = []
    best = {"loss": float("inf"), "step": -1, "z": None, "rewards": None}
    z0 = z.detach().clone()
    img0_tensor = None

    for t in range(steps):
        t_step = time.time()
        opt.zero_grad(set_to_none=True)
        image = pipe.apply(
            latents=z,
            prompt=prompt,
            generator=torch.Generator(device=gen_device).manual_seed(seed),
            num_inference_steps=1,
            guidance_scale=0.0,
        )
        if img0_tensor is None:
            img0_tensor = image.detach().clone()
        pre = preprocess(image)
        loss_r = reward_loss(pre, prompt)
        loss = loss_r * reward_loss.weighting + regularizer(z)
        score = 2.0 - float(loss_r.detach().cpu())
        row = {
            "step": t,
            "loss_total": float(loss.detach().cpu()),
            "loss_reward": float(loss_r.detach().cpu()),
            "image_reward_score_proxy": score,
            "latent_mse_to_z0": float(torch.mean((z.detach() - z0) ** 2).cpu()),
        }
        history.append(row)
        if float(loss_r.detach().cpu()) < best["loss"]:
            best = {
                "loss": float(loss_r.detach().cpu()),
                "step": t,
                "z": z.detach().cpu().clone(),
                "rewards": row,
                "image": image.detach().clone(),
            }
            if checkpoint_path is not None:
                _atomic_torch_save(
                    {
                        "z0": z0.cpu(),
                        "z_best": best["z"],
                        "prompt": prompt,
                        "step": t,
                        "partial": True,
                    },
                    checkpoint_path,
                )
        if t != steps - 1:
            loss.backward()
            torch.nn.utils.clip_grad_norm_([z], 0.1)
            opt.step()
        print(
            f"    step {t}/{steps-1} IR={score:.4f} loss={row['loss_reward']:.4f} "
            f"({time.time()-t_step:.1f}s)",
            flush=True,
        )

    def to_pil(t):
        arr = t.detach().cpu().permute(0, 2, 3, 1).float().numpy()
        return DiffusionPipeline.numpy_to_pil(arr)[0]

    return {
        "prompt": prompt,
        "seed": seed,
        "history": history,
        "best": {k: v for k, v in best.items() if k not in ("z", "image")},
        "identity_reward_loss": history[0]["loss_reward"],
        "best_reward_loss": best["loss"],
        "identity_score": history[0]["image_reward_score_proxy"],
        "best_score": best["rewards"]["image_reward_score_proxy"],
        "delta_score": best["rewards"]["image_reward_score_proxy"] - history[0]["image_reward_score_proxy"],
        "images": {"identity": to_pil(img0_tensor), "best": to_pil(best["image"])},
        "best_latent": best["z"],
        "z0": z0.cpu(),
    }


def _load_resume_results(out: Path, prompts: list[dict], start_index: int) -> list[dict]:
    """Rebuild prior prompt rows from on-disk latents / incomplete summary when resuming."""
    inc_path = out / "summary_incomplete.json"
    if inc_path.exists() and start_index > 0:
        inc = json.loads(inc_path.read_text())
        rows = inc.get("rows") or []
        prior: list[dict] = []
        for i in range(min(start_index, len(rows), len(prompts))):
            row = rows[i]
            p = prompts[i]
            prior.append(
                {
                    "ok": True,
                    "prompt_id": p["id"],
                    "text": p["text"],
                    "identity_score": row.get("identity"),
                    "best_score": row.get("best"),
                    "delta_score": row.get("delta"),
                    "best_step": row.get("best_step"),
                    "resume_skipped": True,
                }
            )
        if len(prior) >= start_index:
            return prior
    prior = []
    for i in range(start_index):
        latent = out / "images" / f"{i:02d}_latents.pt"
        if not latent.exists():
            continue
        payload = torch.load(latent, map_location="cpu", weights_only=False)
        p = prompts[i]
        prior.append(
            {
                "ok": True,
                "prompt_id": payload.get("prompt_id") or p["id"],
                "text": payload.get("prompt") or p["text"],
                "resume_skipped": True,
            }
        )
    return prior


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-prompts", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="0-based prompt index to start from; skips earlier prompts and existing *_latents.pt",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/short_tto_mps_v1")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    if args.start_index < 0:
        raise SystemExit("--start-index must be >= 0")

    device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu")
    # fp32 on MPS for stable grads through VAE/UNet
    dtype = torch.float32
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)

    print(f"device={device} dtype={dtype}", flush=True)
    t0 = time.time()
    pipe = RewardStableDiffusion.from_pretrained(
        str(STAGING / "sd_turbo"),
        local_files_only=True,
        torch_dtype=dtype,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    # Keep gradient checkpointing (set in RewardStableDiffusion.__init__) — disabling
    # it OOMs M1 when ImageReward+SD-Turbo share MPS. Prefer slower stable steps.
    print("pipeline_ready", flush=True)

    reward = LocalImageRewardLoss(
        device=device,
        dtype=dtype,
        ckpt=STAGING / "image_reward" / "ImageReward.pt",
        med_config=STAGING / "image_reward" / "med_config.json",
        weighting=1.0,
    )
    preprocess = clip_img_transform(224)
    prompts = load_prompts(args.n_prompts, seed=args.seed)
    results = _load_resume_results(out, prompts, args.start_index) if args.start_index else []
    for i, p in enumerate(prompts):
        if i < args.start_index:
            continue
        final_latent = out / "images" / f"{i:02d}_latents.pt"
        if final_latent.exists():
            print(f"skip [{i+1}/{len(prompts)}] {p['id']}: already have {final_latent.name}", flush=True)
            continue
        text = p["text"]
        print(f"\n=== [{i+1}/{len(prompts)}] {p['id']}: {text[:80]} ===", flush=True)
        # unique seed per prompt
        seed = args.seed + 17 * i
        partial = out / "images" / f"{i:02d}_latents.partial.pt"
        try:
            r = optimize_one(
                pipe, reward, text, args.steps, args.lr, device, dtype, seed, preprocess,
                checkpoint_path=partial,
            )
        except Exception as e:
            print("FAIL", e, flush=True)
            results.append({"prompt_id": p["id"], "text": text, "ok": False, "error": str(e)})
            continue
        r["images"]["identity"].save(out / "images" / f"{i:02d}_identity.png")
        r["images"]["best"].save(out / "images" / f"{i:02d}_best.png")
        torch.save(
            {"z0": r["z0"], "z_best": r["best_latent"], "prompt": text, "prompt_id": p["id"]},
            out / "images" / f"{i:02d}_latents.pt",
        )
        partial.unlink(missing_ok=True)
        rec = {
            "ok": True,
            "prompt_id": p["id"],
            "text": text,
            "seed": seed,
            "identity_reward_loss": r["identity_reward_loss"],
            "best_reward_loss": r["best_reward_loss"],
            "identity_score": r["identity_score"],
            "best_score": r["best_score"],
            "delta_score": r["delta_score"],
            "best_step": r["best"]["step"],
            "history": r["history"],
        }
        results.append(rec)
        print(
            f"  IR score {r['identity_score']:.4f} -> {r['best_score']:.4f} (Δ={r['delta_score']:.4f}) best_step={r['best']['step']}",
            flush=True,
        )

    ok = [r for r in results if r.get("ok")]
    ladder_checkpoints = [5, 10, 20]

    def ladder_at(k: int) -> dict:
        deltas = []
        for r in ok:
            hist = r.get("history") or []
            if not hist:
                continue
            base = hist[0]["image_reward_score_proxy"]
            # best score within first min(k, len) steps
            window = hist[: min(k, len(hist))]
            best_s = max(h["image_reward_score_proxy"] for h in window)
            deltas.append(best_s - base)
        return {
            "k": k,
            "n": len(deltas),
            "mean_delta": float(sum(deltas) / max(len(deltas), 1)),
            "frac_improved": float(sum(1 for d in deltas if d > 0) / max(len(deltas), 1)),
        }

    summary = {
        "schema": "short-tto-mps-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "dtype": str(dtype),
        "n_prompts": len(prompts),
        "n_ok": len(ok),
        "start_index": args.start_index,
        "resumed": bool(args.start_index),
        "steps": args.steps,
        "lr": args.lr,
        "reward": "ImageReward-only (ablation)",
        "elapsed_sec": time.time() - t0,
        "mean_identity_score": float(sum(r["identity_score"] for r in ok) / max(len(ok), 1)),
        "mean_best_score": float(sum(r["best_score"] for r in ok) / max(len(ok), 1)),
        "mean_delta_score": float(sum(r["delta_score"] for r in ok) / max(len(ok), 1)),
        "frac_improved": float(sum(1 for r in ok if r["delta_score"] > 0) / max(len(ok), 1)),
        "distinguishable_reward_lift_ge_0_05": bool(
            ok and (sum(r["delta_score"] for r in ok) / len(ok)) >= 0.05
        ),
        "ladder": [ladder_at(k) for k in ladder_checkpoints if args.steps >= k],
        "results": results,
        "note": "Not full ReNO; MPS ImageReward ablation. Success signal is mean ImageReward score lift vs step0.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
