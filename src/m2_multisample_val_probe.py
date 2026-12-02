#!/usr/bin/env python3
"""Multi-sample M2 CVAE probe on the partial joint teacher export.

For each validation row, draw K prior samples and report:
  - prior-mean MSE
  - mean-of-K MSE
  - best-of-K vs teacher z* (oracle latent-MSE selector)
  - identity MSE

Oracle best-of-K is a **capacity upper bound**, not Equal-cat BLIP-VQA and not a
promotion gate. It asks whether the CVAE prior covers better residuals than the
deterministic mean — the bottleneck-MLP report's recommended next lever.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from production_mappers import MapperConfig, create_mapper  # noqa: E402

EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
DEFAULT_CKPT = ROOT / "artifacts/teacher_joint_m2_partial_2026-12-01/m2_w128_ld16_zinit_last.pt"
DEFAULT_OUT = ROOT / "artifacts/m2_multisample_val_probe_2026-12-02"


def load_val():
    val = load_file(EXPORT / "validation.safetensors")
    return (
        val["initial_latent"].float(),
        val["prompt_embedding"].float(),
        val["optimized_latent"].float(),
    )


@torch.no_grad()
def probe(ckpt: Path, *, k: int, device: str, max_rows: int) -> dict:
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw_cfg = payload.get("model_config")
    if isinstance(raw_cfg, dict):
        cfg = MapperConfig(**raw_cfg)
    else:
        cfg = MapperConfig(
            kind="m2", channels=4, text_dim=1024, width=128, latent_dim=16, depth=2, zero_init_output=True
        )
    model = create_mapper(cfg)
    state = payload.get("model") or payload.get("state_dict")
    if state is None:
        raise KeyError(f"no model weights in {ckpt}; keys={list(payload)[:20]}")
    model.load_state_dict(state)
    model = model.to(device).eval()
    z0, text, z_star = load_val()
    if max_rows > 0:
        z0, text, z_star = z0[:max_rows], text[:max_rows], z_star[:max_rows]
    z0 = z0.to(device)
    text = text.to(device)
    z_star = z_star.to(device)
    n = z0.shape[0]
    identity = float(torch.mean((z0 - z_star) ** 2))

    mean_pred = model.map(z0, text, prior_mean=True)
    mean_mse = float(torch.mean((mean_pred - z_star) ** 2))

    best_mses = []
    mean_k_mses = []
    for i in range(n):
        zi = z0[i : i + 1]
        ti = text[i : i + 1]
        yi = z_star[i : i + 1]
        samples = []
        for s in range(k):
            g = torch.Generator(device="cpu").manual_seed(10_000 + 97 * i + s)
            pred = model.map(zi, ti, generator=g, prior_mean=False)
            samples.append(pred)
        stack = torch.cat(samples, dim=0)
        per = torch.mean((stack - yi).reshape(k, -1) ** 2, dim=1)
        best_mses.append(float(per.min()))
        mean_k_mses.append(float(per.mean()))

    best_of_k = float(sum(best_mses) / len(best_mses))
    mean_of_k = float(sum(mean_k_mses) / len(mean_k_mses))

    def rel(mse: float) -> float:
        return (identity - mse) / max(identity, 1e-12)

    return {
        "schema": "m2-multisample-val-probe-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "ckpt": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt),
        "export": str(EXPORT.relative_to(ROOT)),
        "n_val": n,
        "k": k,
        "device": device,
        "held_out_vqa": False,
        "not_a_promotion": True,
        "oracle_selector": "latent_mse_to_teacher_zstar",
        "identity_mse": identity,
        "prior_mean_mse": mean_mse,
        "mean_of_k_mse": mean_of_k,
        "best_of_k_oracle_mse": best_of_k,
        "rel_vs_identity": {
            "prior_mean": rel(mean_mse),
            "mean_of_k": rel(mean_of_k),
            "best_of_k_oracle": rel(best_of_k),
        },
        "note": (
            "Oracle best-of-K uses teacher z* MSE as selector — not BLIP-VQA, not reward. "
            "If best-of-K still ≈ identity, CVAE prior does not cover useful residuals on this export. "
            "Equal-cat bar remains 0.6135."
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-rows", type=int, default=0, help="0 = full val (151)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if not args.ckpt.is_file():
        raise SystemExit(f"missing checkpoint: {args.ckpt}")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summary = probe(args.ckpt, k=args.k, device=args.device, max_rows=args.max_rows)
    summary["wall_sec"] = time.time() - t0
    path = args.out / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
