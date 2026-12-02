"""Train ConvResidualHyperNoise on mapper_real_export_v1 (CPU).

Writes artifacts/hypernoise_local_v1/{best,last}.pt, plots, summary.json.
This is a measurement harness, not a promotion path.
"""
from __future__ import annotations

import json, time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset
from safetensors.torch import load_file

from hypernoise_residual import ConvResidualHyperNoise


def main(epochs: int = 12, out_dir: str = "artifacts/hypernoise_local_v1") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    torch.manual_seed(42)
    train = load_file("artifacts/mapper_real_export_v1/train.safetensors")
    val = load_file("artifacts/mapper_real_export_v1/validation.safetensors")
    z_tr, t_tr, y_tr = train["initial_latent"], train["prompt_embedding"], train["optimized_latent"]
    z_va, t_va, y_va = val["initial_latent"], val["prompt_embedding"], val["optimized_latent"]
    identity = float(torch.mean((z_va - y_va) ** 2).item())
    model = ConvResidualHyperNoise().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(z_tr, t_tr, y_tr), batch_size=32, shuffle=True)
    history = []
    best = {"val_mse": identity, "epoch": -1}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for zb, tb, yb in loader:
            pred = model(zb, tb)
            residual = pred - zb
            loss = torch.mean((pred - yb) ** 2) + 1e-4 * torch.mean(residual ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * zb.shape[0]
            n += zb.shape[0]
        model.eval()
        with torch.no_grad():
            val_mse = float(torch.mean((model(z_va, t_va) - y_va) ** 2).item())
        history.append({"epoch": epoch, "train_loss": total / n, "val_mse": val_mse})
        ckpt = {"epoch": epoch, "model_state": model.state_dict(), "val_mse": val_mse, "identity_val_mse": identity}
        torch.save(ckpt, out / "last.pt")
        if val_mse < best["val_mse"]:
            best = {"val_mse": val_mse, "epoch": epoch}
            torch.save(ckpt, out / "best.pt")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot([h["epoch"] for h in history], [h["val_mse"] for h in history], marker="o", label="HyperNoise val MSE")
    ax.axhline(identity, color="gray", ls="--", label=f"identity {identity:.5f}")
    ax.axhline(0.041408, color="C1", ls=":", label="prior best MLP 0.04141")
    ax.set_xlabel("epoch"); ax.set_ylabel("val MSE"); ax.legend(fontsize=8)
    ax.set_title("HyperNoise residual (local) vs identity / prior MLP")
    fig.tight_layout(); fig.savefig(out / "val_mse_curve.png", dpi=140); plt.close(fig)
    summary = {
        "schema": "hypernoise-local-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "train_n": int(z_tr.shape[0]),
        "val_n": int(z_va.shape[0]),
        "epochs": epochs,
        "elapsed_sec": time.time() - t0,
        "identity_val_mse": identity,
        "prior_mlp_best_val_mse": 0.041408,
        "best_val_mse": best["val_mse"],
        "best_epoch": best["epoch"],
        "beats_identity": best["val_mse"] < identity,
        "beats_prior_mlp": best["val_mse"] < 0.041408,
        "promote_gate_mse_lt_0_03": best["val_mse"] < 0.03,
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in main().items() if k != "history"}, indent=2))
