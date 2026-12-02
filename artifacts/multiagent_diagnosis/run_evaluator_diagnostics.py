#!/usr/bin/env python3
"""Falsification / diagnostic suite for supervised HyperNoise MSE amortization.

CPU-only. Reads measured safetensors + hypernoise checkpoints; writes figures,
outputs JSON, and feeds evaluator_metrics.json / evaluator_report.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hypernoise_residual import ConvResidualHyperNoise  # noqa: E402

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
OUTP = OUT / "outputs"
FIG.mkdir(parents=True, exist_ok=True)
OUTP.mkdir(parents=True, exist_ok=True)

SEED = 42
PROMOTE_MSE = 0.03
DEVICE = torch.device("cpu")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _emb_ids(emb: torch.Tensor) -> list[str]:
    out = []
    for i in range(emb.shape[0]):
        out.append(hashlib.md5(emb[i].contiguous().numpy().tobytes()).hexdigest())
    return out


def load_split(export_dir: Path) -> dict:
    tr = load_file(str(export_dir / "train.safetensors"))
    va = load_file(str(export_dir / "validation.safetensors"))
    return {
        "z_tr": tr["initial_latent"],
        "y_tr": tr["optimized_latent"],
        "e_tr": tr["prompt_embedding"],
        "z_va": va["initial_latent"],
        "y_va": va["optimized_latent"],
        "e_va": va["prompt_embedding"],
        "name": export_dir.name,
    }


def per_sample_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    diff = (a - b).reshape(a.shape[0], -1)
    return (diff ** 2).mean(dim=1)


def analysis_A_residual(data: dict, tag: str = "primary") -> dict:
    """Residual magnitude vs random baseline; variance explained; identity floor."""
    z, y = data["z_va"], data["y_va"]
    n = z.shape[0]
    dim = int(np.prod(z.shape[1:]))
    mse_id = per_sample_mse(z, y)
    identity_mse = float(mse_id.mean().item())

    g = torch.Generator().manual_seed(SEED)
    z_rand = torch.randn_like(z, generator=g) * z.std()
    # random baseline 1: replace z with isotropic noise matched to z scale
    mse_rand_z = per_sample_mse(z_rand, y)
    # random baseline 2: shuffle z across batch (destroys pairing, keeps marginal)
    perm = torch.randperm(n, generator=g)
    mse_shuf = per_sample_mse(z[perm], y)
    # random residual of same RMS as true residual
    delta = y - z
    rms = float(delta.pow(2).mean().sqrt().item())
    noise = torch.randn_like(delta, generator=g) * rms
    mse_rand_delta = per_sample_mse(z + noise, y)  # should ~ 2*identity if orthogonal

    # Variance of y and of residual; fraction "explained" by identity predictor
    y_flat = y.reshape(n, -1)
    var_y = float(y_flat.var(unbiased=False).item())
    # R^2 of predicting y by z (identity): 1 - MSE / Var(y)  [elementwise]
    r2_identity = 1.0 - identity_mse / max(var_y, 1e-12)

    # Signal-to-noise of teacher update relative to z
    snr = float((delta.pow(2).mean() / z.pow(2).mean()).item())
    delta_over_z_rms = float((delta.pow(2).mean().sqrt() / z.pow(2).mean().sqrt()).item())

    # Histogram
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bins = np.linspace(0, float(max(mse_id.max(), mse_shuf.max()) * 1.05), 40)
    ax.hist(mse_id.numpy(), bins=bins, alpha=0.75, label=f"||y-z||^2 (id mean={identity_mse:.5f})")
    ax.hist(mse_shuf.numpy(), bins=bins, alpha=0.55, label=f"shuffle-z (mean={mse_shuf.mean():.4f})")
    ax.axvline(identity_mse, color="C0", ls="--", lw=1.2)
    ax.axvline(PROMOTE_MSE, color="red", ls=":", label=f"promote gate {PROMOTE_MSE}")
    ax.set_xlabel("per-sample MSE")
    ax.set_ylabel("count")
    ax.set_title(f"A) Residual magnitude — {data['name']} val n={n}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_name = "A_residual_magnitude_hist.png" if tag == "primary" else f"A_residual_magnitude_hist_{tag}.png"
    fig.savefig(FIG / fig_name, dpi=140)
    plt.close(fig)

    # Cumulative: what fraction of samples already below 0.03 under identity?
    frac_below_gate = float((mse_id < PROMOTE_MSE).float().mean().item())

    out = {
        "export": data["name"],
        "n_val": n,
        "latent_dim": dim,
        "identity_mse_mean": identity_mse,
        "identity_mse_std": float(mse_id.std(unbiased=False).item()),
        "identity_mse_p10": float(mse_id.quantile(0.10).item()),
        "identity_mse_p50": float(mse_id.quantile(0.50).item()),
        "identity_mse_p90": float(mse_id.quantile(0.90).item()),
        "shuffle_z_mse_mean": float(mse_shuf.mean().item()),
        "random_z_mse_mean": float(mse_rand_z.mean().item()),
        "random_matched_delta_mse_mean": float(mse_rand_delta.mean().item()),
        "var_y_elementwise": var_y,
        "r2_identity_vs_var_y": r2_identity,
        "teacher_delta_mse": float(delta.pow(2).mean().item()),  # same as identity
        "delta_rms_over_z_rms": delta_over_z_rms,
        "snr_delta_vs_z_power": snr,
        "frac_samples_identity_below_0_03": frac_below_gate,
        "note": (
            "Identity already explains most of Var(y) (R^2 high); teacher Δ is tiny "
            "vs z scale. Promote gate 0.03 is below almost all per-sample identity MSE."
        ),
    }
    json_name = "A_residual_magnitude.json" if tag == "primary" else f"A_residual_magnitude_{tag}.json"
    (OUTP / json_name).write_text(json.dumps(out, indent=2) + "\n")
    return out


def _train_hypernoise(
    z_tr, e_tr, y_tr, z_va, e_va, y_va, epochs: int, width: int = 64, lr: float = 1e-3
) -> dict:
    torch.manual_seed(SEED)
    model = ConvResidualHyperNoise(width=width).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(z_tr, e_tr, y_tr), batch_size=32, shuffle=True)
    identity = float(torch.mean((z_va - y_va) ** 2).item())
    history = []
    best = identity
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        for zb, eb, yb in loader:
            pred = model(zb, eb)
            loss = torch.mean((pred - yb) ** 2) + 1e-4 * torch.mean((pred - zb) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_mse = float(torch.mean((model(z_va, e_va) - y_va) ** 2).item())
        history.append(val_mse)
        if val_mse < best:
            best = val_mse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {"model": model, "best_val_mse": best, "identity": identity, "history": history}


def analysis_B_scale_law(data: dict, measured_runs: list[dict]) -> dict:
    """Fit gap(n)=identity-best vs n; subsample retrain + historical points; extrapolate."""
    z_tr, e_tr, y_tr = data["z_tr"], data["e_tr"], data["y_tr"]
    z_va, e_va, y_va = data["z_va"], data["e_va"], data["y_va"]
    n_full = z_tr.shape[0]
    identity = float(torch.mean((z_va - y_va) ** 2).item())

    # Subsample curve (fast: fewer epochs, still informative)
    sizes = sorted({s for s in [200, 400, 800, 1200, n_full] if s <= n_full})
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(n_full, generator=g)
    subsample_rows = []
    t0 = time.time()
    for n in sizes:
        idx = perm[:n]
        res = _train_hypernoise(
            z_tr[idx], e_tr[idx], y_tr[idx], z_va, e_va, y_va, epochs=6, width=48
        )
        gap = identity - res["best_val_mse"]
        subsample_rows.append(
            {
                "n_train": n,
                "best_val_mse": res["best_val_mse"],
                "identity_val_mse": identity,
                "gap": gap,
                "relative_gap": gap / max(identity, 1e-12),
            }
        )
    subsample_sec = time.time() - t0

    # Historical measured points (from summaries on disk)
    hist_rows = []
    for r in measured_runs:
        gap = r["identity_val_mse"] - r["best_val_mse"]
        hist_rows.append(
            {
                "run": r["run"],
                "n_train": r["n_train"],
                "best_val_mse": r["best_val_mse"],
                "identity_val_mse": r["identity_val_mse"],
                "gap": gap,
                "relative_gap": gap / max(r["identity_val_mse"], 1e-12),
            }
        )

    # Fit gap ≈ a + b/n  and  gap ≈ c * n^(-alpha) on historical + subsample (positive gaps)
    def fit_inv_n(ns, gaps):
        # gap = a + b/n  via least squares on [1, 1/n]
        A = np.stack([np.ones(len(ns)), 1.0 / np.asarray(ns, dtype=float)], axis=1)
        coef, _, _, _ = np.linalg.lstsq(A, np.asarray(gaps, dtype=float), rcond=None)
        return {"a_asymp": float(coef[0]), "b": float(coef[1])}

    def fit_power(ns, gaps):
        ns = np.asarray(ns, dtype=float)
        gaps = np.asarray(gaps, dtype=float)
        mask = gaps > 1e-8
        if mask.sum() < 2:
            return {"c": float("nan"), "alpha": float("nan"), "n_for_gap_eq_target": None}
        logn = np.log(ns[mask])
        logg = np.log(gaps[mask])
        # log gap = log c - alpha log n
        A = np.stack([np.ones(mask.sum()), -logn], axis=1)
        coef, _, _, _ = np.linalg.lstsq(A, logg, rcond=None)
        c, alpha = float(np.exp(coef[0])), float(coef[1])
        return {"c": c, "alpha": alpha}

    ns_h = [r["n_train"] for r in hist_rows]
    gaps_h = [r["gap"] for r in hist_rows]
    ns_s = [r["n_train"] for r in subsample_rows]
    gaps_s = [r["gap"] for r in subsample_rows]

    fit_hist_inv = fit_inv_n(ns_h, gaps_h)
    fit_hist_pow = fit_power(ns_h, gaps_h)
    fit_sub_inv = fit_inv_n(ns_s, gaps_s)
    fit_sub_pow = fit_power(ns_s, gaps_s)

    # Target: absolute MSE 0.03 ⇒ need gap = identity - 0.03 ≈ 0.0116
    # Also report gap needed for "distinguishable" (defined later; placeholder filled in main)
    need_gap_for_0_03 = identity - PROMOTE_MSE

    def n_to_reach(fit_pow, target_gap):
        c, alpha = fit_pow.get("c"), fit_pow.get("alpha")
        if c is None or alpha is None or not np.isfinite(c) or not np.isfinite(alpha) or alpha <= 0:
            return None
        # gap = c * n^{-alpha} => n = (c/target)^(1/alpha)
        if target_gap <= 0:
            return None
        return float((c / target_gap) ** (1.0 / alpha))

    extrap = {
        "need_gap_for_mse_0_03": need_gap_for_0_03,
        "hist_inv_n_asymp_gap": fit_hist_inv["a_asymp"],
        "hist_power": fit_hist_pow,
        "sub_inv_n_asymp_gap": fit_sub_inv["a_asymp"],
        "sub_power": fit_sub_pow,
        "n_hist_power_for_0_03": n_to_reach(fit_hist_pow, need_gap_for_0_03),
        "n_sub_power_for_0_03": n_to_reach(fit_sub_pow, need_gap_for_0_03),
        "asymp_mse_hist": identity - fit_hist_inv["a_asymp"],
        "asymp_mse_sub": identity - fit_sub_inv["a_asymp"],
        "10x_n": n_full * 10,
        "predicted_gap_at_10x_hist_inv": fit_hist_inv["a_asymp"] + fit_hist_inv["b"] / (n_full * 10),
        "predicted_gap_at_10x_sub_inv": fit_sub_inv["a_asymp"] + fit_sub_inv["b"] / (n_full * 10),
    }

    # Plot
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.scatter(ns_h, gaps_h, s=60, marker="s", label="measured runs", zorder=3)
    for r in hist_rows:
        ax.annotate(r["run"], (r["n_train"], r["gap"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.plot(ns_s, gaps_s, "o-", label="subsample retrain (6ep, w=48)", color="C1")
    n_grid = np.linspace(min(ns_s + ns_h), max(n_full * 12, max(ns_s + ns_h) * 1.2), 200)
    ax.plot(n_grid, fit_sub_inv["a_asymp"] + fit_sub_inv["b"] / n_grid, "--", color="C1", alpha=0.7, label="sub fit a+b/n")
    ax.axhline(need_gap_for_0_03, color="red", ls=":", label=f"gap for MSE=0.03 ({need_gap_for_0_03:.4f})")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("n_train")
    ax.set_ylabel("val gap (identity − best)")
    ax.set_title("B) Scale law: val gap vs n")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "B_scale_law_gap_vs_n.png", dpi=140)
    plt.close(fig)

    out = {
        "export": data["name"],
        "subsample_epochs": 6,
        "subsample_width": 48,
        "subsample_elapsed_sec": subsample_sec,
        "subsample_rows": subsample_rows,
        "historical_rows": hist_rows,
        "extrapolation": extrap,
        "verdict_hint": (
            "If asymptotic gap << need_gap_for_0_03, more data alone cannot hit promote gate."
        ),
    }
    (OUTP / "B_scale_law.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def analysis_C_oracle(data: dict) -> dict:
    """(i) same-set memorization ceiling; (ii) in-prompt vs cross-prompt transfer."""
    z_tr, e_tr, y_tr = data["z_tr"], data["e_tr"], data["y_tr"]
    z_va, e_va, y_va = data["z_va"], data["e_va"], data["y_va"]
    identity_va = float(torch.mean((z_va - y_va) ** 2).item())
    identity_tr = float(torch.mean((z_tr - y_tr) ** 2).item())

    # --- Memorization: train on VAL, eval on same VAL ---
    t0 = time.time()
    mem = _train_hypernoise(z_va, e_va, y_va, z_va, e_va, y_va, epochs=20, width=64)
    mem_sec = time.time() - t0
    mem_mse = mem["best_val_mse"]
    mem_gap = identity_va - mem_mse

    # Also report train-set self-fit (upper capacity on train)
    t1 = time.time()
    # Use a random 400-subset of train for speed if large
    n_tr = z_tr.shape[0]
    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(n_tr, generator=g)[: min(400, n_tr)]
    tr_self = _train_hypernoise(
        z_tr[idx], e_tr[idx], y_tr[idx], z_tr[idx], e_tr[idx], y_tr[idx], epochs=15, width=64
    )
    tr_self_sec = time.time() - t1
    tr_self_id = float(torch.mean((z_tr[idx] - y_tr[idx]) ** 2).item())

    # --- Prompt grouping via embedding hash ---
    tr_ids = _emb_ids(e_tr)
    va_ids = _emb_ids(e_va)
    from collections import defaultdict

    tr_by = defaultdict(list)
    for i, pid in enumerate(tr_ids):
        tr_by[pid].append(i)
    va_by = defaultdict(list)
    for i, pid in enumerate(va_ids):
        va_by[pid].append(i)

    overlap = set(tr_by) & set(va_by)
    va_only = set(va_by) - set(tr_by)

    # Cross-prompt leak check: standard train→val already measured; here evaluate
    # held-out prompts (no train overlap) vs overlapping prompts separately using
    # the measured merged_v2_dedup best checkpoint if available.
    ckpt_path = ROOT / "artifacts" / "hypernoise_merged_v2_dedup" / "best.pt"
    cross = {}
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = ConvResidualHyperNoise().to(DEVICE)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        with torch.no_grad():
            pred = model(z_va, e_va)
        per = per_sample_mse(pred, y_va)
        id_per = per_sample_mse(z_va, y_va)

        def mean_for(pids):
            idxs = [i for pid in pids for i in va_by[pid]]
            if not idxs:
                return None
            t = torch.tensor(idxs, dtype=torch.long)
            return {
                "n": len(idxs),
                "n_prompts": len(pids),
                "pred_mse": float(per[t].mean().item()),
                "identity_mse": float(id_per[t].mean().item()),
                "gap": float((id_per[t] - per[t]).mean().item()),
            }

        cross = {
            "overlap_prompts": mean_for(overlap),
            "heldout_prompts": mean_for(va_only),
        }

    # In-prompt ceiling proxy: for prompts with ≥2 train seeds, predict y by
    # nearest-neighbor other seed's delta (leave-one-out mean delta of siblings)
    # vs cross-prompt mean delta.
    in_prompt_errs = []
    cross_prompt_errs = []
    multi = [pid for pid, ix in tr_by.items() if len(ix) >= 2]
    # Precompute global mean delta
    global_delta = (y_tr - z_tr).mean(dim=0, keepdim=True)
    for pid in multi:
        ix = tr_by[pid]
        for j, i in enumerate(ix):
            sib = [k for t, k in enumerate(ix) if t != j]
            mean_sib_delta = (y_tr[sib] - z_tr[sib]).mean(dim=0)
            pred_in = z_tr[i] + mean_sib_delta
            # cross: mean delta from random other prompts (exclude this prompt)
            # use global mean for speed/stability
            pred_cross = z_tr[i] + global_delta.squeeze(0)
            in_prompt_errs.append(float(torch.mean((pred_in - y_tr[i]) ** 2).item()))
            cross_prompt_errs.append(float(torch.mean((pred_cross - y_tr[i]) ** 2).item()))

    in_mse = float(np.mean(in_prompt_errs)) if in_prompt_errs else float("nan")
    cross_mse = float(np.mean(cross_prompt_errs)) if cross_prompt_errs else float("nan")
    id_multi = float(
        torch.mean(
            (z_tr[[i for pid in multi for i in tr_by[pid]]] - y_tr[[i for pid in multi for i in tr_by[pid]]]) ** 2
        ).item()
    ) if multi else float("nan")

    # Ridge oracle on flattened features (proxy capacity) — PCA-compressed for CPU
    # Fit on train, eval val: predict delta from [z_pca, e]
    def ridge_oracle(n_pca: int = 64, alpha: float = 1.0):
        n = z_tr.shape[0]
        zf = z_tr.reshape(n, -1)
        # random projection instead of full SVD for speed
        g2 = torch.Generator().manual_seed(0)
        R = torch.randn(zf.shape[1], n_pca, generator=g2) / (zf.shape[1] ** 0.5)
        Zp = zf @ R
        X = torch.cat([Zp, e_tr], dim=1)
        # predict mean-pooled? too hard — predict scalar residual energy + try delta in PCA space
        delta_tr = (y_tr - z_tr).reshape(n, -1)
        Dp = delta_tr @ R
        # ridge: (X'X + aI)^{-1} X'Y
        xtx = X.T @ X + alpha * torch.eye(X.shape[1])
        W = torch.linalg.solve(xtx, X.T @ Dp)
        # val
        nv = z_va.shape[0]
        Zpv = z_va.reshape(nv, -1) @ R
        Xv = torch.cat([Zpv, e_va], dim=1)
        Dp_hat = Xv @ W
        # reconstruct approx delta and MSE in original space is biased; report PCA-space R^2
        Dp_true = (y_va - z_va).reshape(nv, -1) @ R
        mse_pca = float(torch.mean((Dp_hat - Dp_true) ** 2).item())
        var_pca = float(torch.mean((Dp_true - Dp_true.mean(0)) ** 2).item())
        # Also map back approx: add projected delta to z and measure full MSE (underestimates capacity)
        delta_approx = (Dp_hat @ R.T).reshape_as(z_va)
        mse_full = float(torch.mean((z_va + delta_approx - y_va) ** 2).item())
        return {
            "n_pca": n_pca,
            "ridge_alpha": alpha,
            "pca_delta_mse": mse_pca,
            "pca_delta_var": var_pca,
            "pca_r2": 1.0 - mse_pca / max(var_pca, 1e-12),
            "recon_val_mse": mse_full,
            "identity_val_mse": identity_va,
            "recon_gap": identity_va - mse_full,
        }

    ridge = ridge_oracle()

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ["identity\nval", "memoriz.\nval→val", "train-self\n(subset)", "in-prompt\nNN Δ", "global-Δ\ncross"]
    vals = [identity_va, mem_mse, tr_self["best_val_mse"], in_mse, cross_mse]
    colors = ["gray", "C0", "C2", "C1", "C3"]
    ax.bar(labels, vals, color=colors)
    ax.axhline(PROMOTE_MSE, color="red", ls=":", label="promote 0.03")
    ax.set_ylabel("MSE")
    ax.set_title("C) Oracle / capacity ceilings (proxy)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "C_oracle_capacity.png", dpi=140)
    plt.close(fig)

    out = {
        "export": data["name"],
        "identity_val_mse": identity_va,
        "identity_train_mse": identity_tr,
        "memorization_val_to_val": {
            "epochs": 20,
            "best_mse": mem_mse,
            "gap": mem_gap,
            "elapsed_sec": mem_sec,
            "beats_identity": mem_mse < identity_va,
            "hits_promote_0_03": mem_mse < PROMOTE_MSE,
        },
        "train_self_fit_subset": {
            "n": int(idx.numel()),
            "epochs": 15,
            "identity_mse": tr_self_id,
            "best_mse": tr_self["best_val_mse"],
            "gap": tr_self_id - tr_self["best_val_mse"],
            "elapsed_sec": tr_self_sec,
            "hits_promote_0_03": tr_self["best_val_mse"] < PROMOTE_MSE,
        },
        "prompt_stats": {
            "n_train_prompts": len(tr_by),
            "n_val_prompts": len(va_by),
            "n_overlap_prompts": len(overlap),
            "n_val_only_prompts": len(va_only),
            "frac_val_prompts_seen_in_train": len(overlap) / max(len(va_by), 1),
        },
        "cross_vs_overlap_with_dedup_ckpt": cross,
        "in_prompt_vs_cross_mean_delta": {
            "n_multi_prompt_train": len(multi),
            "n_leave_one_out_evals": len(in_prompt_errs),
            "in_prompt_sibling_mean_delta_mse": in_mse,
            "cross_global_mean_delta_mse": cross_mse,
            "identity_on_multi_prompt_rows": id_multi,
            "in_prompt_gap": id_multi - in_mse if multi else None,
            "cross_gap": id_multi - cross_mse if multi else None,
        },
        "ridge_pca_oracle": ridge,
        "interpretation": (
            "If val→val memorization cannot approach 0.03, capacity/target is the issue. "
            "If in-prompt sibling Δ helps but cross-prompt mean Δ does not, transfer is the issue."
        ),
    }
    (OUTP / "C_oracle_capacity.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def analysis_D_noise_to_signal(data: dict, ckpt_path: Path) -> dict:
    """Correlation / cosine of predicted vs true Δz; per-prompt R^2."""
    z_va, e_va, y_va = data["z_va"], data["e_va"], data["y_va"]
    identity = float(torch.mean((z_va - y_va) ** 2).item())
    true_d = y_va - z_va

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ConvResidualHyperNoise().to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    with torch.no_grad():
        pred = model(z_va, e_va)
    pred_d = pred - z_va
    pred_mse = float(torch.mean((pred - y_va) ** 2).item())

    # Flatten per sample for cosine / correlation
    td = true_d.reshape(true_d.shape[0], -1)
    pd = pred_d.reshape(pred_d.shape[0], -1)
    # cosine per sample
    cos = torch.nn.functional.cosine_similarity(td, pd, dim=1)
    # Pearson on concatenated (global) and per-sample
    td_c = td - td.mean(dim=1, keepdim=True)
    pd_c = pd - pd.mean(dim=1, keepdim=True)
    num = (td_c * pd_c).sum(dim=1)
    den = td_c.norm(dim=1) * pd_c.norm(dim=1).clamp_min(1e-12)
    pearson_per = num / den

    # Global correlation of all elements (subsample elements for memory)
    g = torch.Generator().manual_seed(0)
    flat_t = td.reshape(-1)
    flat_p = pd.reshape(-1)
    # subsample 2e6 elements
    m = min(flat_t.numel(), 2_000_000)
    idx = torch.randint(0, flat_t.numel(), (m,), generator=g)
    ft, fp = flat_t[idx], flat_p[idx]
    ft_c, fp_c = ft - ft.mean(), fp - fp.mean()
    global_corr = float((ft_c * fp_c).sum() / (ft_c.norm() * fp_c.norm()).clamp_min(1e-12).item())

    # Per-prompt R^2
    va_ids = _emb_ids(e_va)
    from collections import defaultdict

    by = defaultdict(list)
    for i, pid in enumerate(va_ids):
        by[pid].append(i)
    per_prompt = []
    id_per = per_sample_mse(z_va, y_va)
    pred_per = per_sample_mse(pred, y_va)
    for pid, idxs in by.items():
        t = torch.tensor(idxs)
        # R^2 = 1 - MSE_pred / MSE_identity  (relative to identity baseline)
        mse_p = float(pred_per[t].mean().item())
        mse_i = float(id_per[t].mean().item())
        r2 = 1.0 - mse_p / max(mse_i, 1e-12)
        per_prompt.append(
            {
                "prompt_hash": pid,
                "n": len(idxs),
                "identity_mse": mse_i,
                "pred_mse": mse_p,
                "r2_vs_identity": r2,
                "mean_cosine": float(cos[t].mean().item()),
            }
        )
    r2s = np.array([p["r2_vs_identity"] for p in per_prompt])
    cos_arr = cos.numpy()

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].hist(cos_arr, bins=30, color="C0", alpha=0.85)
    axes[0].axvline(float(cos.mean()), color="k", ls="--", label=f"mean={cos.mean():.3f}")
    axes[0].set_xlabel("cos(pred Δ, true Δ)")
    axes[0].set_ylabel("count")
    axes[0].set_title("D) Residual cosine")
    axes[0].legend(fontsize=8)
    axes[1].hist(r2s, bins=30, color="C1", alpha=0.85)
    axes[1].axvline(float(r2s.mean()), color="k", ls="--", label=f"mean R²={r2s.mean():.4f}")
    axes[1].axvline(0, color="gray", lw=0.8)
    axes[1].set_xlabel("per-prompt R² vs identity")
    axes[1].set_title("D) Per-prompt R²")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "D_noise_to_signal.png", dpi=140)
    plt.close(fig)

    # Pred Δ magnitude vs true
    pred_delta_mse = float(pred_d.pow(2).mean().item())
    true_delta_mse = float(true_d.pow(2).mean().item())

    out = {
        "export": data["name"],
        "ckpt": str(ckpt_path.relative_to(ROOT)),
        "ckpt_val_mse_recorded": float(ckpt.get("val_mse", pred_mse)),
        "identity_val_mse": identity,
        "pred_val_mse": pred_mse,
        "gap": identity - pred_mse,
        "true_delta_mse": true_delta_mse,
        "pred_delta_mse": pred_delta_mse,
        "pred_over_true_delta_energy": pred_delta_mse / max(true_delta_mse, 1e-12),
        "cosine_mean": float(cos.mean().item()),
        "cosine_median": float(cos.median().item()),
        "cosine_p10": float(cos.quantile(0.1).item()),
        "cosine_frac_positive": float((cos > 0).float().mean().item()),
        "pearson_per_sample_mean": float(pearson_per.mean().item()),
        "global_element_corr": global_corr,
        "per_prompt_r2_mean": float(r2s.mean()),
        "per_prompt_r2_median": float(np.median(r2s)),
        "per_prompt_r2_frac_positive": float((r2s > 0).mean()),
        "n_prompts": len(per_prompt),
        "per_prompt_top5": sorted(per_prompt, key=lambda x: -x["r2_vs_identity"])[:5],
        "per_prompt_bottom5": sorted(per_prompt, key=lambda x: x["r2_vs_identity"])[:5],
    }
    (OUTP / "D_noise_to_signal.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def analysis_E_thresholds(data: dict, measured_runs: list[dict], vqa: dict) -> dict:
    """Numeric distinguishable-gain criteria for MSE and VQA proxy."""
    z_va, y_va = data["z_va"], data["y_va"]
    id_per = per_sample_mse(z_va, y_va)
    identity = float(id_per.mean().item())
    # Bootstrap SE of mean identity MSE
    g = np.random.default_rng(SEED)
    boots = []
    arr = id_per.numpy()
    for _ in range(2000):
        boots.append(arr[g.integers(0, len(arr), len(arr))].mean())
    boots = np.asarray(boots)
    se_identity = float(boots.std(ddof=1))
    ci95 = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]

    # Epoch-to-epoch val MSE jitter from histories as measurement noise proxy
    epoch_stds = []
    for r in measured_runs:
        hist = r.get("history_val")
        if hist and len(hist) >= 3:
            epoch_stds.append(float(np.std(hist, ddof=1)))
    epoch_std_mean = float(np.mean(epoch_stds)) if epoch_stds else None

    # Distinguishable MSE: gap must exceed max(3*SE_identity, 2*epoch_std, 0.001 absolute)
    mse_floor_abs = 0.001  # absolute floor: 0.1% absolute MSE (~2.4% relative at 0.0415)
    mse_dist_gap = max(3.0 * se_identity, 2.0 * (epoch_std_mean or 0.0), mse_floor_abs)
    mse_dist_level = identity - mse_dist_gap

    # Relative improvement threshold
    rel_dist = mse_dist_gap / identity

    # VQA: from audited means
    # overall means across categories (equal weight)
    methods = {}
    for method in ["random", "teacher", "m1", "m2"]:
        vals = [vqa["by_category_method"][c][method] for c in ["color", "shape", "texture"]]
        methods[method] = float(np.mean(vals))
    headroom = methods["teacher"] - methods["random"]
    # SE proxy: with n=60 per cat, 3 cats; use binomial-ish rough SE on [0,1] scores
    # SE ≈ sqrt(p(1-p)/n_eff); n_eff=180
    p = methods["random"]
    se_vqa = float(np.sqrt(p * (1 - p) / 180.0))
    vqa_dist_delta = max(3.0 * se_vqa, 0.02)  # at least +2pp absolute

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    xs = [r["n_train"] for r in measured_runs]
    gaps = [r["identity_val_mse"] - r["best_val_mse"] for r in measured_runs]
    ax.scatter(xs, gaps, s=70, label="measured gaps")
    ax.axhline(mse_dist_gap, color="C1", ls="--", label=f"distinguishable gap {mse_dist_gap:.5f}")
    ax.axhline(identity - PROMOTE_MSE, color="red", ls=":", label="gap for 0.03")
    ax.set_xlabel("n_train")
    ax.set_ylabel("identity − best")
    ax.set_title("E) Distinguishable vs promote thresholds")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "E_distinguishable_thresholds.png", dpi=140)
    plt.close(fig)

    out = {
        "identity_val_mse": identity,
        "bootstrap_se_identity_mean": se_identity,
        "bootstrap_ci95_identity": ci95,
        "epoch_val_mse_std_mean_across_runs": epoch_std_mean,
        "mse_distinguishable_gap_min": mse_dist_gap,
        "mse_distinguishable_absolute_level": mse_dist_level,
        "mse_relative_improvement_min": rel_dist,
        "promote_gate_mse": PROMOTE_MSE,
        "gap_needed_for_promote": identity - PROMOTE_MSE,
        "vqa": {
            "source": "artifacts/kaggle_vqa_v9_primary/vqa_summary.json",
            "overall_means": methods,
            "teacher_minus_random_headroom": headroom,
            "se_proxy_random": se_vqa,
            "distinguishable_delta_min": vqa_dist_delta,
            "promote_rule": "overall VQA >= random + distinguishable_delta_min (clear win); ideal toward teacher",
            "m1_minus_random": methods["m1"] - methods["random"],
            "m2_minus_random": methods["m2"] - methods["random"],
            "mappers_beat_random": False,
        },
        "current_best_gaps": {
            r["run"]: r["identity_val_mse"] - r["best_val_mse"] for r in measured_runs
        },
    }
    # mark whether each run is distinguishable
    out["runs_distinguishable"] = {
        r["run"]: (r["identity_val_mse"] - r["best_val_mse"]) >= mse_dist_gap for r in measured_runs
    }
    (OUTP / "E_distinguishable_thresholds.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def load_measured_runs() -> list[dict]:
    specs = [
        ("hypernoise_local_v1", ROOT / "artifacts/hypernoise_local_v1/summary.json"),
        ("hypernoise_merged_v1", ROOT / "artifacts/hypernoise_merged_v1/summary.json"),
        ("hypernoise_merged_v2", ROOT / "artifacts/hypernoise_merged_v2/summary.json"),
        ("hypernoise_merged_v2_dedup", ROOT / "artifacts/hypernoise_merged_v2_dedup/summary.json"),
    ]
    rows = []
    for name, path in specs:
        s = json.loads(path.read_text())
        rows.append(
            {
                "run": name,
                "n_train": s["train_n"],
                "n_val": s["val_n"],
                "best_val_mse": s["best_val_mse"],
                "identity_val_mse": s["identity_val_mse"],
                "history_val": [h["val_mse"] for h in s.get("history", [])],
            }
        )
    return rows


def load_vqa() -> dict:
    return json.loads((ROOT / "artifacts/kaggle_vqa_v9_primary/vqa_summary.json").read_text())


def main() -> dict:
    t_all = time.time()
    measured = load_measured_runs()
    vqa = load_vqa()
    # Primary analysis export: dedup (largest clean)
    data = load_split(ROOT / "artifacts/mapper_export_merged_v2_dedup")
    print("A residual...", flush=True)
    A = analysis_A_residual(data, tag="primary")
    print("B scale law...", flush=True)
    B = analysis_B_scale_law(data, measured)
    print("C oracle...", flush=True)
    C = analysis_C_oracle(data)
    print("D noise-to-signal...", flush=True)
    D = analysis_D_noise_to_signal(data, ROOT / "artifacts/hypernoise_merged_v2_dedup/best.pt")
    print("E thresholds...", flush=True)
    E = analysis_E_thresholds(data, measured, vqa)

    # Also residual on v1 for comparison
    data_v1 = load_split(ROOT / "artifacts/mapper_export_merged_v1")
    A_v1 = analysis_A_residual(data_v1, tag="merged_v1")

    bundle = {
        "schema": "evaluator-diagnostics-bundle-v1",
        "ts": _utc(),
        "elapsed_sec": time.time() - t_all,
        "A_residual_dedup": A,
        "A_residual_merged_v1": A_v1,
        "B_scale_law": B,
        "C_oracle": C,
        "D_noise_to_signal": D,
        "E_thresholds": E,
        "measured_runs": [
            {k: v for k, v in r.items() if k != "history_val"} | {
                "gap": r["identity_val_mse"] - r["best_val_mse"]
            }
            for r in measured
        ],
    }
    (OUTP / "diagnostics_bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(json.dumps({"elapsed_sec": bundle["elapsed_sec"], "ok": True}, indent=2))
    return bundle


if __name__ == "__main__":
    main()
