# Colab Pro vs Kaggle (normal) — compute / quota

Date: 2026-12-01. Sources: Kaggle blog “Level Up Your Compute… with Colab Pro” (2025-06-03 / product announcements).

## Short answer
**Yes — Colab Pro can extend Kaggle GPU quota**, but only if you **link** the Colab Pro subscription to Kaggle. It does **not** automatically share Colab compute units as Kaggle hours without linking.

## What you get

| Option | Where hours run | Typical GPU pool | Quota effect on the *other* platform |
|---|---|---|---|
| Free / normal Kaggle | Kaggle sessions | T4 / P100 (Kaggle hardware) | Baseline ~30 GPU-h/week (platform can vary) |
| Colab Pro (standalone) | Colab only | Higher chance of better GPUs (incl. A100 when available); billed in Colab compute units | **No** automatic Kaggle bonus until linked |
| Colab Pro **linked** to Kaggle | Extra hours still run on **Kaggle** hardware | Same Kaggle GPUs | **+15 GPU-h/week** on Kaggle; does **not** spend Colab CUs |
| Colab Pro+ **linked** | Same | Same Kaggle GPUs | **+30 GPU-h/week** on Kaggle |

## How to claim the Kaggle bonus
1. Active Colab Pro or Pro+ on the Google account.
2. Open a Kaggle notebook editor → **File → Link to Colab** (or Accelerator nudges).
3. Accept permissions. Check Kaggle Settings / profile quota for the bump.
4. If stuck at 30h after linking: unlink Colab in Kaggle Settings, revoke Kaggle access in Google Account permissions, re-link from the editor (common fix in product feedback).

## Project relevance (this workspace)
- Kaggle primary/secondary were **0.00h** remaining as of the 2026-12-01 plan; refresh noted **2026-12-05**.
- Phase A (~0.5–1 GPU-h joint 50-pt gate) fits either linked-Kaggle bonus or Colab Pro alone.
- Full Phase B (~30–45 GPU-h for 1,440 pairs) needs Pro+ on Colab **or** multiple Kaggle weeks / dual accounts — Pro alone is tight for 1,440.
- Prefer Phase A noun-binding gate before buying Pro+.

## Honesty fence
Quota APIs from this environment returned **401 Unauthorized** for `GetAcceleratorQuotaStatistics` at write time; treat live remaining hours as needing a browser/Settings check after linking.
