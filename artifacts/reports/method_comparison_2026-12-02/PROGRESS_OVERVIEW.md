# Research progress overview — binding selection (2026-12-02)

**Durable goal status:** Equal-cat Disentangled BLIP-VQA **> 0.6135 still unmet** (Kaggle GPU 0.00h until 2026-12-05).  
Everything below is a **local binding probe** (CLIP noun-min / BLIP slot-product) plus Read notes — **not** the official 180 Equal-cat protocol.

## Why this report exists

Prior mapper work (M1/M2) looked like progress on MSE/IR but **failed** Equal-cat. This campaign makes progress **visible** by:

1. Showing the **same prompt** under **four selection methods** side-by-side.
2. Covering **train** CompBench prompts and **eval/gate** prompts.
3. Plotting metric gains with **inspectable images**.
4. Separating **metric wins** from **Read-validated** visual wins.

## Methods compared (same N-seed pool)

| Method | Rule | Binding role |
|--------|------|--------------|
| identity | seed k=0 | baseline random |
| CLIP-full BoN | argmax CLIP(img, full prompt) | aesthetics / prompt match; inconsistent on attributes |
| noun-min BoN | argmax min_i CLIP(img, slot_i) | lifts weakest attribute |
| BLIP-rr BoN | noun-min shortlist → argmax BLIP yes-product | strongest local binding probe |

## Headline numbers (measured)

| Evidence pack | n | Metric | Result |
|---------------|--:|--------|--------|
| **Fresh same-pool train+eval** | **9** | BLIP-rr mean Δ vs identity | **+0.432**, **8/9↑** |
| Fresh train subset | 6 | mean Δ | **+0.465** |
| Fresh eval subset | 3 | mean Δ | **+0.364** |
| Noun-min CLIP gate merge | 15 | mean Δ noun-min vs id | **+0.032**, 15/15↑ |
| Local BLIP on noun-min picks | 5 | mean Δ BLIP product | **+0.308**, 5/5↑ |
| BLIP-rr core clear feats | 4 | mean Δ BLIP product | **+0.523**, 4/4↑ |
| BLIP-rr full Phase-A gate | 15 | mean Δ BLIP product | **+0.362**, 14/15↑ |

Teacher Equal-cat reference ≈ **0.7427**; random baseline **0.6135**; audited M1/M2 **0.5890 / 0.5881**.

### Fresh per-prompt (same pool; N=8–12)

| Prompt | Split | id → BLIP-rr | Δ | Read note |
|--------|-------|-------------:|--:|-----------|
| green bench + red car | train | 0.073 → 0.945 | **+0.872** | identity fuses bench/car; BLIP-rr separates green bench + red cars |
| brown dog + blue horse | train | 0.007 → 0.833 | **+0.826** | identity fails colors; BLIP-rr brown dog + blue horse |
| diamond tiara + round bracelet | train | 0.546 → 0.869 | +0.323 | metric↑ |
| pentagonal sign + pyramidal trophy | train | 0.569 → 0.937 | +0.368 | metric↑ |
| rubber gloves + fluffy teddy | train | 0.786 → 0.786 | +0.000 | identity already strong; CLIP-full/noun-min *hurt* |
| metallic car + wooden desk | train | 0.334 → 0.736 | +0.403 | CLIP-full/noun-min collapse; BLIP-rr recovers |
| brown bird + blue bear | eval | ~0 → 0.251 | +0.251 | N=8 weaker than N=32 archive (0.868); still lifts blue on bear |
| leather wallet + glass window | eval | 0.341 → 0.744 | +0.403 | matches prior wallet clear feat direction |
| round cookie + square tin | eval | 0.423 → 0.862 | +0.439 | clear square tin |

## Clear visual feats (Read + archive)

| Prompt | Split | Identity failure | What improved |
|--------|-------|------------------|---------------|
| brown bird + blue bear | eval | two brown bears, no bird | Archive BLIP-rr N=32: blue-bodied bear + brown birds (product **0.868**) |
| leather wallet + glass window | eval | two wallets | BLIP-rr wallet + glass (**0.775**; watch ID-window gaming) |
| round cookie + square tin | eval | weak square tin | BLIP-rr clear square tin (**0.862**) |
| pyramidal mountain + conical volcano | eval | twin pyramids | BLIP-rr more conical volcano (**0.655**) |
| green bench + red car | train | fused bench-car | BLIP-rr distinct objects (**0.945**) |
| brown dog + blue horse | train | wrong/missing colors | BLIP-rr brown dog + blue horse (**0.833**) |

Fail-closed: `shape_val:96` elephant/cricket — metric↑ without readable cricket.

## Where to look (artifacts)

| Artifact | Path |
|----------|------|
| This pack | `artifacts/reports/method_comparison_2026-12-02/` |
| Full REPORT (tables + embedded grids) | `REPORT.md` |
| Fresh multi-method grids | `samples/*_methods_grid.png` |
| Eval archive grids | `samples_eval_archive/*_archive_grid.png` |
| Plots | `figures/*.png` (method bars, Δ, train vs eval, gate15) |
| Gate-15 merge | `../blip_rerank_merged_2026-12-02/` |
| Clear-feat gallery | `../clear_feat_gallery_2026-12-02/` |
| Enhancement campaign | `../enhancement_campaign_results_2026-12-02.md` |

## Settled negatives (do not re-promote)

- Latent-MSE / HyperNoise→z\* / bottleneck-MLP / M2 prior-mean ≈ identity on Equal-cat.
- ImageReward-only TTO as CompBench binding path.
- CLIP-full / IR BoN as sole binding selector (hurts on gloves_teddy / car_desk).

## Path to the durable goal

1. Kaggle GPU returns (**2026-12-05**) → push Phase-A joint 50-pt ReNO gate.
2. Multi-seed noun-min / BLIP-slot rerank on required nouns (`gate_post_joint_rerank`).
3. Read bird / tin / volcano / wallet.
4. Official Equal-cat 180 Disentangled BLIP-VQA — only then claim **> 0.6135**.

### Extra hard train (N=8, 2026-12-02 evening)

| Prompt | id → BLIP-rr | Δ |
|--------|-------------:|--:|
| purple cat + green apple | 0.625 → 0.669 | +0.044 |
| oval egg + rectangular pillow | 0.553 → 0.589 | +0.036 |
| marble statue + fabric sofa | 0.919 → 0.930 | +0.011 |

Identity already moderately strong; small lifts. Fresh pack now **n=12**, overall mean Δ **+0.331**, **11/12↑**.
