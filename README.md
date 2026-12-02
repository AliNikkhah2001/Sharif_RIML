# Learning fast initial noise for SD-Turbo

Prompt-conditioned mappers that try to replace ReNO’s per-image noise optimization on frozen SD-Turbo. The question is whether a learned map from random initial noise \(z\) and a prompt to the teacher’s optimized noise \(z^\star\) keeps T2I-CompBench attribute binding while dropping the teacher’s iteration cost.

**Result so far.** The four-reward teacher beats random initial noise. The trained mappers do not. On the audited held-out equal-category Disentangled BLIP-VQA score, random is **0.6135**, the teacher is **0.7427**, M1 is **0.5890**, and M2 is **0.5881**. That gate is still open.

Scores are compatibility-adapted CompBench Disentangled BLIP-VQA (60 images per category per method, 720 records). Official numerical equivalence of the evaluator build is unverified. M3 is omitted: its generations soft-failed. Recovery percent is withheld because no teacher-gain gate was predeclared. Source: `artifacts/kaggle_vqa_v9_primary/vqa_summary.json` (2026-11-29).

## Latest improvement research (continue from here)

**BLIP slot-product Best-of-N rerank on all 15 Phase-A gate prompts** (resumed after a mid-run kill; local Disentangled BLIP product after CLIP shortlist). Full write-up: [`artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md`](artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md) · `summary.json` beside it.

| | |
|--|--:|
| Prompts scored | **15 / 15** |
| Fraction with Δ &gt; 0 | **14 / 15** (0.93) |
| Mean Δ BLIP product | **+0.362** |
| Core-4 mean Δ (bird / tin / volcano / wallet) | **+0.523** |

Largest gains: bird/bear (`color_val:136`) **+0.868**, elephant/cricket (`shape_val:96`) **+0.779**, plastic container / glass jar (`texture_val:30`) **+0.650**. Only leaf/butterfly (`color_val:193`) dropped slightly (**−0.012**); identity was already strong.

| prompt_id | Identity product | BLIP-rerank product | Δ |
|-----------|-----------------:|--------------------:|--:|
| color_val:136 (bird/bear) | 0.000 | 0.868 | **+0.868** |
| shape_val:96 (elephant/cricket) | 0.162 | 0.941 | **+0.779** |
| texture_val:30 (container/jar) | 0.032 | 0.682 | **+0.650** |
| texture_val:72 (tire/bottle) | 0.392 | 0.975 | +0.583 |
| shape_val:83 (square tin) | 0.423 | 0.862 | +0.439 |
| texture_val:15 (wallet/window) | 0.341 | 0.775 | +0.434 |
| texture_val:132 (tire/rug) | 0.567 | 0.939 | +0.372 |
| shape_val:181 (volcano) | 0.302 | 0.655 | +0.353 |
| color_val:134 (book/vase) | 0.381 | 0.733 | +0.353 |
| shape_val:297 (elephant/mouse) | 0.207 | 0.491 | +0.284 |
| color_val:281 (stoplights) | 0.801 | 0.983 | +0.182 |
| shape_val:91 | 0.894 | 0.981 | +0.086 |
| color_val:12 | 0.833 | 0.894 | +0.061 |
| texture_val:207 | 0.953 | 0.955 | +0.002 |
| color_val:193 (leaf/butterfly) | 0.958 | 0.946 | −0.012 |

**Honesty fence (do not over-claim):** this is **not** sealed Equal-cat BLIP-VQA and does **not** clear **0.6135**. It is a 15-prompt gate diagnostic. Elephant/cricket’s large Δ is partly **metric-only** (readable cricket may still fail Read). Clear visual feats called out in the report include bird/bear, book/vase, tin, wallet, volcano, tire/rug, jar. GPU remaining was still **0.00 h** until **2026-12-05** when this landed — next measurable Equal-cat path remains Dec-5 joint 50-pt ReNO gate → noun Read → `kaggle_equal_cat_180`.

Related prior improvement screens (also not Equal-cat): noun-min CLIP BoN [`artifacts/reports/enhancement_campaign_2026-12-02/REPORT.md`](artifacts/reports/enhancement_campaign_2026-12-02/REPORT.md); IR-vs-binding [`artifacts/reports/ir_vs_binding_findings_2026-12-01.md`](artifacts/reports/ir_vs_binding_findings_2026-12-01.md).

## For AI agents — read history here first

Do **not** restart the research from scratch. Read in this order, then continue from the open Dec-5 gate:

| Order | Path | What it gives you |
|------:|------|-------------------|
| 1 | [`.cursor/skills/riml-continue/SKILL.md`](.cursor/skills/riml-continue/SKILL.md) | Resume skill: goal, falsified paths, Phase A→D, fail-closed rules |
| 2 | This README § **Latest improvement research** (above) | BLIP-rerank 15/15 gate results — continue from here |
| 3 | [`artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md`](artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md) | Full per-prompt BLIP-rerank table |
| 4 | [`research/notes/agent-handoff/HANDOFF.md`](research/notes/agent-handoff/HANDOFF.md) | Current blockers, next commands, what not to do |
| 5 | [`research/notes/agent-handoff/CONVERSATION_COMPACT.md`](research/notes/agent-handoff/CONVERSATION_COMPACT.md) | Compacted multi-chat timeline (Nov 19 → Dec 2) |
| 6 | [`artifacts/agent_handoff_state.json`](artifacts/agent_handoff_state.json) | Machine-readable goal / quota / kernel snapshot |
| 7 | Held-out tables / samples below | Audited vqav9 baseline (mappers still below random) |
| 8 | [`AGENTS.md`](AGENTS.md) | Durable user preferences |
| 9 | [`research/notes/durable-results-log-2026-12-01.md`](research/notes/durable-results-log-2026-12-01.md) | Running measured log (long) |
| 10 | [`notebooks/kaggle_short_reno_gate/README.md`](notebooks/kaggle_short_reno_gate/README.md) | Dec-5 Phase A joint ReNO runbook |
| 11 | [`artifacts/gate_dec5_acceptance_checklist.md`](artifacts/gate_dec5_acceptance_checklist.md) | Noun-Read acceptance (bird / tin / volcano) |

Full Cursor transcripts (optional deep dive) live on the author’s machine under agent-transcripts; cite [Research project setup](a88bb9c7-bd26-4af1-abef-5f2da467f648), [Model validation research](9719a601-8bd4-4233-aaa9-866705f664b8), [Project location and README](5419112c-0143-4431-b60c-e17029c897dc). Skill reference: [`.cursor/skills/riml-continue/reference.md`](.cursor/skills/riml-continue/reference.md).

**Open goal:** sealed Equal-cat BLIP-VQA &gt; **0.6135** with Read-validated binding samples. BLIP-rerank BoN on 15 gate prompts is a positive diagnostic only. Phase A joint ReNO kernel is staged, not pushed, while Kaggle GPU remaining is **0.00 h** until **2026-12-05**.

## Where it lives

| | |
|---|---|
| Local checkout | `/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro` |
| Git branch | `main` |
| Online git repo | [github.com/AliNikkhah2001/Sharif_RIML](https://github.com/AliNikkhah2001/Sharif_RIML) |
| Agent handoff | [`research/notes/agent-handoff/`](research/notes/agent-handoff/) · skill [`.cursor/skills/riml-continue/`](.cursor/skills/riml-continue/) |

`origin` is `https://github.com/AliNikkhah2001/Sharif_RIML.git`.

## What is / is not on GitHub

**On GitHub:** research code, notebooks, configs, tests, LaTeX + measured figures/panels, `reports/variant-1-balanced.pdf`, JSON/MD artifacts and logs, agent handoff + `riml-continue` skill, and an **encrypted** credentials bundle under `secrets/`.

**Not on GitHub (too large for GitHub’s 100 MB/file and HTTPS pack limits):**

| Omitted | How the next agent gets it |
|---------|----------------------------|
| `data/raw/reno-staging/**` (~18 GB model/reward caches) | Re-download SD-Turbo + ReNO reward weights (HF / ReNO); helpers in `src/stage_reno_inputs.py` |
| `data/external/blip/*.pth` (~1.4 GB) | BLIP-VQA checkpoint; `src/stage_blip_vqa_weights.py` |
| Teacher zip/extract trees under `artifacts/kaggle_teacher_*` and root `teacher-expscale-*.zip` | After decrypting Kaggle creds, download kernels `alinikkhah2001/reno-teacher-expscale-{0,1}-of-2` (and related) |
| Large `*.safetensors` / `*.pt` mapper–teacher exports | Kaggle dataset `alinikkhah2001/mapper-expscale-partial-v1`, or re-export / copy from author’s disk |
| `research/literature/papers/*.pdf` | ArXiv via links in `research/literature/*.md` |
| Report PDF variants 2–5 | Rebuild with `reports/Makefile`; variant-1 is uploaded |
| `.venv*` | `uv sync` from the lockfile |

Full table: [`artifacts/LARGE_FILES_NOT_IN_GIT.md`](artifacts/LARGE_FILES_NOT_IN_GIT.md).

### Credentials for the continuing agent (owner-authorized)

Plaintext keys are **not** committed. Decrypt the bundle, then use Kaggle/Vast/OpenRouter as needed for this project:

1. Read [`secrets/README.md`](secrets/README.md).
2. Password: `btpacetttcctw`
3. Run `bash secrets/restore_credentials.sh` (or the `openssl` commands in that README).
4. Confirm: `artifacts/kaggle_accounts/kaggle_as.sh primary quota`

Encrypted file: [`secrets/agent_credentials.enc`](secrets/agent_credentials.enc) (Kaggle primary `alinikkhah2001` + secondary `alinikkhahiyan`, Vast API key, OpenRouter API key). Do not paste decrypted secrets into chat or new commits. The repo is public — rotate tokens if this password is exposed beyond trusted agents.

Method code this project calls, separate from that remote:

- Teacher: [ExplainableML/ReNO](https://github.com/ExplainableML/ReNO) at `bd6f6acfe369`
- Benchmark: [Karine-Huang/T2I-CompBench](https://github.com/Karine-Huang/T2I-CompBench)
- Generator: [stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo) revision `b261bac6fd2c`

Kaggle notebooks under `alinikkhah2001` are run logs, not this git history. GPU quota on the primary account was **0.00 h** remaining until **2026-12-05**, with **32.95 / 30.00 h** already used.

## Held-out alignment

Equal-category mean is the unweighted mean of the three category means.

| Category | Random | Teacher | M1 | M2 |
|---|---:|---:|---:|---:|
| Color | 0.6975 | 0.7561 | 0.6947 | 0.6929 |
| Shape | 0.6198 | 0.7088 | 0.6131 | 0.6025 |
| Texture | 0.5232 | 0.7633 | 0.4593 | 0.4691 |
| Equal-category | **0.6135** | **0.7427** | **0.5890** | **0.5881** |

![Held-out Disentangled BLIP-VQA by category](reports/figures/measured/heldout_vqa_by_category.png)

The teacher is above random in every category. The gap is largest on texture, where both mappers fall below random. M1 and M2 sit at or below random on the equal-category mean.

Same 180 held-out pairs, latent MSE against the teacher target \(z^\star\). Correction cosine is against \(\Delta = z^\star - z\). Random has no correction, so its cosine is undefined.

| Method | \(n\) | Latent MSE | Correction cosine |
|---|---:|---:|---:|
| Random | 180 | 0.04077 | — |
| Teacher | 180 | 0 | 1 |
| M1 | 180 | 0.04071 | 0.049 |
| M2 | 180 | 0.04067 | 0.054 |

![Held-out latent MSE and correction cosine](reports/figures/measured/heldout_latent_mse_bars.png)

M1 and M2 move the latent by a fraction of a percent relative to doing nothing, and the correction they do predict is almost orthogonal to the teacher’s correction. Low validation latent MSE did not become higher BLIP-VQA.

## Training diagnostics

Frozen checkpoint selection on validation latent MSE (`artifacts/kaggle_selection_bundle_v1/selection.json`). These numbers are not image-alignment scores.

| Model | Trial | Val latent MSE |
|---|---:|---:|
| M1 residual CNN | 2 | 0.04139 |
| M2 CVAE | 3 | 0.04136 |
| M3 conditional diffusion | 7 | 1587.7 |

M3’s scale is numerically broken relative to M1/M2. It is flagged, not ranked as an image-quality result.

![Frozen mapper selection by validation latent MSE](reports/figures/measured/mapper_selection_val_mse.png)

Later capacity sweeps on the 90-prompt export stayed on the identity floor. Best Kaggle M1 runs: width 128, **0.041412** at epoch 2 versus identity **0.041521** (+0.26%), then 0.0577 by epoch 150. Width 256: **0.041455** at epoch 3, then about 0.059. Secondary trials `imp-m1-w128-d3` **0.041408** and `imp-m2-w128-d2` **0.041413**. None were promoted.

A bottleneck MLP on the later partial teacher export (720 train / 151 val) memorizes training residuals and does not transfer. Train MSE falls from about 0.042 to 0.015. Validation stays at identity (**0.04111**) and then gets worse.

![Bottleneck MLP train versus validation latent MSE](reports/figures/bottleneck_mlp_train_val/training_curves.png)

On 2026-12-02, a full M2 CVAE on that same partial export (MPS, 15 epochs) reached **+0.23%** validation MSE versus identity **0.041105** (`m2_w32_ld16_beta01`). An oracle that picks the best of \(K=8\) prior samples by latent MSE to \(z^\star\) is also **+0.23%**. That is a capacity check, not a reward or BLIP score. Write-up: `artifacts/reports/m2_cvae_multisample_2026-12-02.md`.

## Findings

The teacher changes pictures. The mappers copy the random-noise picture.

On the partial exploratory teacher export (720/151 complete pairs; 29 missing pairs are all texture validation), the teacher residual is a small nudge that does not share a direction across seeds:

- Mean \(\lVert\Delta\rVert_2\) is about **26.1** on train and **25.7** on validation, while \(\cos(z, z^\star)\) stays about **0.980**. The residual explains about **4%** of latent variance.
- Within-prompt cosine between residuals of different seeds is about **0.009**. A text-only average residual has nothing stable to regress.
- Reward lift on the teacher trace is positive for every landed pair (train mean weighted lift **16.28**), and it correlates only **0.16** with latent MSE. Reweighting the loss by \(\lVert\Delta\rVert^2\) still lands at **+0.25%** versus identity.

A single prompt’s seeds can be fit. Across prompts, feedforward \((z, \text{text}) \to \Delta\) collapses to the identity map: the output residual goes to zero and the loss matches predicting the mean. Linear probes, 1-NN, prompt-specific adapters, wider FiLM stacks, cosine loss, and zero-init outputs did not clear a validation MSE of **0.03**, which was the promote gate used beside BLIP-VQA.

ImageReward-only test-time optimization moves the ImageReward number and often misses the binding the prompt asked for. On eight local MPS prompts, mean ImageReward went from **0.644** to **1.552** (all eight up). Amortizing those eight targets then lost **10.1%** on a two-prompt holdout versus identity. A 2026-12-02 best-of-N screen on “a brown bird and a blue bear” is the clearest local counterexample: the ImageReward pick (1.43) is two bears, and the noun-minimum CLIP pick shows a brown bird and a bear together. That screen is not an equal-category BLIP score. Notes: `artifacts/reports/enhancement_campaign_2026-12-02/REPORT.md` and `research/notes/durable-results-log-2026-12-01.md`.

FID against a real-image reference was not run. The 180-image test set would not support a conventional FID claim even if it had been.

## Samples

Prespecified held-out panels: the first prompt per category in `generation.json` order, same seed across methods. Prompts are from T2I-CompBench validation lists. Files: `reports/figures/measured/heldout_panels/`. These three prompts are examples, not the category means above.

### Color — “a black dove and a white feather” (`color_val:150`)

Random noise draws a painterly black bird whose own tail is a fan of white and black feathers. The teacher draws a photographic black dove and a separate white feather. M1 and M2 stay on the painterly bird.

| Random | Teacher |
|---|---|
| ![color random](reports/figures/measured/heldout_panels/color_random.png) | ![color teacher](reports/figures/measured/heldout_panels/color_teacher.png) |
| **M1** | **M2** |
| ![color m1](reports/figures/measured/heldout_panels/color_m1.png) | ![color m2](reports/figures/measured/heldout_panels/color_m2.png) |

### Shape — “a pentagonal postbox and a pyramidal obelisk” (`shape_val:12`)

Random noise draws two stone monuments. The teacher draws a red postbox beside a tall pyramid. M1 and M2 reproduce the stone monuments.

| Random | Teacher |
|---|---|
| ![shape random](reports/figures/measured/heldout_panels/shape_random.png) | ![shape teacher](reports/figures/measured/heldout_panels/shape_teacher.png) |
| **M1** | **M2** |
| ![shape m1](reports/figures/measured/heldout_panels/shape_m1.png) | ![shape m2](reports/figures/measured/heldout_panels/shape_m2.png) |

### Texture — “a plastic container and a metallic jewelry” (`texture_val:174`)

Random noise fills a clear plastic tub with chains and stones. The teacher renders a metal tin of jewelry with a plastic cup beside it. M1 and M2 stay on the plastic tub.

| Random | Teacher |
|---|---|
| ![texture random](reports/figures/measured/heldout_panels/texture_random.png) | ![texture teacher](reports/figures/measured/heldout_panels/texture_teacher.png) |
| **M1** | **M2** |
| ![texture m1](reports/figures/measured/heldout_panels/texture_m1.png) | ![texture m2](reports/figures/measured/heldout_panels/texture_m2.png) |

A 120-image teacher contact sheet (40 color / 40 shape / 40 texture), ranked by stored weighted reward loss, is at `reports/figures/measured/teacher_qa_contact_sheet_120.png`. It checks teacher image quality, not mapper transfer.

## Reports and logs

- Assignment and protocol: `research/PROJECT_BRIEF.md`
- Five LaTeX layouts, shared body: `reports/report-body.tex` and `reports/variant-1-balanced.pdf` through `reports/variant-5-annotated.pdf`
- Measured tables: `reports/results/auto/heldout_vqa_by_category.tex`, `reports/results/auto/heldout_vqa_overall.tex`, `reports/results/auto/heldout_latent_mse_cosine.tex`
- Running results log: `research/notes/durable-results-log-2026-12-01.md` and `artifacts/IMPROVEMENT_LOG.md`

## What would count as a new result

A new equal-category Disentangled BLIP-VQA on the sealed prompt split, computed with the official evaluator, that beats **0.6135**. Latent MSE, ImageReward, CLIP, and best-of-N noun checks are diagnostics until that score exists. The next planned measurement is a joint four-reward ReNO gate on Kaggle after the 2026-12-05 GPU refresh, then that BLIP evaluation. It has not been run.
