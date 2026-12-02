# RIML continue — reference

## Locations

| Kind | Path |
|------|------|
| Workspace | `/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro` |
| Related older path | `/Users/alinikkhah/Documents/RIML/Intro` (history only) |
| Git remote | `origin` → `https://github.com/AliNikkhah2001/Sharif_RIML.git` |
| Laptop continue | `research/notes/agent-handoff/LAPTOP_GPU_CONTINUE.md` (chat `9719a601-8bd4-4233-aaa9-866705f664b8`) |
| Large-file fetch | `artifacts/LARGE_FILES_NOT_IN_GIT.md` |
| Transcripts | `~/.cursor/projects/Users-alinikkhah-Documents-02-Research-Labs-RIML-Sharif-Intro/agent-transcripts/` |
| Continual-learning index | `.cursor/hooks/state/continual-learning-index.json` |
| Role agents | `.cursor/agents/{researcher,ml-engineer,implementation-engineer,report-styler,evaluator}.md` |

## Upstream method pins (not this repo)

- ReNO: `https://github.com/ExplainableML/ReNO` commit `bd6f6acfe369`
- T2I-CompBench: `https://github.com/Karine-Huang/T2I-CompBench`
- SD-Turbo: Hugging Face `stabilityai/sd-turbo` revision `b261bac6fd2c`
- Rewards (teacher): HPS×5 + ImageReward×1 + CLIP×1 + PickScore×0.05; SGD lr 5, momentum 0.9, Nesterov, grad clip 0.1, guidance 0, 1-step 512, typically **50 scoring points / 49 updates**

## Protocol summary

- Prompts: T2I-CompBench Color/Shape/Texture; assignment target 120 prompts × 12 seeds = 1440; prompt-disjoint 90/15/15.
- Frozen SD-Turbo FP16; learn `f_θ(z, p) → z*` approximating ReNO teacher.
- M1 residual CNN; M2 CVAE; M3 conditional diffusion (soft-failed on held-out gen).
- Primary metric: Disentangled BLIP-VQA; not generic CLIP similarity.
- Assignment framing: ≤14 GB VRAM; user authorized Kaggle T4 / available hardware with disclosure of deviation.

## Audited held-out baseline (vqav9)

Files: `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`, report auto-tables under `reports/results/auto/`.

| Category | Random | Teacher | M1 | M2 |
|----------|-------:|--------:|---:|---:|
| Color | 0.6975 | 0.7561 | 0.6947 | 0.6929 |
| Shape | 0.6198 | 0.7088 | 0.6131 | 0.6025 |
| Texture | 0.5232 | 0.7633 | 0.4593 | 0.4691 |
| Equal-cat | **0.6135** | **0.7427** | **0.5890** | **0.5881** |

Held-out latent (180 pairs): random MSE 0.04077; M1 0.04071 cos 0.049; M2 0.04067 cos 0.054.

Qualitative panels: `reports/figures/measured/heldout_panels/` — prompts `color_val:150`, `shape_val:12`, `texture_val:174`.

## Teacher data landed

| Artifact | Status |
|----------|--------|
| `reno-teacher-expscale-0-of-2` / `1-of-2` | COMPLETE; extracted trees under `artifacts/kaggle_teacher_expscale{0,1}_primary_dl/` |
| Pair counts | train **720/720**; val **151/180**; **29** missing = texture val |
| Partial mapper export | `artifacts/mapper_export_expscale_partial_v1` (720/151); identity val MSE **0.041105** |
| Kaggle dataset | private `alinikkhah2001/mapper-expscale-partial-v1` |
| Mount probe | `/kaggle/input/notebooks/alinikkhah2001/reno-teacher-expscale-0-of-2/teacher-expscale-shard-0-of-2/dataset` |
| Earlier 90-prompt export | `mapper_real_export` / selection bundle; identity ~0.04152 |

## Local TTO / diagnostics (exploratory, not Equal-cat)

| Run | Outcome |
|-----|---------|
| `short_tto_mps_v2` | 8/8 IR↑ mean Δ ~+0.91; binding often fails |
| Amortize v2 holdout | −10.1% vs identity |
| `short_tto_mps_v3` | 12/12 IR path finished / resumed; bird/bear etc. binding fails |
| Reward-tilt FiLM | +0.29% vs identity — no promote |
| Bottleneck MLP | train memorizes; val ≥ identity |
| M2 full MPS 2026-12-02 | +0.23%; K=8 oracle +0.23% |
| Noun-min BoN 2026-12-02 | Clear visual bird vs IR two-bears; `artifacts/reports/enhancement_campaign_2026-12-02/` |

## Dec-5 kernel inventory

From `artifacts/dec5_kernel_push_ready_2026-12-01.json` (all `pushed: false` as of last handoff):

1. `alinikkhah2001/reno-short-multireward-gate-v1` ← **push first** (`notebooks/kaggle_short_reno_gate`)
2. Texture resume r1 shard0 / shard1 (`artifacts/kaggle_teacher_expscale_resume_r1/shard{0,1}`)
3. `alinikkhah2001/reno-equal-cat-180-v1` (`notebooks/kaggle_equal_cat_180`) — **after** noun gate
4. Optional: `teacher-joint-m2-partial-dec5-v1` (`notebooks/kaggle_teacher_joint_m2_partial_dec5`)
5. **Do not** use `reno-short-tto-priority-v1` as Phase A

Gate n_points raised from 10→50 because landed teacher best indices for gate prompts were late (e.g. color_val:281 best index **43**).

## Auth / quota

- Wrapper: `artifacts/kaggle_accounts/kaggle_as.sh {primary|secondary} …`
- Refresh primary OAuth via project session manager + `~/.kaggle/credentials.json` refresh token when CLI returns Authentication required.
- Never write API tokens into git-tracked files. Transcripts historically contain pasted tokens — treat as compromised for sharing; rotate if exposing repos publicly.
- launchd KeepAlive: `com.riml.push-reno-gate` → polls and pushes gate when GPU remaining &gt; 0.

## Key scripts

| Script | Role |
|--------|------|
| `src/riml_goal_status.py` | Goal snapshot |
| `src/push_reno_gate_when_quota.py` | Autopush Phase A |
| `src/push_texture_resume_after_gate.py` | Autopush resumes after gate |
| `src/analyze_reno_gate_scores.py` | Post-download gate screen |
| `src/gate_missing_noun_risk.py` | Mandatory Read queue |
| `src/equal_cat_blip_vqa_followon.py` | Official-path BLIP follow-on (CUDA) |
| `src/noun_min_bon_select.py` | Noun-min CLIP BoN |
| `src/export_gate_teacher_vs_short_gate.py` | Side-by-side teacher vs gate PNGs |
| `src/teacher_joint_m2_partial_train.py` | M2 on partial export |

## Report stack

- Body: `reports/report-body.tex`
- Variants: `reports/variant-{1-balanced,2-columns,3-spacious,4-editorial,5-annotated}.pdf`
- Measured fill-ins: `reports/results/main_results_fillin.tex`, `improvement_campaign_*.tex`, `ir_vs_binding_*.tex`, `m2_cvae_multisample_*.tex`, `bottleneck_mlp_*.tex`, `phases_a_to_d_plan_*.tex`

## Durable logs

- `research/notes/durable-results-log-2026-12-01.md` (primary running log)
- `artifacts/IMPROVEMENT_LOG.md`
- `artifacts/reports/ir_vs_binding_findings_2026-12-01.md`
- `artifacts/reports/m2_cvae_multisample_2026-12-02.md`
- `artifacts/reports/enhancement_campaign_2026-12-02/REPORT.md`

## Major chat IDs (cite as `[title](uuid)`)

| ID | Title / role |
|----|----------------|
| `a88bb9c7-bd26-4af1-abef-5f2da467f648` | Research project setup — multi-agent swarm, Kaggle, teacher/mapper, reports |
| `9719a601-8bd4-4233-aaa9-866705f664b8` | Model validation research — improvement campaign, TTO, Dec-5 path |
| `5419112c-0143-4431-b60c-e17029c897dc` | Project location, README, this handoff |
| Compactions | `…/a88bb9c7…/compaction/`, `…/9719a601…/compaction/` |
