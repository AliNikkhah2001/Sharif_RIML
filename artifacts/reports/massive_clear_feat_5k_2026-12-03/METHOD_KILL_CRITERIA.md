# Method kill criteria (fail-closed)

These methods are **settled falsifications** or **controls** in this workspace. Do not spend 5k quota on them unless explicitly tagged `method_killed_control_only` with `success: false`.

## Killed — do not promote as binding path

| Method / family | Kill signal | Evidence anchor |
|-----------------|-------------|-----------------|
| **ImageReward-only TTO** | IR↑ but nouns missing / wrong objects | `research/notes/agent-handoff/LAPTOP_GPU_CONTINUE.md`; `color_val:281` stoplights Read |
| **Latent MSE / M1 residual CNN** | Val ≈ identity; Equal-cat **below** random | M1 **0.5890** vs random **0.6135** (`artifacts/kaggle_vqa_v9_primary/vqa_summary.json`) |
| **M2 CVAE / multi-sample K=8 oracle** | Collapse / no val transfer | M2 **0.5881**; latent K=8 oracle +0.23% vs identity (`SKILL.md` falsifications) |
| **Bottleneck MLP / HyperNoise MSE** | Train mem, val identity | durable-results / HANDOFF |
| **Amortize IR-TTO targets** | Holdout MSE worse than identity | −10.1% holdout (`SKILL.md`) |
| **Text-mean Δ residuals** | ~orthogonal across seeds | cosine ~0.01 (`SKILL.md`) |

**Orchestrator:** If a shard script invokes TTO, MSE mapper training, or IR-only pick as the **production** method → abort shard, `fail_closed_reason: method_killed_control_only`.

## Controls — log at most 1% of attempts

| Method | Role | Kill if |
|--------|------|---------|
| `noun_min_clip` (`src/noun_min_bon_select.py`) | Weaker CLIP BoN baseline | Mean Δ noun_min on validation **exceeds** BLIP-rr on same prompts (would falsify shortlist+BLIP value) — pause and audit |
| `identity_only` | Sanity | Used only for infrastructure tests |

## Production methods allowed for `success: true`

| Method | When |
|--------|------|
| `blip_rerank` | Default all prompts with valid slots |
| `blip_attr_decompose` | Optional second pass when compound slots ambiguous (log separate `record_id`) |
| `volcano_augprompt` | Only `shape_val:181` (+ future manual overrides in overlay) |

## Per-shard auto-kill (infrastructure)

| Condition | `fail_closed_reason` |
|-----------|----------------------|
| CUDA OOM twice after N=24 fallback | `infrastructure_oom` — skip prompt_id 24h |
| Missing `sd_turbo` / BLIP weights | `infrastructure_missing_weights` |
| BLIP import with transformers 5.x | `infrastructure_blip_transformers_incompat` |
| `summary.json` missing fields | `infrastructure_partial_shard` |

## Per-row metric kill

| Condition | `fail_closed_reason` |
|-----------|----------------------|
| `delta <= 0` | `delta_non_positive` |
| Missing slots | `slot_spec_missing` |
| Auto slots rejected | `slot_spec_low_confidence` |
| Read fail cricket / required noun | `read_reject_cricket` / `read_reject_missing_required_noun` |

## Campaign-level kill (stop orchestrator)

1. **Train yield collapse:** Last 200 consecutive train attempts with **< 30%** `success` (after gate tier exhausted) — stop, review slot auto-parser.
2. **Validation regression:** Validation mean Δ **< 0** on assignment 15-prompt wave — pause expansion; do not tune on test.
3. **Disk:** Projected shard storage **> 80 GB** before 5k — raise `N` compression policy (keep identity+best only, drop k-candidate PNGs except shortlist indices).

## Honesty

- Local BLIP slot-product successes **do not** imply Equal-cat **> 0.6135**.
- Noun-min / CLIP-only wins from `enhancement_campaign_2026-12-02` are **not** primary evidence.