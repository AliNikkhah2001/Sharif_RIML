# Dec 5 gate acceptance checklist (Phase A)

Use after downloading `notebooks/kaggle_short_reno_gate` output. Stop at the first failed step. Nothing here is Equal-cat BLIP-VQA and nothing clears **0.6135** without a measured CUDA scorer.

## Preconditions

- Primary Kaggle GPU remaining **> 0** (not TPU substitute for this kernel).
- Local `short_tto_mps_v3` may stay on MPS; do not load a second SD-Turbo locally for this gate.
- Official 15 prompt strings unchanged; digest must match `short_reno_gate_entry.GATE_DIGEST`.

## Selection (four-reward joint, not IR-only)

- Trajectory: `reno_teacher.run_trajectory(..., mode='joint', n_points=50)` — SGD lr 5, grad clip 0.1, rewards HPS×5 + IR×1 + CLIP×1 + PickScore×0.05.
- Saved PNG/latent is **joint** weighted-loss argmin (`joint_best_idx` = `best_index`).
- `ir_best_idx` is logged only; **ImageReward-only argmin is never the saved frame**.
- CPU pre-download dry-run: `artifacts/kaggle_short_reno_gate_dryrun/selection_check.json` must show joint ≠ IR indices on manufactured tensors.
- **Optional multiseed (recommended):** set kernel env `RIML_GATE_MULTISEED_K=4` so after the baseline 15×1, the runner adds (K−1) extra joint seeds for `REQUIRED_NOUN_IDS` only → `multiseed_candidates.json` + `ms_*` PNGs. Post-download pick with noun-min / BLIP-rr (`src/gate_post_joint_rerank.py`). Default K=1 preserves old behavior. Local evidence: N=32 bird BLIP-rr Δ **+0.868** vs N=8 **+0.251**.

## Noun gate (human Read — pixels cannot pass alone)

| `prompt_id` | Must appear in **best** PNG | Typical IR-only failure |
| --- | --- | --- |
| `color_val:136` | brown **bird**, distinct from blue bear | bear only |
| `shape_val:83` | **square** tin, not round cookie | circle only |
| `shape_val:181` | separate conical **volcano** | single snow mountain / fused peak |

Also watch non-gate v3 evidence: `color_val:281` stoplights (not lanterns), `shape_val:297` **mouse** (not calf), `color_val:134` book/vase fusion — IR↑ does **not** imply these nouns.

**Reject as pass:**

- Weighted-loss or ImageReward delta alone.
- Kernel `phase_a_passed` or `equal_cat_scored` true without Read sidecar.
- Pixel preflag `needs_read` treated as pass (bird/tin/volcano/stoplight need eyes).
- Accepting the IR-only index when `joint_best_idx ≠ ir_best_idx` (see `src/analyze_reno_gate_scores.py` flags).

## Post-download CPU screen

```bash
.venv-tto/bin/python src/analyze_reno_gate_scores.py \
  --scores <download>/scores.json \
  --images <download>/images \
  --labels artifacts/gate_binding_failure_labels_2026-12-01/labels.json \
  --read-json artifacts/gate_noun_read_passes.json \
  --out artifacts/gate_noun_preflag_<date>

# Mandatory Read queue (reward lift ≠ binding; CPU only)
.venv-tto/bin/python src/gate_missing_noun_risk.py \
  --scores <download>/scores.json \
  --out artifacts/gate_mandatory_read_<date>.json
```

- `blip_allowed` true only if all three required PNGs exist, Read sidecar all true, no `kernel_selection_error`, and heuristics not predicting miss (or explicit `--override-heuristic` after re-Read).
- Record `joint_ir_diverged_prompt_ids` — divergence is expected on some prompts; the saved frame is still joint.
- Treat every `mandatory_read: true` row in `gate_mandatory_read_*.json` as **eyes required** before Phase B. ImageReward↑ on v3 rows (`color_val:281`, `shape_val:297`, …) is a precedent flag only, not a BLIP score.

### Offline auto noun-check stub (prompt text only)

```python
# src/gate_missing_noun_risk.py — no SD-Turbo, no BLIP
from gate_missing_noun_risk import extract_counted_noun_phrases, assess_row
text = "a brown bird and a blue bear"
print(extract_counted_noun_phrases(text))  # ['brown bird', 'blue bear']
```

### Optional: noun-min CLIP Best-of-N (local inference aid)

**Evidence (2026-12-02):** On *a brown bird and a blue bear*, BoN-IR maximized ImageReward but kept **two bears**; BoN–noun-min CLIP selected a frame with a **large brown bird** (clear binding win). IR↑ ≠ noun binding. See `artifacts/reports/enhancement_campaign_2026-12-02/REPORT.md`.

```bash
# Scale on the three Phase-A required prompts (N=16); MPS or --cpu
.venv-tto/bin/python src/noun_min_bon_select.py --n 16 \
  --out artifacts/reports/noun_min_bon_gate_nouns_<date>
```

- Use **noun-min** (or noun-product) pick — not IR pick — when comparing candidates for `REQUIRED_NOUN_IDS`.
- This does **not** replace joint ReNO on Kaggle or official Equal-cat BLIP; it is a post-hoc / parallel screen for missing nouns.
- Gate module entry: `src/noun_min_bon_select.py` (`GATE_NOUN_PROMPTS` matches `ATTRIBUTE_SLOTS`).
- Dec5 GPU proposal (K seeds × noun-min among joint finals): `artifacts/gate_dec5_nounmin_rerank_note.md`.

### Reward ideation (not implemented; no invented metrics)

Actionable joint-term ideas to penalize **missing counted nouns** (log only until GPU ablation):

- **Per-slot noun dropout:** parse `ATTRIBUTE_SLOTS`; add a negative term when CLIP/HPS patch attention fails to cover each slot bbox (requires lightweight grounding probe, not BLIP).
- **IR-only guard:** when `joint_best_idx ≠ ir_best_idx`, down-weight ImageReward on the saved frame by a fixed ε so IR argmin cannot win without a Read pass on `REQUIRED_NOUN_IDS`.
- **v3 prior mask:** hard-zero PickScore on prompts in `V3_IR_UP_BINDING_FAIL` until human Read records `visual_pass` (prevents reward laundering on lantern/mouse/calf failures).

## Phase B (only after noun gate)

- `notebooks/kaggle_equal_cat_180` + `noun_gate_pass.json`; then `equal_cat_blip_vqa_followon.py` on CUDA.

### Optional: augmented generation prompt for volcano (offline evidence)

For `shape_val:181`, generating with an expanded prompt (*separate conical erupting volcano with a crater*) then scoring the **original** CompBench slots + “separate volcano?” raised sep **0.500→0.695** vs identity in the aug pool (`artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/`). This is a candidate diversification trick for post-joint BoN, not Equal-cat and not a Phase A pass by itself. Script: `src/volcano_augprompt_bon.py`.

