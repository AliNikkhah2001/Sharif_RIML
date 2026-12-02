# Continue the validation-agent path on a laptop GPU

Source chat to understand: [Model validation research](9719a601-8bd4-4233-aaa9-866705f664b8)  
Also: [Research project setup](a88bb9c7-bd26-4af1-abef-5f2da467f648), [Project location and README](5419112c-0143-4431-b60c-e17029c897dc).

This document is the **same experimental path** that chat produced on Apple MPS / Kaggle queues, rewritten so another agent can run it on a **local laptop with a CUDA (or MPS) GPU**.

---

## 1. What that agent discovered (do not re-learn the hard way)

### Settled failures (do not promote)

| Approach | Finding |
|----------|---------|
| M1 / M2 latent-MSE to teacher \(z^\star\) | ≈ identity (~0.041); Equal-cat **below** random (0.5890 / 0.5881 vs **0.6135**) |
| Bottleneck MLP / HyperNoise MSE / M2 CVAE + K=8 | Train can fit; val does not; not a CompBench path |
| ImageReward-only TTO | IR↑ (e.g. mean +0.9) but **binding fails** (lanterns, missing bird/tin/volcano) |
| Amortize IR-TTO targets | Holdout MSE **worse** than identity |

Audited baseline (vqav9): random **0.6135**, teacher **0.7427**. Still the sealed success bar.

### What actually improved samples (local clear-feat path)

Working loop on the **15 Phase-A gate prompts** (same strings as `notebooks/kaggle_short_reno_gate`):

1. **Generate N** one-step SD-Turbo images from different seeds (N=16 or **32**).
2. **CLIP shortlist** by noun phrases (`ATTRIBUTE_SLOTS`).
3. **Rerank shortlist** with local Disentangled-style **BLIP slot-product** (yes-prob per attribute × product).
4. **Human Read** the best PNG — metric alone can lie (elephant/cricket).

Measured campaign results (not Equal-cat):

| Campaign | Result | Report |
|----------|--------|--------|
| Gate-15 BLIP-rr (post mid-run kill) | **14/15**↑, mean Δ **+0.362**; bird/bear **+0.868** | `artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md` |
| N=32 amplify | mean Δ **~+0.360**; clear Reads: bird, tin, tire/bottle; cricket **fail-closed** | `artifacts/reports/n32_amplify_campaign_2026-12-02/REPORT.md` |
| Attr-decompose | mouse 0.10→0.82; rug 0.38→0.97; tin_square recovery | `artifacts/reports/attr_decompose_pack_2026-12-02/REPORT.md` |
| Noun-min CLIP BoN | Weaker than BLIP-rr; still useful when BLIP heavy | `artifacts/reports/enhancement_campaign_2026-12-02/REPORT.md` |
| Validated Reads | bird / tin / tire+bottle PASS | `artifacts/reports/clear_feat_validated_read_2026-12-02/REPORT.md` |

**Honesty:** none of the above clears sealed Equal-cat **0.6135**. They are the **binding improvement path** to scale and then score officially.

### Kaggle side-lessons (if you also use remote GPU)

- Free GPU shape `NvidiaTeslaT4` = **GPU T4 x2** (not a single-vs-multi product toggle).
- Interactive queue can be **position ~1377** — platform capacity; stay in queue, do not thrash resubmits.
- **Notebook pushes upload only the `.ipynb`** — embed `.py` or mount a code dataset.
- Fresh accounts: `kaggle_as.sh tertiary|quaternary`; Cursor `user-kaggle` MCP is **one** OAuth identity, not multi API-key.
- Details: `research/notes/kaggle-gpu-queue-diagnosis-2026-12-02.md`.

---

## 2. Goal the continuing agent must keep

1. Keep producing **Read-validated** clear-feat samples (side-by-side identity vs BLIP-rr / decomp).
2. Scale the **same** BLIP-rr / attr-decompose recipe on laptop GPU (faster N=32, more seeds).
3. When any GPU free (laptop or Kaggle): run **joint 50-pt ReNO** gate → noun Read (bird / square tin / volcano) → Equal-cat 180 + official BLIP.
4. **Never** mark goal complete without Equal-cat &gt; **0.6135** (prefer ≥ 0.6435).

---

## 3. Downloads and installs (laptop)

Clone / pull first:

```bash
git clone https://github.com/AliNikkhah2001/Sharif_RIML.git
cd Sharif_RIML
# or: git pull origin main
```

### 3.1 Credentials (authorized)

```bash
bash secrets/restore_credentials.sh   # password in secrets/README.md
# optional OpenRouter: source ~/.riml_openrouter_env && rm ~/.riml_openrouter_env
artifacts/kaggle_accounts/kaggle_as.sh primary quota   # if using Kaggle
```

### 3.2 Python env

```bash
# Prefer CUDA torch build matching your laptop GPU / drivers
uv sync --python 3.11
# or: create .venv and pip install -e / from pyproject.toml
```

Need at least: `torch`, `diffusers`, `transformers`, `accelerate`, `safetensors`, `Pillow`, `openai-clip` / `clip`, `pyyaml`, `spacy` + `en_core_web_sm` for official BLIP path later.

### 3.3 Model / dataset downloads (required for the clear-feat path)

| Asset | Why | How / where |
|-------|-----|-------------|
| **SD-Turbo FP16** | One-step generation | Hugging Face `stabilityai/sd-turbo` revision `b261bac6fd2c` → `data/raw/reno-staging/sd_turbo/` (or let `RewardStableDiffusion.from_pretrained` cache then symlink). Helper: `src/stage_reno_inputs.py` if wired. |
| **OpenCLIP / CLIP ViT-B/32** | Shortlist nouns | `clip.load("ViT-B/32")` downloads on first run |
| **BLIP-VQA weights** | Slot-product rerank | `model_base_vqa_capfilt_large.pth` (~1.4 GB) → used by CompBench BLIP config; stage with `src/stage_blip_vqa_weights.py` or copy to `data/external/blip/` and point `BLIPvqa_eval/configs/vqa.yaml` `pretrained:` |
| **T2I-CompBench clone** | BLIP_vqa code + configs | `git clone https://github.com/Karine-Huang/T2I-CompBench.git data/external/T2I-CompBench` |
| **ReNO checkout** (optional for full joint gate) | Reward models + `RewardStableDiffusion` | `git clone https://github.com/ExplainableML/ReNO.git data/raw/reno-staging/reno` @ `bd6f6acfe369`; then download HPS / ImageReward / PickScore / CLIP-H weights into staging (see ReNO README / `src/stage_reno_inputs.py`) |
| **spaCy `en_core_web_sm`** | Official CompBench scoring later | `python -m spacy download en_core_web_sm` |

**Not required** to continue the clear-feat laptop loop: teacher `.safetensors` exports, M1/M2 checkpoints (falsified), multi-GB expscale pair trees. Those matter for mapper retrain experiments only.

### 3.4 Large artifacts still only on the author’s disk / Kaggle

See `artifacts/LARGE_FILES_NOT_IN_GIT.md`. After credentials restore, pull teacher kernels if you need joint-ReNO warm starts:

- `alinikkhah2001/reno-teacher-expscale-{0,1}-of-2`
- Dataset `alinikkhah2001/mapper-expscale-partial-v1` (partial export)

---

## 4. Exact local path to run (same as the validation agent)

### Device note

`src/blip_rerank_bon_candidates.py` accepts `--device auto|cuda|mps|cpu` (default **auto**: CUDA → MPS → CPU) and `--clip-device` (default **cpu** to save VRAM). On an NVIDIA laptop use `--device cuda` (FP16). Run **one prompt per process** to avoid OOM; the script clears CUDA/MPS cache between batches.

### Step A — reproduce bird/bear clear feat (smoke)

```bash
.venv/bin/python src/blip_rerank_bon_candidates.py \
  --device cuda \
  --prompt-id color_val:136 \
  --text "a brown bird and a blue bear" \
  --n 32 --shortlist 8 \
  --out artifacts/reports/blip_rerank_bird_bear_laptop_smoke
```

Read `samples/` identity vs `blip_rerank` pick. Expect large BLIP-product lift if staging is correct.

### Step B — cycle remaining gate prompts

Prompt IDs / texts live in `notebooks/kaggle_short_reno_gate/short_reno_gate_entry.py` → `ATTRIBUTE_SLOTS` / gate plan. For each weak binder, run the same script with `--prompt-id` / `--text` / unique `--out`. Prefer **N=32** for amplify.

Merge tables into a new dated report under `artifacts/reports/` (pattern: `blip_rerank_merged_*/REPORT.md`).

### Step C — attr-decompose on partial Reads

```bash
.venv/bin/python src/blip_attr_decompose_probe.py   # see --help / existing report folders
.venv/bin/python src/blip_decomp_rerank_existing.py --help
```

Use when BLIP product rises but you need per-noun questions (mouse present?, square tin?).

### Step D — fail-closed Read

For every claimed win, open identity vs best PNG. Reject cricket-style metric-only wins. Log into `artifacts/reports/clear_feat_*` style REPORT.md.

### Step E — official Equal-cat (needs CUDA + full ReNO or Kaggle)

Only after noun gate discipline:

1. Joint 50-pt ReNO on 15 prompts (`notebooks/kaggle_short_reno_gate` — self-contained `.ipynb` if pushing Kaggle).
2. Read bird / square tin / volcano (`artifacts/gate_dec5_acceptance_checklist.md`).
3. `notebooks/kaggle_equal_cat_180` or local CUDA `src/equal_cat_blip_vqa_followon.py`.
4. Claim Equal-cat only from that score.

Laptop can run a **short** joint ReNO smoke if all reward weights fit VRAM (often tight on ≤8–12 GB). Prefer Kaggle T4 x2 for full 50-pt × 15 when queue allows.

---

## 5. File map (what to open)

| Path | Role |
|------|------|
| `README.md` § Latest improvement research | Numbers + agent reading order |
| This file | Laptop GPU continuation |
| `.cursor/skills/riml-continue/SKILL.md` | Resume skill |
| `research/notes/agent-handoff/HANDOFF.md` | Blockers / next actions |
| `artifacts/reports/blip_rerank_merged_2026-12-02/` | Gate-15 BLIP-rr |
| `artifacts/reports/n32_amplify_campaign_2026-12-02/` | N=32 campaign |
| `artifacts/reports/clear_feat_*` | Read-backed wins |
| `src/blip_rerank_bon_candidates.py` | Main clear-feat generator |
| `src/blip_attr_decompose_probe.py` | Per-attribute BLIP questions |
| `src/noun_min_bon_select.py` | Noun-min CLIP BoN (secondary) |
| `notebooks/kaggle_short_reno_gate/` | Joint ReNO Phase A |
| `secrets/` | Encrypted Kaggle/Vast/OpenRouter |
| `artifacts/LARGE_FILES_NOT_IN_GIT.md` | What GitHub omitted |

---

## 6. Ordered checklist for the next agent

1. `git pull` Sharif_RIML; read README Latest improvement + this file.
2. `bash secrets/restore_credentials.sh`.
3. Install env; download SD-Turbo, CompBench, BLIP `.pth`, CLIP.
4. Run bird/bear N=32 BLIP-rr on laptop GPU; confirm clear Read.
5. Amplify remaining hard gate prompts; maintain fail-closed cricket policy.
6. Log REPORT.md + update durable log; do not claim 0.6135.
7. Parallel: if Kaggle queue free, one self-contained joint ReNO gate job (embed sources).
8. Only then Equal-cat 180 + official BLIP.

**Stop condition for “path success” locally:** repeated Read-validated clear feats across Color/Shape/Texture gate nouns **and** a plan/artifacts ready for sealed Equal-cat. **Stop condition for project goal:** Equal-cat &gt; 0.6135.

## Massive 5k clear-feat campaign (live) — 2026-12-02T22:33Z

- Branch: `research/laptop-cuda-continue-2026-12-02`
- Runner: `src/massive_clear_feat_campaign.py` Idea **A** N=8 shortlist=4 streams=3, BLIP CPU offline
- Watchdog: `scripts/run_massive_clear_feat_watchdog.sh` (flock `/tmp/riml_massive_clear_feat.lock`)
- Progress: successes=11/5000 majors=8 attempts=12 val_success=0
- Artifacts: `artifacts/reports/massive_clear_feat_5k_2026-12-03/` (bulk generated/successes gitignored)
- Ranking: keep A; expand B narrowly; defer C/D (`PARALLEL_IDEA_RANKING.md`)
- NOT Equal-cat. Target remains sealed Equal-cat >0.6135 separately.
