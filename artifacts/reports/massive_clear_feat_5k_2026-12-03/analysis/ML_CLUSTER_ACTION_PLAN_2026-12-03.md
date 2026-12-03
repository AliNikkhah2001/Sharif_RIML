# ML Engineer — hard-cluster amplification plan (2026-12-03)

**Role:** ML Engineer (parallel to live Idea A).  
**Constraint:** Main Idea A campaign (`streams≤6`, `N=8`, `shortlist=4`) **keeps** laptop CUDA — do not kill/steal GPU.  
**Dataset:** stock CompBench only (streams ≠ new prompts).  
**Metric honesty:** local BLIP slot-product / Tier-B Read. **`not_equal_cat_blip=true`**. Do **not** claim beat of sealed Equal-cat **0.6135** (gate opens ~2026-12-05).  
**Evidence snapshot:** cluster/best-worst/taxonomy @ ledger≈3003–3031; status train quota ~1178+ and climbing; campaign PID alive under flock.

Collaborates with Researcher: `RESEARCHER_CLUSTER_WHY_2026-12-03.md`, `RESEARCHER_HYPOTHESES_2026-12-03.md`, `NEXT_IDEAS_RANKED.md`.

---

## Measured drivers (fail-closed)

| Fail class | n | ML reading |
|------------|--:|------------|
| `best_equals_identity` | 681 | Dominant — BoN never beats k0; raise N / diversify seeds |
| `identity_ceiling_weak_delta` | 360 | Identity already high; skip churn or require harder negatives |
| `slot_gate_fail_despite_delta` | 334 | Product Δ lies; prefer min-slot / shortlist=8 |
| `cannot_derive_slots` | 144 | Sentence slots — CPU parser (mostly recoverable now) |
| `slot_gate_fail` | 110 | Per-slot threshold |

**Hard clusters named by Researcher + audits:**

1. **Bird-like / rare noun:** `color_val:135/136` (N=8 FAIL-CLOSED; N=32 `:136` PASS measured), `color_val:174` mouse, `color_val:19` cake.
2. **Volcano / fine shape:** ledger `shape_val:181` Δ=0 under plain A; companions `:8`, `:14` Read FAIL-CLOSED.
3. **Sentence slots:** color/texture copular — parser errors; not generation-first.
4. **Low-yield texture:** many `best_equals_identity` with id_prod≳0.97 (e.g. `texture_train:694/139/34/…`).

Yield context (BLIP-rr only): train succ≈0.46 / major≈0.29; val succ≈0.43 / major≈0.29; persistence **supported**. Color is the soft transfer spot (−5.0 pp succ). texture_val n=50 (H5 ≥30 met).

---

## Resource estimate (assumptions)

| Job | Accelerator | Wall | VRAM | Notes |
|-----|-------------|-----:|-----:|-------|
| Main Idea A (running) | laptop CUDA | ongoing to 5k | ~3.3 GB SD observed | N=8, shortlist=4, streams=6 |
| Idle #1 bird N=32 ×8 ids | same GPU **after** flock free | **9–12 min** | ~3–6 GB | ~67 s/id from 4× mean 16.8 s |
| Idle #2 volcano Idea B | same | **1–2 min** | same | N=32, overlay gen_text |
| Idle #3 texture 6 ids | same | **6–8 min** | same | optional |
| Kaggle Lane-B longrun | T4×2 | **≥10 h** (+ queue 2.5–10 h) | ≤14 GB framing | self-contained; resume |

Uncertainty: wall scales with BLIP CPU shortlist and disk; N=32 may be 3.5–5× not exactly 4× if decode dominates.

---

## Experiment matrix (idle / Lane-B)

| ID | Cluster | Idea | N | shortlist | streams | Overlay | Out | SUCCESS (not Equal-cat) | Kill |
|----|---------|------|--:|----------:|--------:|---------|-----|-------------------------|------|
| A1 | bird/mouse/cake/tin | A | 32 | 8 | 1 | — | `amplify_n32/READ_FAILCLOSED_WAVE/` | Read PASS+SOFT lift vs N=8 on ≥5 ids; `:136` stays PASS; `:135` flips | PASS+SOFT ≤ N=8 on ≥5 |
| A2 | shortlist arm (H2) | A | 32 | 4 vs 8 | 1 | — | same wave tags | Read noun-presence higher at shortlist=8 | no Read lift vs 4 |
| B1 | volcano | B | 32 | 8 | 1 | yes | `ideaB_volcano_overlay/` | Δ>0 + Read crater/cone volcano | wrong-object Read |
| T1 | texture identity-tied | A | 32 | 8 | 1 | — | `amplify_n32/TEXTURE_IDENTITY/` | ≥2/6 Read PASS/SOFT | all still best=identity |
| K1 | hard bank fold-in | A/B | 32 | 8 | ≥1 | volcano only | Kaggle longrun | checkpointed Tier-A majors + Read notes | smoke-only session |

**Resume paths:**

- Laptop A1/B1: separate `--out` trees; attempt keys include `N32` / idea `B` so they do not collide with main `A|…|N8`.
- Main campaign: continues writing `artifacts/reports/massive_clear_feat_5k_2026-12-03/{ledger,status}.jsonl|json`.
- Kaggle: `checkpoints/status.json` + version-as-dataset before session death (`kaggle-cpu-short-vs-gpu-long-policy-2026-12-02.md`).

Exact launch lines: `GPU_IDLE_QUEUE.md`.

---

## Ranked next actions

### Idle-GPU (when CUDA frees — do not preempt Idea A)

1. **A1 bird N=32 wave** (highest measured ROI — capacity flip already shown on `:136`).
2. **B1 volcano Idea B overlay** (plain A Δ=0; prior aug SOFT-PASS).
3. **A2 shortlist=4 vs 8** on the same A1 ids if wall remains.
4. **T1 texture identity micro-wave**.
5. **K1 Lane-B ≥10h** after quota ~2026-12-05 (embed A1/B1/T1 bank; no Equal-cat claim until sealed).

### CPU-only (safe now)

1. Refresh clusters: `scripts/refresh_clear_feat_cluster_analysis.sh` → includes `READ_QUEUE_RANKING.*`.
2. Tier-B Read down pri=0 queue (`color_train:98`, `shape_val:8`, mouse/cake, …) — label PASS/SOFT/FAIL-CLOSED only.
3. Offline min-slot re-score on kept `generated/*/k*.png` for FAIL-CLOSED majors (H3) — no SD.
4. After next campaign restart (watchdog), `cannot_derive_slots` retries pick up expanded `derive_slots` (tan/spatial/shirt/mirror/glassy). Live process keeps old code in memory until exit — **do not restart to force this**.

---

## Reproducibility checklist

- [ ] Record git rev + `status.json` ts before idle probe
- [ ] Stock CompBench ids only; log `prompt_ids` list
- [ ] `not_equal_cat_blip: true` on every summary
- [ ] Separate out dir for N=32 / Idea B
- [ ] Append Read audits with `"run":"amplify_n32_ideaA"` or `"ideaB_volcano_overlay"`
- [ ] No fabricated plots/metrics; missing Read = fail-closed

## Go / no-go for scaling

| Gate | Go | No-go |
|------|----|-------|
| Start A1/B1 on laptop | flock free; Idea A not holding CUDA | concurrent with streams=6 A |
| Promote N=32 globally in main A | A1 Read lift clear **and** 5k quota met/paused | mid-flight throughput hit |
| Lane-B Kaggle | method proven on A1/B1; notebook self-contained ≥10h | GPU smoke / unproven flags |
| Equal-cat live | ≥2026-12-05 quota; noun Read bird/tin/volcano | any laptop BLIP-rr “beat 0.6135” claim |

---

## Files touched this turn

- `analysis/ML_CLUSTER_ACTION_PLAN_2026-12-03.md` (this file)
- `analysis/GPU_IDLE_QUEUE.md` (exact knobs; bird N=32 + Idea B volcano kept #1/#3)
- `analysis/READ_QUEUE_RANKING.{json,md}` (CPU ranking export)
- `configs/attribute_slots_overlay.json` (`shape_val:181` + `:180` alias)
- `src/massive_clear_feat_campaign.py` (`--prompt-ids`, `--overlay-json`, derive_slots expansions) — **not loaded by live PID until restart**
- `src/analyze_massive_clear_feat_clusters.py` (Read queue writer)
- `scripts/refresh_clear_feat_cluster_analysis.sh`
