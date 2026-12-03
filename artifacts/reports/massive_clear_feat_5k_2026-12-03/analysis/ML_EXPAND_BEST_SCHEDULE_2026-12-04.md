# ML expand-best schedule (non-interfering with Idea A 5k bank)

**Written:** 2026-12-04 (Asia/Tehran) · **ML Engineer** · `not_equal_cat_blip: true`  
**Live mainline:** `scripts/run_massive_clear_feat_watchdog.sh` → `flock -n /tmp/riml_massive_clear_feat.lock` + Idea **A**, **N=8**, **shortlist=8**, **streams=6**, **target 5000**, out `artifacts/reports/massive_clear_feat_5k_2026-12-03/`.  
**Measured snapshot:** `n_success` (train quota) **2112** / 5000 · val persistence **supported** (Tier A) · shape **metric–Read gap** (high Δ, FAIL-CLOSED Read) · H1 N=32 Read **9/15** vs N=8 **1/15** (**SUPPORTED** on frozen panel; separate outs still required on this host if not yet run).

**Hard rule:** Do **not** `kill` the process currently holding `/tmp/riml_massive_clear_feat.lock` (live Idea A). Idle GPU work uses the **same** flock non-blocking (`flock -n`); it runs only when that lock is free.

---

## 1. Campaign CLI (expand-relevant flags)

| Flag | Watchdog value | Expand-best value | Notes |
|------|----------------|-------------------|--------|
| `--idea` | `A` | `A` (amplify) or `B` (shape overlay) | B needs `--overlay-json` |
| `--n` | `8` | **`32`** | Distinct attempt keys `…\|N32` vs `…\|N8` |
| `--shortlist` | `8` | **`8`** | H2 falsified sl=4 for Tier A mean Δ |
| `--streams` | `6` | **`1`** | Volume lane stays 6 on mainline only |
| `--split` | `all` | `val` (micro) or `all` (panel) | Val-only micro-waves never count toward 5k |
| `--prompt-ids` | (full bank) | comma list | **Stock CompBench / GATE ids only** |
| `--max-prompts` | — | `2–3` (milestone micro) | Caps GPU steal time |
| `--target-successes` | `5000` | **`9999`** | Expand outs do not stop main quota logic |
| `--out` | main report dir | **separate subtree** under `amplify_n32/` | Never rewrite main `ledger.jsonl` |
| `--blip-device` | `cpu` | `cpu` | SD on CUDA; BLIP subprocess isolated |
| `--overlay-json` | — | Idea B only | Volcano / geometry aug |

Mainline queue already interleaves val (~1 val per 5 train attempts) and front-loads GATE + texture_val; expand-best **does not** modify that queue—it only adds **new** `N32` keys under separate `--out`.

---

## 2. Non-interference protocol

| Mechanism | Purpose |
|-----------|---------|
| `flock -n /tmp/riml_massive_clear_feat.lock` | Same lock as watchdog; expand run **fails fast** if Idea A holds GPU |
| Separate `--out` | `amplify_n32/*` ledgers; no collision with `A\|…\|N8` completion set |
| `scripts/run_agent_idle_probes.sh` `idle_armed` | GPU probes only if **train quota ≥ 5000** OR **`/tmp/riml_allow_idle_probes`** exists |
| **Do not** race watchdog 15s restart | While 5k active: prefer **milestone micro-waves** (≤3 val ids, ≤~4 min GPU) only after **pausing the watchdog loop** (not killing the live campaign child mid-prompt) |
| `nvidia-smi` guard (optional) | Before micro-wave: `utilization.gpu < 10%` and no foreign CUDA job |

**Operator pause (planned window, ≤15 min, does not kill flock holder):**

```bash
# 1) Stop watchdog only (leave running campaign alone if mid-prompt)
pkill -f 'run_massive_clear_feat_watchdog.sh' || true
# 2) Wait until flock free OR quota slice finishes (do not kill campaign PID)
while ! flock -n /tmp/riml_massive_clear_feat.lock true 2>/dev/null; do sleep 5; done
# 3) Run one expand wave below, then restart watchdog
touch /tmp/riml_allow_idle_probes   # optional: satisfies idle_armed for probes script
# … launch micro-wave or scripts/run_agent_idle_probes.sh a1 …
nohup scripts/run_massive_clear_feat_watchdog.sh >> artifacts/reports/massive_clear_feat_5k_2026-12-03/logs/watchdog.log 2>&1 &
rm -f /tmp/riml_allow_idle_probes
```

---

## 3. Resource estimates (RTX 4050 ~6 GB, measured)

| Arm | Wall / prompt | VRAM shape | Batch wall |
|-----|---------------|------------|------------|
| Idea A N=8 sl=8 s=6 | **~17 s** (status `last_wall_sec`) | SD FP16 + CLIP CPU | mainline throughput |
| Expand N=32 sl=8 s=1 | **~60–70 s** | same stack, 4× samples | 3 ids → **~3–4 min**; 20-id panel → **~22–25 min** |

CPU between waves: refresh ranking, Tier B Read, `src/massive_clear_feat_eval_persist.py` (no CUDA).

---

## 4. Target panels (worst val majors + shape FAIL-CLOSED)

**Tier B shape FAIL-CLOSED (metric–Read gap, pri=0):**  
`shape_val:8`, `shape_val:14` (high Tier A Δ, Read FAIL-CLOSED); gate `shape_val:83` (tin); `shape_val:181` (volcano, Tier A Δ≈0—Ideas **B** after N=32 geometry).

**Frozen H1 panel (20 ids):** `analysis/H1_N32_PANEL_2026-12-03.json` — color rare-noun + geometry; use for **full** expand after quota or long idle.

**Milestone micro-waves (val-only, rotate by quota):**

| Milestone `n_success` | Wave id | `--prompt-ids` (val, shape-first) | `--out` suffix |
|----------------------:|---------|-----------------------------------|----------------|
| **2500** | W01 | `shape_val:8,shape_val:14,shape_val:83` | `amplify_n32/MILESTONE_2500_SHAPE_VAL` |
| **3000** | W02 | `color_val:135,color_val:174,color_val:51` | `amplify_n32/MILESTONE_3000_COLOR_VAL` |
| **3500** | W03 | `shape_val:181` (N=32 A) then Idea **B** overlay | `amplify_n32/MILESTONE_3500_VOLCANO` + `ideaB_volcano_overlay/` |
| **4000** | W04 | `color_val:136,color_val:19,color_val:12` | `amplify_n32/MILESTONE_4000_COLOR_BIND` |
| **4500** | W05 | Top 3 **val** FAIL-CLOSED from refreshed `READ_QUEUE_RANKING.md` | `amplify_n32/MILESTONE_4500_DYNAMIC` |
| **5000** | W06 | Full H1 panel | `amplify_n32/READ_FAILCLOSED_WAVE` (via `run_agent_idle_probes.sh a1`) |

At each milestone **before** any GPU step (CPU-only, safe while mainline runs):

```bash
cd /home/ali/Documents/sharif_riml
scripts/refresh_clear_feat_cluster_analysis.sh   # if present
.venv/bin/python -u src/massive_clear_feat_eval_persist.py \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03
```

---

## 5. Exact GPU commands

### 5.1 First micro-wave (milestone **2500** or earliest free window) — **default first GPU command**

Shape val FAIL-CLOSED; does not starve bank (separate out, val-only, ≤3 prompts).

```bash
cd /home/ali/Documents/sharif_riml
OUT=artifacts/reports/massive_clear_feat_5k_2026-12-03/amplify_n32/MILESTONE_2500_SHAPE_VAL
mkdir -p "$OUT"
flock -n /tmp/riml_massive_clear_feat.lock .venv/bin/python -u src/massive_clear_feat_campaign.py \
  --split val --streams 1 --n 32 --shortlist 8 --idea A \
  --prompt-ids "shape_val:8,shape_val:14,shape_val:83" \
  --max-prompts 3 \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out "$OUT"
```

**Expected wall:** ~3–4 min exclusive CUDA.  
**Exit 75 / flock busy:** mainline still holds lock—retry after natural campaign slice ends + watchdog paused, or wait for quota **5000**.

### 5.2 Full H1 expand-best panel (post-5000 or long armed idle)

```bash
cd /home/ali/Documents/sharif_riml
scripts/run_agent_idle_probes.sh a1
# equivalent:
PANEL=$(python3 -c "import json; print(json.load(open('artifacts/reports/massive_clear_feat_5k_2026-12-03/analysis/H1_N32_PANEL_2026-12-03.json'))['prompt_ids_csv'])")
flock -n /tmp/riml_massive_clear_feat.lock .venv/bin/python -u src/massive_clear_feat_campaign.py \
  --split all --streams 1 --n 32 --shortlist 8 --idea A \
  --prompt-ids "$PANEL" \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03/amplify_n32/READ_FAILCLOSED_WAVE
```

**Expected wall:** ~22–25 min.  
Then (optional H2): `scripts/run_agent_idle_probes.sh a2-sl4`.

### 5.3 Milestone 3500 — volcano Idea B (after W03 N=32 on `shape_val:181`)

```bash
cd /home/ali/Documents/sharif_riml
flock -n /tmp/riml_massive_clear_feat.lock .venv/bin/python -u src/massive_clear_feat_campaign.py \
  --split val --streams 1 --n 32 --shortlist 8 --idea B \
  --prompt-ids "shape_val:181,shape_val:8,shape_val:14" \
  --overlay-json artifacts/reports/massive_clear_feat_5k_2026-12-03/configs/attribute_slots_overlay.json \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03/ideaB_volcano_overlay
```

**Expected wall:** ~4–6 min (3 ids). **Kill rule:** metric Δ↑ with wrong-object Read (cricket-style).

### 5.4 Background waiter (no steal until armed)

```bash
cd /home/ali/Documents/sharif_riml
nohup scripts/run_agent_idle_probes.sh wait-a1 \
  >> artifacts/reports/massive_clear_feat_5k_2026-12-03/logs/idle_probes.log 2>&1 &
```

Polls every **120 s**; runs full A1 only when quota **≥ 5000** or `/tmp/riml_allow_idle_probes`.

---

## 6. Success criteria (per wave)

| Tier | Metric | Pass | Falsify / kill |
|------|--------|------|----------------|
| **A** | BLIP-rr on panel / micro ids | Mean **Δ** lift ≥ **0.05** vs matched N=8 ledger row, **or** major_rate lift ≥ **0.10** on the same ids | N=32 Read PASS+SOFT ≤ N=8 **and** major_rate lift < **0.10** (H1 falsify) |
| **B** | Human/agent **Read** | Micro-wave: ≥ **1/3** shape val ids flip FAIL-CLOSED → PASS/SOFT; full panel: PASS+SOFT **> 9/15** and ≥ **2** additional geometry ids (`:8`, `:14`, `:156` family) | Read unchanged on ≥2/3 micro ids with Tier A Δ already high (metric lie) |
| **Bank** | Main `status.json` | `n_success` monotone toward **5000**; no manual edits to main ledger | Any expand run that blocks watchdog > **15 min** without restart |

**Shape-specific go:** On W01, **Read PASS+SOFT ≥ 1/3** on `{8,14,83}` **or** Tier A Δ improves ≥0.05 on `shape_val:8` with Read SOFT-PASS.  
**Not success:** Equal-cat BLIP-VQA **0.6135** (sealed; staging only).

Record outcomes in `analysis/IMPROVEMENT_ASSESSMENT_EXPAND_<wave>_2026-12-04.md` with before/after Read table and `git rev-parse --short HEAD`.

---

## 7. Go / no-go for scaling expand-best

| Condition | Decision |
|-----------|----------|
| Mainline `n_success` < **4500** and micro-waves pass Tier B on shape val | **Continue** milestone micro-waves only; keep N=8 volume |
| Full panel N=32 meets H1 pass | **Keep** N=32 for READ_FAILCLOSED queue; do **not** switch mainline to N=32 (throughput) |
| Idea B volcano wrong-object Read | **Kill** overlay permanently; stay Idea A on shape |
| Train quota ≥ **5000** | Run W06 + H2 + B1 via `run_agent_idle_probes.sh`; main watchdog exits naturally |

---

## 8. Reproducibility checklist

- [ ] Separate `--out` per wave; `LAUNCH_META.txt` via probe script or manual `git rev-parse` log  
- [ ] `attempt_key` contains `N32` (never overwrite `N8` keys in main out)  
- [ ] `not_equal_cat_blip: true` in all assessment notes  
- [ ] Compare Read against `H1_N8_BASELINE_FOR_ASSESSMENT_2026-12-03.json`  
- [ ] Restart watchdog after any pause-window expand  

---

## 9. Summary command index

| When | Command |
|------|---------|
| **First free GPU window (micro, shape val)** | §5.1 |
| Quota **5000** or `touch /tmp/riml_allow_idle_probes` | `scripts/run_agent_idle_probes.sh a1` (§5.2) |
| Automated wait | `scripts/run_agent_idle_probes.sh wait-a1` (§5.4) |

**Disclosure:** BLIP-rr diagnostics only. Val persistence on Tier A does not imply Read transfer or Equal-cat beat of **0.6135**.