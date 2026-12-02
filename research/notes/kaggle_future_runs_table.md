# Future Kaggle notebooks / runs (consolidated)

Updated 2026-11-23. Prefer **one notebook per workload** with **periodic checkpoints + resume**, not one kernel per trial/shard.

Mount layout on current Kaggle images: `/kaggle/input/datasets/<owner>/<slug>/`.

Accounts: **primary** `alinikkhah2001`, **secondary** `alinikkhahiyan`. Dual-GPU when both free.

---

## Design rule (replaces sharded one-off trials)

| Old pattern | New pattern |
|-------------|-------------|
| 9 separate mapper kernels (trial 0…8) | **1** `mapper-sweep-all` notebook: loop trials in order, save `last.pt` / `best.pt` / `snapshots/step-*` each epoch (already supported by `mapper_sweep`), write `metrics.json` per trial, **resume** from last incomplete trial if session dies |
| Teacher shard 0/1 of 2 | Done; do **not** re-shard unless regenerating data |
| Path sweeps as many kernels | **1 kernel per path** (or 1 multi-path runner), checkpoint inside the path runner |

Resume identity must stay: same config hash, export hash, code hash (existing `mapper-resume-v1`).

---

## Master table — what still needs to run

| # | Notebook (slug idea) | Account | GPU? | Inputs (datasets) | What it does | Checkpoints / outputs | Depends on | Est. session |
|---|----------------------|---------|------|-------------------|--------------|----------------------|------------|--------------|
| **D0** | *(done)* export datasets | both | no | local upload | `mapper-real-export-v1` train/val safetensors | dataset only | teacher merge | — |
| **M1** | `mapper-sweep-all-v1` | primary *(or split remaining with secondary)* | **GPU** | `mapper-real-export-v1` | Run **all remaining** M1/M2/M3 trials from `configs/mapper_sweep_real.json` in one session; skip trials that already have `status=complete` artifacts | per-trial `best.pt`, `last.pt`, `snapshots/`, `metrics.json`; final `sweep_summary.json` | D0 | ~30–90 min for leftover trials (observed ~3–5 min/trial) |
| **M2** | `mapper-select-cpu` *(local OK)* | CPU / either | no | M1 outputs | Select per-kind by **min val latent MSE** → `selection.json` | selection JSON + sha256 | M1 complete for each kind | minutes |
| **H1** | `heldout-images-v1` | primary | **GPU** | merged teacher + export + **selection** + SD-Turbo pins | Decode identity / teacher / M1 / M2 / M3 images on held-out prompts | image dirs + manifest join | M2 | ~1–3 h (model load dominated) |
| **V1** | `heldout-blip-vqa-v1` | primary | **GPU** (or CPU if fits) | H1 images + CompBench/BLIP pins | Official Disentangled BLIP-VQA by category; recovery gate | category scores JSON | H1 | ~1–4 h |
| **R1** | `main-results-assemble` | CPU / either | no | V1 + latency/memory artifacts | Fill `main_results` evidence; no invented numbers | `main_results*.json` | V1 | minutes |
| **P2** | `research-path2-real-all` | secondary | **GPU** | export | Path 2 frequency sweep (`path2_sweep.json`, up to 21 trials) with in-notebook checkpoint/resume | path2 `best.pt` / metrics | D0 (accept waits on V1) | multi-hour if full matrix |
| **P3** | `research-path3-real-all` | primary or secondary | **GPU** | export | Path 3 adaptive refinement (4 trials) + checkpoints | path3 metrics | D0 | ~1–2 h |
| **P4** | `research-path4-real-all` | secondary | **GPU** | export | Path 4 geometry branches (`baseline`→`radial`/`trust`/`combined`) + checkpoints | path4 metrics | D0 | ~1–2 h |
| **P5** | `research-path5-real-all` | primary or secondary | **GPU** | export | Path 5 mixture sweep (5 trials) + checkpoints | path5 metrics | D0 | ~1–2 h |
| **P1a** | `research-path1-sidecar` | either | GPU/CPU | export + token snapshot | Build token sidecar for Path 1 | sidecar dataset/kernel output | D0 | ~30–90 min |
| **P1b** | `research-path1-real-all` | either | **GPU** | export + sidecar | Path 1 routing trial(s) + checkpoints | path1 metrics | P1a | ~1–2 h |
| **PA** | `path-accept-vqa` | primary | **GPU** | selected path ckpts + H1 protocol | Path acceptance VQA vs identity/teacher/M1–M3 | path VQA JSON | V1 + path selects | ~1–3 h |
| **F1** | *(local)* LaTeX / figures | local | no | all JSON above | Regen plots; fill report boxes; recompile path-1…5 | PDF/PNG | R1 / PA | ongoing |

---

## Already done / in flight (do not re-create as shards)

| Item | Status |
|------|--------|
| Teacher shards → 1260 merge + export | **Done** |
| Dual-account export datasets | **Done** |
| Mapper trial 0 (M1 w16), 1 (M1 w32) | **COMPLETE** locally under `artifacts/mapper_real_trials/` |
| Mapper trial 2, 3 | **COMPLETE** on Kaggle (download if not local yet) |
| One-kernel-per-trial builders for 4…8 | **Superseded** by M1 consolidated notebook — keep builds only as fallback |

---

## Suggested dual-account schedule (after consolidating)

```text
PRIMARY GPU                          SECONDARY GPU
─────────────────                    ─────────────────
M1 mapper-sweep-all (finish 4–8)     P4 path4-real-all  (or P2)
        ↓
H1 heldout-images                    P2 / P3 / P5 as slots free
        ↓
V1 BLIP-VQA                          P1 sidecar → P1 trial
        ↓
PA path-accept-vqa                   (idle / CPU probes)
```

Local CPU anytime: **M2 select**, **R1 assemble**, **F1 figures**, report fill (empty slots until V1).

---

## Checkpoint contract (every long GPU notebook)

1. Save `last.pt` + `checkpoint.json` (sha256) at least **every epoch** (mapper already does; paths should match).
2. Keep immutable `snapshots/step-*` (mapper already retains a few).
3. On start: if resume mount / working artifact present and identity matches → continue; else start clean.
4. Never claim VQA/Main Results from incomplete or wall-stopped runs unless explicitly accepted.
5. One notebook may train many trials, but **selection stays validation MSE only** (no VQA in the loop).

---

## Out of scope unless reopened

- Re-running secondary teacher resume / new teacher shards  
- Synthetic CPU smokes as CompBench evidence  
- Inventing FID/VQA/latency numbers  
- Jira/OKR writes without draft+approval


---

## Blockers vs what can run without latest mapper outputs

**Hard blockers (need finished mapper selection / later stages):**

| Work | Blocked until |
|------|----------------|
| M2 selection JSON (full M1+M2+M3) | At least one complete trial per kind (m1/m2/m3) with `metrics.json`+`best.pt` |
| H1 held-out images | Full selection JSON for m1, m2, m3 |
| V1 BLIP-VQA | H1 images |
| R1 Main Results numbers | V1 (+ latency artifacts) |
| PA path-acceptance VQA | V1 protocol + selected path checkpoints |

**Not blocked by current/latest mapper trial outputs (can schedule now):**

| Work | Why unblocked | Caveat |
|------|---------------|--------|
| Path 2 / 3 / 4 / 5 **training** on export | Only needs `mapper-real-export-v1` | Acceptance/VQA still waits; do not treat path CPU/GPU val-MSE as Main Results |
| Path 1 sidecar prep | Needs export (+ token snapshot inputs) | Trial needs sidecar |
| Remaining mapper trials 5–8 (or consolidated sweep) | Independent trials; only share GPU quota/slots | Prefer one resume notebook |
| Local figures / LaTeX polish / lit notes | No Kaggle dependency | Leave numeric boxes TBD |
| Download COMPLETE trial 2/3/4 artifacts | Already finished on Kaggle | Ops only |

**Soft blockers (quota / concurrent session limits, not data):**
- Max concurrent GPU batch sessions per account (historically 2) — do not starve Main Results path.
- Weekly GPU hours (primary/secondary ~30h each).

---

## Can Kaggle auto-run at a specific hour?

### Built-in Kaggle scheduler (UI: Settings → “Schedule a notebook to run”)
- **Frequencies:** daily / weekly / monthly, **or** when an attached dataset updates (≤1×/day).
- **No exact clock time** (no “run at 03:00”).
- **Important limit:** scheduled runs are historically **CPU-only (no GPU/TPU)**. Do **not** rely on the built-in scheduler for mapper/path/held-out GPU work.
- Caps: limited number of scheduled notebooks; schedules expire after ~**10** runs then must be reset.

### Exact-hour + GPU “continue the job”
Use **external cron** (Mac `launchd`/crontab, or Cursor Automation) that at hour *H*:
1. Refreshes primary OAuth / uses secondary `KGAT` token.
2. `kaggle kernels push -p <notebook_dir>` (or MCP `save_notebook` / `create_notebook_session`) to start/resume.
3. Polls `kernels status` until COMPLETE/ERROR; on wall-stop, next cron hit **resumes from checkpoint dataset/output**.

That is the workable pattern for “run at 2am and continue.” Built-in Kaggle schedule alone cannot do GPU + exact hour.
