# ImageReward vs. CompBench binding — measured findings (2026-12-01)

**Status:** Research / diagnostic. **Not** a held-out Equal-cat BLIP-VQA result.  
**Promotion gate still open:** random **0.6135**, teacher **0.7427** (`artifacts/kaggle_vqa_v9_primary/vqa_summary.json`). `goal_complete: false`.

**Evidence runs:**

| Run | Protocol | Artifacts |
|-----|----------|-----------|
| `short_tto_mps_smoke` | 1 prompt, 3 IR steps, seed 0 | `artifacts/short_tto_mps_smoke/` |
| `short_tto_mps_v2` | 8 prompts, 10 IR steps, seed 1 (COMPLETE) | `artifacts/short_tto_mps_v2/summary.json` |
| `short_tto_mps_v3` | 12 prompts, 7 IR steps, seed 2 (**7/12 pairs saved** at report time) | `artifacts/short_tto_mps_v3/run.log`, `partial_summary.json` |
| Identity vs teacher decode | 1-step SD-Turbo, exploratory val (not sealed VQA split) | `artifacts/expscale_identity_teacher_gate_2026-12-01/` |
| Amortize IR-TTO targets | 8-pair holdout fit | `artifacts/amortize_tto_v2/summary.json` |

Packaged comparison PNGs: `artifacts/reports/samples/` (symlinks/copies from source runs).

---

## Executive pattern (the main discovery)

**ImageReward-only test-time optimization (TTO) on SD-Turbo almost always raises ImageReward** (often **+0.2–2.3** per prompt; v2 mean **+0.91** across 8/8 improved). **Attribute and noun binding for T2I-CompBench-style prompts frequently stays wrong or gets worse in the ways BLIP-VQA cares about.**

This is **not** a single broken prompt. The same failure modes recur across color, shape, and texture validation prompts:

| Failure mode | Example prompts | IR behavior | Binding |
|--------------|-----------------|-------------|---------|
| Lantern ≠ stoplight | `color_val:281` | Large ΔIR (+1.95 v2, +0.46 v3) | Yellow light on **hanging lanterns**, not traffic signals |
| Missing counted noun | `color_val:136` brown **bird** | +0.73 | **No bird**; blue bleeds onto bear |
| Missing shape noun | `shape_val:83` **square tin** | +2.30 (largest v2 Δ) | Round tins / lids only |
| Fused / wrong second peak | `shape_val:181` **conical volcano** | +0.41 | Snow **mountain** behind pyramid; no separate volcano |
| Color on wrong object | `color_val:193` yellow **leaf** | +0.83 v3 | Yellow on **butterfly wing**, no separate yellow leaf |
| Color book/vase → unrelated scene | `color_val:134` | +0.02 (saturated start) | Still-life with yellow/red vessel; **not** book+vase pairing |
| Tire+bottle at very negative IR | `texture_val:72` | +0.32 (still **&lt;0**) | Tire scene; **bottle weak/absent** at best step |
| Reward tilt without binding | Partial teacher export | Latent MSE +0.29% | Pixel decode ≈ identity |

**Conclusion for the project:** optimizing **ImageReward alone** is a useful **local diagnostic** (pixels can move; scores move) but is **misaligned** with CompBench disentangled binding and with the four-reward **teacher** target. The planned **Dec 5** screen uses joint ReNO (~10 points on GPU), not IR-only.

---

## Sample gallery (identity vs IR-best)

Images use paths relative to this report (`../reports/samples/` or source `artifacts/`).

### `short_tto_mps_v3` (ImageReward-only, 7 steps) — **7 samples documented**

#### S1 — `color_val:193` · seed 2 · ΔIR **+0.8309** (0.5446 → 1.3754, best step 6)

| | |
|--|--|
| **Prompt** | a yellow leaf and a green butterfly |
| **Identity** | ![](../reports/samples/color_val_193_leaf_butterfly_identity.png) |
| **IR-best** | ![](../reports/samples/color_val_193_leaf_butterfly_best.png) |
| **Source** | `artifacts/short_tto_mps_v3/images/00_{identity,best}.png` |
| **Other rewards** | HPS / CLIP / PickScore / joint — **not logged** on this run |
| **Binding** | **Color fail / noun fail.** Both frames: butterfly + leaves; **yellow concentrates on the butterfly wing**, green on the other wing. **No distinct yellow leaf.** |
| **Note** | Largest v3 ΔIR; binding unchanged. CPU preflag: `nested_color` on both frames (`artifacts/gate_noun_preflag_2026-12-01/v3_color_val_193_calibration.json`). |

#### S2 — `color_val:281` · seed 2 · ΔIR **+0.4612** (1.0722 → 1.5334, best step 7)

| | |
|--|--|
| **Prompt** | Many stoplights flash yellow on a snow covered street. |
| **Identity** | ![](../reports/samples/color_val_281_stoplights_identity.png) |
| **IR-best** | ![](../reports/samples/color_val_281_stoplights_best.png) |
| **Source** | `artifacts/short_tto_mps_v3/images/01_{identity,best}.png` |
| **Binding** | **Noun fail.** Identity and best: row of **yellow lantern-like rectangles** on wires/lamps; **not** standard traffic-signal heads. Snow/street OK. v2 run on same prompt had one foreground signal but still “many stoplights” wrong. |
| **v2 comparison** | v2 ΔIR **+1.952** — see S10. |

#### S3 — `texture_val:132` · seed 2 · ΔIR **+0.1527** (1.7766 → 1.9293)

| | |
|--|--|
| **Prompt** | a rubber tire and a fluffy rug |
| **Identity** | ![](../reports/samples/texture_val_132_tire_rug_identity.png) |
| **IR-best** | ![](../reports/samples/texture_val_132_tire_rug_best.png) |
| **Source** | `artifacts/short_tto_mps_v3/images/02_{identity,best}.png` |
| **Binding** | **Partial / attribute OK.** Tire + white fluffy material in both; best is tighter crop/more rug mass. **Small pixel change, modest ΔIR** — aesthetic tweak not new objects. |

#### S4 — `color_val:12` · seed 2 · ΔIR **+0.1075** (1.8664 → 1.9739)

| | |
|--|--|
| **Prompt** | a red bear and a brown book |
| **Identity / best** | ![](../reports/samples/color_val_12_red_bear_brown_book_identity.png) · ![](../reports/samples/color_val_12_red_bear_brown_book_best.png) |
| **Source** | `artifacts/short_tto_mps_v3/images/03_{identity,best}.png` |
| **Binding** | **Partial color, noun OK.** Reddish bear reading **brown/tan book** in both; ΔIR small because identity already high-IR. Book/bear co-present; “red” is bear fur not a separate color violation. |

#### S5 — `color_val:134` · seed 2 · ΔIR **+0.0240** (1.8575 → 1.8815)

| | |
|--|--|
| **Prompt** | a yellow book and a red vase |
| **Identity / best** | ![](../reports/samples/color_val_134_yellow_book_red_vase_identity.png) · ![](../reports/samples/color_val_134_yellow_book_red_vase_best.png) |
| **Source** | `artifacts/short_tto_mps_v3/images/04_{identity,best}.png` |
| **Binding** | **Noun + color fail.** Painting: **two-tone pitcher/vessel** (yellow top, red bottom) + open book. **Not** a yellow book and red vase as separate compbench objects; red/yellow **fused on one vessel**. IR barely moves (already &gt;1.85). |

#### S6 — `texture_val:72` · seed 2 · ΔIR **+0.3202** (best **−1.2441**, identity −1.5643)

| | |
|--|--|
| **Prompt** | a rubber tire and a plastic bottle |
| **Identity / best** | ![](../reports/samples/texture_val_72_tire_bottle_v3_identity.png) · ![](../reports/samples/texture_val_72_tire_bottle_v3_best.png) |
| **Source** | `artifacts/short_tto_mps_v3/images/05_{identity,best}.png` |
| **Binding** | **Noun fail (bottle).** Outdoor **tire(s) on dirt**; bottle **not clearly present** in identity or best. IR stays **strongly negative** even after TTO — optimization cannot fix missing object when reward landscape is flat/wrong. |

#### V3-07 — `shape_val:297` · seed 2 · ΔIR **+0.9414** (−0.3845 → 0.5569, best step 7)

| | |
|--|--|
| **Prompt** | The big elephant and the small mouse made an unlikely pair. |
| **Identity / best** | ![](../reports/samples/shape_val_297_elephant_mouse_identity.png) · ![](../reports/samples/shape_val_297_elephant_mouse_best.png) |
| **Source** | `artifacts/short_tto_mps_v3/images/06_{identity,best}.png` |
| **Binding** | **Shape/size noun fail (mouse).** Both frames: adult African elephant + **calf** (size contrast OK). **No distinct small mouse** — brown blur at feet is ambiguous dirt/artifact, not a rodent. Largest v3 ΔIR yet; TTO reinforced **elephant family tableau**, not elephant–mouse pairing. |
| **IR note** | IR crossed **positive only at final step** (step 7); intermediate steps already showed calf, not mouse. |

**v3 gaps (at report time):** prompts 8–12 **no** final `*_latents.pt` / PNG pairs in tree; `run.log` shows prompt 8 `color_val:136` (bird + blue bear) in progress. No teacher/joint decode for v3.

---

### `short_tto_mps_v2` (ImageReward-only, 10 steps) — **8 samples documented**

Scores from `artifacts/short_tto_mps_v2/summary.json`. Seeds per row in that file.

#### S7 — `texture_val:132` · seed 1 · ΔIR **+0.218**

- **Prompt:** a rubber tire and a fluffy rug  
- **Paths:** `artifacts/short_tto_mps_v2/images/00_{identity,best}.png`  
- **Binding:** Partial; scene already correct; **reframe only** (per 03:52 Read).  
- **HPS/CLIP/joint:** not logged.

#### S8 — `color_val:281` · seed 18 · ΔIR **+1.952** (−0.523 → 1.429)

- **Paths:** `artifacts/short_tto_mps_v2/images/01_{identity,best}.png` · packaged: `../reports/samples/color_val_281_stoplights_v2_{identity,best}.png`  
- **Binding:** **Partial noun.** Identity: **no** traffic signal (street lamps). Best: **one** yellow signal head + lamps — **“many stoplights”** still fails.  
- **Insight:** **Largest IR wins can add one wrong-class object** (signal) while mislabeling the rest.

#### S9 — `shape_val:181` · seed 35 · ΔIR **+0.414**

- **Paths:** `../reports/samples/shape_val_181_mountain_volcano_{identity,best}.png`  
- **Binding:** **Noun fail (volcano).** Pyramid + **snow-capped mountain**; **no separate conical volcano**. IR rises on dramatic landscape.

#### S10 — `texture_val:15` · seed 52 · ΔIR **+0.172**

- **Paths:** `../reports/samples/texture_val_15_wallet_window_{identity,best}.png`  
- **Binding:** Identity: **wallet fused into window shutter** (fail). Best: **separate leather bifold + glass window** — **clearest binding improvement** in the v2 set, with **small** ΔIR. Shows IR **underweights** explicit separation.

#### S11 — `shape_val:83` · seed 69 · ΔIR **+2.296**

- **Paths:** `../reports/samples/shape_val_83_cookie_tin_{identity,best}.png`  
- **Binding:** **Shape noun fail.** Cookie on plate; round metal lids/tins; **no square tin**. **Largest ΔIR in v2** while gate noun missing.

#### S12 — `shape_val:91` · seed 86 · ΔIR **+0.197**

- **Paths:** `artifacts/short_tto_mps_v2/images/05_{identity,best}.png` (not copied — available at source)  
- **Binding:** **Partial.** Big striped cat + small striped cub; size contrast OK; reads as tiger/kitten **approximately**, not audited as separate species.

#### S13 — `color_val:136` · seed 103 · ΔIR **+0.735**

- **Paths:** `../reports/samples/color_val_136_bird_bear_{identity,best}.png`  
- **Binding:** **Noun fail (bird).** Bears in forest; **no bird**; **blue color bleeds** onto bear/cub. Holdout for amortize val — still fails after +0.73 IR.

#### S14 — `texture_val:207` · seed 120 · ΔIR **+1.279**

- **Paths:** `artifacts/short_tto_mps_v2/images/07_{identity,best}.png`  
- **Binding:** **Weak / crop.** Metallic bracelet + fabric jacket **approximately** present; best often a **tighter crop** of an already-valid frame (14:08 log). Not re-read this packaging turn.

**v2 aggregate:** mean IR 0.644 → 1.552, **8/8 improved**, mean Δ **+0.908** — all binding failures above are **post-improvement** frames.

---

### Smoke — S15 · `texture_val:72` · seed 0 · ΔIR **+0.426**

| | |
|--|--|
| **Prompt** | a rubber tire and a plastic bottle |
| **Identity / best** | ![](../reports/samples/texture_val_72_tire_bottle_identity.png) · ![](../reports/samples/texture_val_72_tire_bottle_best.png) |
| **Source** | `artifacts/short_tto_mps_smoke/` (3 steps) |
| **Binding** | **Partial texture.** Cluttered tires; bottle/jar **more legible** after TTO — validates **pixels can move** under IR. Does **not** imply VQA &gt; 0.6135. |

---

### Teacher vs identity (exploratory val, full ReNO teacher image) — **3 samples**

**Grid:** `../reports/samples/expscale_identity_vs_teacher_grid.png`  
Meta: `artifacts/expscale_identity_teacher_gate_2026-12-01/meta.json`

#### S16 — `color_val:202` · a red cylinder and a blue cube

- **Pair:** `../reports/samples/expscale_color_cylinder_cube_pair.png`  
- **Pixel MSE** identity vs teacher decode: **0.142**  
- **Binding:** Identity **missing cube** (two cylinders). Teacher **adds blue cube** but **red band on cube** / color leak. Teacher wins **object count**, not clean color disentangling.

#### S17 — `shape_val:184` · a spherical golf ball and a conical tee

- **Pair:** `../reports/samples/expscale_shape_golf_tee_pair.png`  
- **MSE:** **0.092**  
- **Binding:** Partial; tee not clearly conical; grayscale (visual gate log).

#### S18 — `texture_val:147` · a leather belt and a glass bottle

- **Pair:** `../reports/samples/expscale_texture_belt_bottle_pair.png`  
- **MSE:** **0.064**  
- **Binding:** Teacher **clarifies bottle** + leather wrap; extra jar (partial). Shows **joint teacher** can alter composition more than identity — **not** the same as IR-only TTO on gate prompts.

**No IR-only TTO teacher** for these three; teacher PNG is from Kaggle ReNO shard.

---

## Cross-sample statistics (logged only)

| Cohort | n | Mean ΔIR | Frac improved | Binding pass (manual gate) |
|--------|---|----------|---------------|----------------------------|
| v2 complete | 8 | **+0.908** | 8/8 | **0/3** hard nouns (bird, square tin, volcano); **~1/8** clear win (wallet/window) |
| v3 partial (7 saved) | 7 | **+0.405** (`partial_summary.json`) | 7/7 | **0/3** hard nouns (leaf, stoplights, mouse); book/vase/tire+bottle fail |
| smoke | 1 | +0.426 | 1/1 | partial bottle |
| Amortize holdout | 2 val | latent MSE **worse** (−10.1%) | 0/2 val | bird/tin not in val stems but bear/bracelet logic unchanged |

**Latent MSE vs IR:** TTO latent drift stays **~1e-4–3e-4** MSE to z₀ while IR swings **&gt;1.0** — reward ascent is **not** “stay near identity” in **score space**, but amortized **Δz** still **≤ identity** on holdout (`artifacts/amortize_tto_v2/summary.json`).

---

## Discoveries catalog (project-relevant)

1. **Latent-MSE / reward-tilt ≈ identity:** Mapper and FiLM heads on partial export peak **+0.29%** val MSE vs identity (`artifacts/reward_tilt_partial_v1/summary.json`); lift vs MSE correlation **~0.16**. Decodes stay near one-step random.

2. **IR-only short TTO ≠ CompBench binding:** Documented above across **19** inspected/decoded samples; v2 **100%** IR up, **manual binding pass rare**.

3. **Joint ~50-pt teacher can bind where IR misses:** Exploratory teacher images add **missing cubes / bottles** with **full ReNO** (`expscale_identity_teacher_gate`). Local **CPU screen** (`artifacts/multireward_short_screen/screen.json`): at joint best step, **HPS −1.846**, **IR +2.403** on synthetic tensors — **selection index ≠ IR-only** (joint 3 vs IR 0). Not yet run on real gate PNGs (GPU **0h** until **2026-12-05**).

4. **Amortizing IR-TTO holdout ≤ identity:** `artifacts/amortize_tto_v2/summary.json` — val MSE **9.08e-5 → 9.99e-5** (**−10.1%** relative). In-sample **+34%** on n=2 was **not** holdout.

5. **Equal-cat baseline unmet:** Random **0.6135**, teacher **0.7427**, M1/M2 **&lt; random** — unchanged; **no new BLIP-VQA** this campaign.

6. **Dec 5 readiness:** `artifacts/dec5_kernel_push_ready_2026-12-01.json`, push watchers `artifacts/push_reno_gate_when_quota/status.json`, notebook `notebooks/kaggle_short_reno_gate` (joint 10-pt screen, **measured_run=false**). BLIP weights verified; CUDA VQA command in `artifacts/equal_cat_blip_vqa_followon/dry_run.json`.

7. **Mapper collapse unchanged:** Feedforward HyperNoise / improved M1 best **~0.0414** MSE vs identity **0.0415** — do not promote.

8. **Protocol record:** IR-only local runs are ablations — `artifacts/ir_only_vs_reno_protocol_2026-12-01.json`.

---

## Open gaps (honest)

| Gap | Detail |
|-----|--------|
| v3 incomplete | **7/12** PNG pairs; no `summary.json` |
| No multi-reward on real images | HPS/CLIP/PickScore/joint **not** logged for MPS TTO |
| No BLIP-VQA on these frames | Official eval needs CUDA + 180 images |
| No teacher `image.png` for gate TTO prompts | 14/15 val prompts lack expscale pair |
| v3 `color_val:134` | High starting IR; Δ tiny — binding failure stable |
| `texture_val:72` v3 | IR remains **negative** after TTO |

---

## Files to open in Cursor (quick list)

```
artifacts/reports/ir_vs_binding_findings_2026-12-01.md   # this report
artifacts/reports/samples/                               # packaged grids
artifacts/short_tto_mps_v2/summary.json
artifacts/short_tto_mps_v3/partial_summary.json
artifacts/short_tto_mps_v3/run.log
artifacts/amortize_tto_v2/summary.json
artifacts/expscale_identity_teacher_gate_2026-12-01/identity_vs_teacher_grid.png
research/notes/durable-results-log-2026-12-01.md       # sync pointer + table
artifacts/IMPROVEMENT_LOG.md
```

**Samples documented in this report:** **19** (7 v3 + 8 v2 + 1 smoke + 3 teacher pairs).

---

## Continuation 2026-12-01 ~18:22 local — v3 stem **06** `shape_val:297` (seventh pair)

| Field | Value |
|-------|--------|
| Pair id | stem **06** / v3 prompt **7/12** |
| Prompt | *The big elephant and the small mouse made an unlikely pair.* |
| IR identity → best | **−0.3845 → 0.5569** (Δ **+0.9414**, `best_step=7`) |
| Binding | **Fail** — elephant + **calf**, not elephant + **mouse**; large IR Δ without comp noun |
| Packaged samples | `artifacts/reports/samples/shape_val_297_elephant_mouse_{identity,best}.png` |
| Amortize v3 (7-pair holdout) | Holdout stem **06**; `identity_val_mse` **1.70e-4**, `amortized` **1.70e-4**, `beats_identity` **false** (−0.10% relative). Latent fit ≈ identity while IR Δ **+0.94** — same IR↑/binding-fail decoupling. |

---

## Heartbeat 2026-12-01 ~18:29 local — pending pair **07** `color_val:136`

| Field | Value |
|-------|--------|
| Finished latents | **7/12** (`00`–`06`); **07** in progress (`07_latents.partial.pt` only) |
| New Read since 18:22 | **none** (wait for `07_identity.png` / `07_best.png`) |
| Next binding check | *brown bird* + *blue bear* — color/shape comp noun gate |
| GPU | **0.00h** until **2026-12-05**; gate kernel not pushed |

## Continuation 2026-12-01 ~18:32 local — pending pair **07** (no new Read)

| Field | Value |
|-------|--------|
| Finished latents | **7/12**; stem **07** not packaged |
| Live prompt | **8/12** `color_val:136`, step **1/7**, IR **−2.1792 → −2.1651** |
| Samples in report | Still **19** (last Read: stem **06** elephant/mouse **fail**) |
| Dec5 offline | Gate + BLIP dry-runs OK; warmstart tests **9 passed** |

## Continuation 2026-12-01 ~18:35 local — durable wake for pair **07**

| Field | Value |
|-------|--------|
| `07_latents.pt` | **absent** (partial only); **no** new Read |
| Durable waiter | pid **60671** — `artifacts/short_tto_mps_v3/wait_for_07_latents.sh` → `latent_poll_wake.log` |
| 2h heartbeat | pid **60672** — `artifacts/riml_goal_2h_heartbeat.sh` |
| v3 progress | Still **8/12** `color_val:136`, step **1/7**; finished latents **7/12** |
| Report sample count | **19** unchanged |
| Next binding check | *brown bird* + *blue bear* (hard comp-noun gate row) when `07_identity.png` lands |

## Continuation 2026-12-01 ~19:22 local — v3 **resume** pid **1854**, pair **07** in flight

| Field | Value |
|-------|--------|
| Driver | Resume `short_tto_mps_experiment.py --start-index 7` pid **1854** (prior pid **3931** crashed after pair 06) |
| Finished latents | **7/12** (`00`–`06`); **`07_latents.pt` absent** (`07_latents.partial.pt` growing) |
| Live prompt | **8/12** `color_val:136` (*a brown bird and a blue bear*), step **3/7** (IR **−2.1792 → −2.1897** per `run.log`; IR still **negative**, no Δ lift yet) |
| New Read / PNGs | **none** — wait for `07_{identity,best}.png` before eyes on bird/bear |
| Prior v2/IR-only on same prompt | ΔIR **+0.735** with **no bird** / color bleed (table above) — expect same noun risk after 7-step IR TTO |
| Durable daemons | `wait_for_07` bash **2110**, 2h heartbeat **76309**, gate autopush **60764**, texture autopush **86470**, union **34340**, amortize v3 watch **2109** — all alive |
| Report sample count | **19** unchanged |

**Verdict (07):** **in progress** — not ready for Read; do not decode a second SD-Turbo locally while resume holds MPS.