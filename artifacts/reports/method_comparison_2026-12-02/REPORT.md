# Method comparison report — binding selection aids

_Generated 2026-12-02T14:26:01.406747+00:00_

**Equal-cat Disentangled BLIP-VQA > 0.6135 is still unmet** (Kaggle GPU 0h until 2026-12-05). Numbers below are **local binding probes** (CLIP noun-min / BLIP slot-product), not the official 180 Equal-cat protocol.

## Methods (same N-seed pool)

| Method | Selection rule |
|--------|----------------|
| identity | seed k=0 decode |
| CLIP-full BoN | argmax CLIP(image, full prompt) |
| noun-min BoN | argmax min_i CLIP(image, slot_i) |
| BLIP-rr BoN | noun-min shortlist → argmax BLIP yes-product over slots |

## Headline

- Fresh multi-method pool (**12** prompts): BLIP-rr mean Δ **+0.331**, frac↑ **0.92**; noun-min mean Δ **+0.173**
- Train subset (9): mean Δ **+0.320**
- Eval subset (3): mean Δ **+0.364**
- Gate-15 BLIP-rr archive: mean Δ **+0.362**, **93%**↑
- Gate-15 noun-min CLIP: mean Δ **+0.032**, 15/15↑ (`../noun_min_bon_gate15_merged_2026-12-02/`)

## Plots

### method_blip_products

![method_blip_products](figures/method_blip_products.png)

### blip_rr_delta_vs_id

![blip_rr_delta_vs_id](figures/blip_rr_delta_vs_id.png)

### train_vs_eval_mean_delta

![train_vs_eval_mean_delta](figures/train_vs_eval_mean_delta.png)

### eval_archive_deltas

![eval_archive_deltas](figures/eval_archive_deltas.png)

### gate15_blip_rr_deltas

![gate15_blip_rr_deltas](figures/gate15_blip_rr_deltas.png)

## Side-by-side grids (fresh runs)

### `color_train:bench_car` [train/color]

Prompt: *a green bench and a red car*

Slots: `['green bench', 'red car']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.302 | 0.217 | 0.073 |
| CLIP-full | 5 | 0.364 | 0.268 | 0.945 |
| noun-min | 7 | 0.352 | 0.290 | 0.873 |
| BLIP-rr | 5 | 0.364 | 0.268 | 0.945 |

![grid](samples/color_train_bench_car_methods_grid.png)

### `color_train:dog_horse` [train/color]

Prompt: *a brown dog and a blue horse*

Slots: `['brown dog', 'blue horse']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.291 | 0.248 | 0.007 |
| CLIP-full | 3 | 0.333 | 0.236 | 0.833 |
| noun-min | 4 | 0.311 | 0.250 | 0.744 |
| BLIP-rr | 3 | 0.333 | 0.236 | 0.833 |

![grid](samples/color_train_dog_horse_methods_grid.png)

### `shape_train:tiara_bracelet` [train/shape]

Prompt: *a diamond tiara and a round bracelet*

Slots: `['diamond tiara', 'round bracelet']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.348 | 0.260 | 0.546 |
| CLIP-full | 7 | 0.349 | 0.264 | 0.557 |
| noun-min | 1 | 0.327 | 0.286 | 0.869 |
| BLIP-rr | 1 | 0.327 | 0.286 | 0.869 |

![grid](samples/shape_train_tiara_bracelet_methods_grid.png)

### `shape_train:sign_trophy` [train/shape]

Prompt: *a pentagonal warning sign and a pyramidal trophy*

Slots: `['pentagonal warning sign', 'pyramidal trophy']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.324 | 0.261 | 0.569 |
| CLIP-full | 1 | 0.340 | 0.295 | 0.696 |
| noun-min | 1 | 0.340 | 0.295 | 0.696 |
| BLIP-rr | 6 | 0.330 | 0.281 | 0.937 |

![grid](samples/shape_train_sign_trophy_methods_grid.png)

### `texture_train:gloves_teddy` [train/texture]

Prompt: *rubber gloves and a fluffy teddy bear*

Slots: `['rubber gloves', 'fluffy teddy bear']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.313 | 0.247 | 0.786 |
| CLIP-full | 6 | 0.321 | 0.240 | 0.695 |
| noun-min | 1 | 0.312 | 0.250 | 0.536 |
| BLIP-rr | 0 | 0.313 | 0.247 | 0.786 |

![grid](samples/texture_train_gloves_teddy_methods_grid.png)

### `texture_train:car_desk` [train/texture]

Prompt: *a metallic car and a wooden desk*

Slots: `['metallic car', 'wooden desk']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.305 | 0.206 | 0.334 |
| CLIP-full | 5 | 0.321 | 0.235 | 0.083 |
| noun-min | 5 | 0.321 | 0.235 | 0.083 |
| BLIP-rr | 6 | 0.287 | 0.186 | 0.736 |

![grid](samples/texture_train_car_desk_methods_grid.png)

### `color_val:136` [eval/color]

Prompt: *a brown bird and a blue bear*

Slots: `['brown bird', 'blue bear']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.275 | 0.171 | 0.000 |
| CLIP-full | 6 | 0.330 | 0.245 | 0.051 |
| noun-min | 6 | 0.330 | 0.245 | 0.051 |
| BLIP-rr | 1 | 0.325 | 0.212 | 0.251 |

![grid](samples/color_val_136_methods_grid.png)

### `texture_val:15` [eval/texture]

Prompt: *a leather wallet and a glass window*

Slots: `['leather wallet', 'glass window']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.310 | 0.164 | 0.341 |
| CLIP-full | 1 | 0.342 | 0.238 | 0.744 |
| noun-min | 1 | 0.342 | 0.238 | 0.744 |
| BLIP-rr | 1 | 0.342 | 0.238 | 0.744 |

![grid](samples/texture_val_15_methods_grid.png)

### `shape_val:83` [eval/shape]

Prompt: *a round cookie and a square tin*

Slots: `['round cookie', 'square tin']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.333 | 0.243 | 0.423 |
| CLIP-full | 7 | 0.350 | 0.276 | 0.862 |
| noun-min | 7 | 0.350 | 0.276 | 0.862 |
| BLIP-rr | 7 | 0.350 | 0.276 | 0.862 |

![grid](samples/shape_val_83_methods_grid.png)

### `color_train:cat_apple` [train/color]

Prompt: *a purple cat and a green apple*

Slots: `['purple cat', 'green apple']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.364 | 0.288 | 0.625 |
| CLIP-full | 5 | 0.377 | 0.293 | 0.454 |
| noun-min | 5 | 0.377 | 0.293 | 0.454 |
| BLIP-rr | 3 | 0.356 | 0.287 | 0.669 |

![grid](samples/color_train_cat_apple_methods_grid.png)

### `shape_train:egg_pillow` [train/shape]

Prompt: *an oval egg and a rectangular pillow*

Slots: `['oval egg', 'rectangular pillow']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.345 | 0.259 | 0.553 |
| CLIP-full | 0 | 0.345 | 0.259 | 0.553 |
| noun-min | 0 | 0.345 | 0.259 | 0.553 |
| BLIP-rr | 6 | 0.319 | 0.237 | 0.589 |

![grid](samples/shape_train_egg_pillow_methods_grid.png)

### `texture_train:marble_fabric` [train/texture]

Prompt: *a marble statue and a fabric sofa*

Slots: `['marble statue', 'fabric sofa']`

| method | k | CLIP-full | noun-min | BLIP product |
|---|---:|---:|---:|---:|
| identity | 0 | 0.350 | 0.263 | 0.919 |
| CLIP-full | 6 | 0.354 | 0.264 | 0.808 |
| noun-min | 5 | 0.353 | 0.274 | 0.781 |
| BLIP-rr | 1 | 0.335 | 0.268 | 0.930 |

![grid](samples/texture_train_marble_fabric_methods_grid.png)

## Eval archive grids (prior BLIP-rr)

### `color_val:136` — Δ **+0.868**

![grid](artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/color_val_136_archive_grid.png)

### `texture_val:15` — Δ **+0.434**

![grid](artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/texture_val_15_archive_grid.png)

### `shape_val:83` — Δ **+0.439**

![grid](artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/shape_val_83_archive_grid.png)

### `shape_val:181` — Δ **+0.353**

![grid](artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/shape_val_181_archive_grid.png)

### `color_val:134` — Δ **+0.353**

![grid](artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/color_val_134_archive_grid.png)

### `texture_val:30` — Δ **+0.650**

![grid](artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/texture_val_30_archive_grid.png)

## Clear-feat Read notes

| Prompt | Identity failure | What improved |
|---------|------------------|---------------|
| bird+blue bear | two brown bears | bird + blue bear (BLIP-rr) |
| wallet+window | two wallets | leather + window-like glass |
| cookie+square tin | weak square tin | clear square tin + cookies |
| mountain+volcano | twin pyramids | more conical volcano form |

## What this does / does not show

- **Shows:** selection among random SD-Turbo seeds can recover missing attributes; BLIP slot-product rerank usually beats identity and often beats CLIP-full on binding probes; gains appear on both **train-style** CompBench prompts and **eval/gate** prompts.
- **Does not show:** Equal-cat 0.6135; amortized mappers beating random; IR-only TTO as a binding solution.
- **Next for the durable goal:** Dec5 joint 50-pt ReNO → multi-seed noun-min/BLIP rerank → official CUDA Equal-cat.
