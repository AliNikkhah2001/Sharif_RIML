# Evaluation gates checklist (2026-11-23)

No metrics are claimed here. Use this before promoting any run into Main Results or path acceptance.

## Data gates (already passed)
- [x] Shard0 `status: complete`, `missing: 0` (633)
- [x] Shard1 `status: complete`, `missing: 0` (627)
- [x] Merge `reno-merged-shards-v1` with 1260 files
- [x] Export `mapper-real-export-v1` loads; train 1080 / val 180; embedding dim 1024

## Mapper sweep selection (per trial)
- [ ] Trial finished with `metrics.json` status `complete` (not wall-stop unless accepted)
- [ ] Checkpoint chosen by **minimum validation original-unit latent MSE** (first tie wins)
- [ ] Record: trial index, kind, width, lr, seed, code/config/data hashes, device, wall, peak memory
- [ ] Do **not** use VQA or test prompts for selection
- [ ] M2: fixed-seed standard-normal prior sample; M3: fixed-seed declared DDIM steps — do not conflate with other policies

## Held-out image generation
- [ ] Same frozen generator config for random / teacher / M1 / M2 / M3
- [ ] Manifest join: every method has the same prompt/seed set; absences detected
- [ ] Mapper seed and sample policy predeclared

## Official VQA
- [ ] CompBench checkout + BLIP checkpoint pinned and hashed
- [ ] Disentangled BLIP-VQA by category on official scale
- [ ] Category means = mean over prompts after within-prompt seed average
- [ ] Recovery only if teacher−random exceeds predeclared positive threshold; else withhold
- [ ] Cosine undefined-norm count reported separately

## Path acceptance
- [ ] Path hyperparams frozen on validation before test/VQA
- [ ] Same held-out VQA + latency/memory vs identity, teacher, selected M1–M3
- [ ] Synthetic CPU smokes never enter result boxes

## Report fill
- [ ] Numbers only from artifact paths listed in `configs/main_results_wired.json` evidence slots
- [ ] Prior-art appendix remains author-reported, not this study
