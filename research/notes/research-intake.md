# Research Intake — Scope Supplied, Design Details Pending

The user supplied the assignment **Learning Fast Initial Noise Optimization for Text-to-Image Diffusion Models** on 2026-11-19. The authoritative project brief is `research/PROJECT_BRIEF.md`; the assignment source record and primary-source audit are in `research/notes/assignment-source.md` and `research/literature/primary-source-audit.md`. The project is now identifiable, but precise teacher, mapper, evaluator, and FID configurations remain pending. Do not treat the estimate as final until the 14 GB feasibility pilot is measured and remaining workloads profiled.

## Remaining protocol decisions

1. Exact ReNO code revision, SD-Turbo checkpoint, generation config, full reward set/weights, optimizer target convention, and deterministic seed/trajectory selection.
2. Exact 120 prompts, split manifest, and seeds; confirm prompt-level disjointness.
3. M1/M2/M3 architecture sizes, text conditioning, objectives, training/validation/tuning budget, and stochastic inference procedure.
4. Pinned official T2I-CompBench BLIP-VQA commit/scoring variant, and a defensible FID reference distribution/sample count.
5. Measured feasibility and runtime on the selected ≤14 GB GPU; exact provider, approved pilot budget, and artifact-retention path.

## Current local validation

`notebooks/noise_mapper_synthetic_smoke_test.ipynb` has executed on CPU with synthetic 4×64×64 tensors and finite train/inference checks for three minimal model families. This validates only limited tensor plumbing, not the proposed production architectures or research performance. The older `notebooks/local_synthetic_smoke_test.ipynb` is a generic classification example and is not this project's method.
