# Research Intake — Awaiting Project Scope

The local project directory was empty during initial inspection. The user has not yet supplied a research question, proposal, dataset description, planned model/method, experiment plan, or deliverables. Consequently, there is not enough evidence to claim the research project has been read or understood in detail.

## Minimum information needed

1. Research question and motivation; hypotheses or intended contribution.
2. Dataset(s): source/permission, data modality, approximate example count, feature/input dimensions, total size, labels/targets, and privacy constraints.
3. Method: model/algorithm, pretrained vs. from-scratch vs. fine-tuning, framework, expected input/sequence/image size.
4. Experiment matrix: baselines, ablations, hyperparameter search, seeds/repeats, and evaluation metrics.
5. Deliverables: code/notebooks, report/paper format, figures, target deadline if relevant.
6. Compute access: desired GPU providers/options and maximum approved spend; do not provide secrets in the brief.

## Current validated artifact

`notebooks/local_synthetic_smoke_test.ipynb` runs a deterministic 240-row toy classification workflow on CPU through notebook client execution. This verifies generic local notebook plumbing only. It does not test or represent the unknown project method.
