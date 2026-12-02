# Section 8 — actionable implementations (seed list)
Updated: 2026-11-22T07:52:08.974576+00:00

This seed list is for parallel research while teacher resumes run. Agents may expand it.

| ID | Paper | Code | Paths | Use |
|----|-------|------|-------|-----|
| reno | [ReNO: Reward-based Noise Optimization](https://arxiv.org/abs/2406.04312) | https://github.com/ExplainableML/ReNO | [0] | teacher, baseline, upstream_control |
| initno | [InitNO: Initial Noise Optimization](https://arxiv.org/abs/2404.04650) | https://github.com/xiefan-guo/initno | [0, 1] | section8_compare, attention_scores |
| fresca | [FreSca: Frequency Scaling in Diffusion](https://wikichao.github.io/FreSca/) | https://github.com/WikiChao/FreSca | [2] | path2_freq, inference_plugin |
| attend | [Attend-and-Excite](https://arxiv.org/abs/2301.13826) | https://github.com/AttendAndExcite/Attend-and-Excite | [1] | path1_routing_prior, attention_diagnostics |
| t2i_compbench | [T2I-CompBench](https://arxiv.org/abs/2307.06998) | https://github.com/Karine-Huang/T2I-CompBench | [0] | evaluation, prompts |
| ddim | [DDIM](https://arxiv.org/abs/2010.02502) | https://github.com/ermongroup/ddim | [5] | m3_sampling |
| diffusers | [Hugging Face Diffusers](https://github.com/huggingface/diffusers) | https://github.com/huggingface/diffusers | [0, 3, 5] | pipeline, sd_turbo, training_utils |
| hypernoise | [Noise Hypernetworks (amortized noise opt)](https://arxiv.org/abs/2407.16807) | TBD | [0, 3] | related_work, amortization_baseline |

## Immediate experiment hooks
1. **ReNO upstream** — already in repo; keep as teacher + control.
2. **FreSca `core/fresca.py`** — prototype FFT band scaling on mapper residual Δ for path 2 CPU smoke.
3. **InitNO attention scores** — adapt as diagnostic for whether mapper-corrected noise improves cross-attn response (path 1 adjacent).
4. **Attend-and-Excite** — baseline generator-side routing vs our mapper-side token routing hypothesis.
5. **T2I-CompBench official VQA** — only accepted attribute-binding metric for main table.

## Do not claim yet
No main_results metrics. Teacher coverage still 882/1260 pending fresh8 resumes.

## Expansion (2026-11-22)

The table above is unchanged. The expanded, link-checked catalog is `research/notes/section8_expanded_literature_and_implementations.md`, with machine-readable entries in `artifacts/pipeline_notebook_run/section8_implementations.json`.

Correction to the HyperNoise row: the project audit and the live arXiv record use [arXiv:2508.09968](https://arxiv.org/abs/2508.09968), and the official training code is [ExplainableML/HyperNoise](https://github.com/ExplainableML/HyperNoise) (MIT; `--model sd-turbo` is present). The `2407.16807` id and `TBD` code cell in the table above are superseded by that catalog. Do not treat `2407.16807` as this paper.
