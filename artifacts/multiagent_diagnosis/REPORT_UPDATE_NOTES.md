# Report update notes (2026-11-30)

Report Styler pass after Researcher + Evaluator multi-agent diagnosis.

## Files changed

| File | Change |
|---|---|
| `reports/results/improvement_campaign_2026-11-30.tex` | Rewritten status: promote-gate fail with measured MSE/VQA; scale-law “more data alone” false; expscale-1 recovered (445 unique) / expscale-0 RUNNING / HTML-403 via DownloadKernelOutputZip; ranked next paths; FiLM-MSE mainline deprecated; naming trap (supervised residual ≠ paper HyperNoise). |
| `reports/results/campaign_status_diagram.tex` | Refreshed blocked/open box for post-diagnosis priorities. |
| `reports/results/multiagent_diagnosis_2026-11-30.tex` | **New** results section: identity floor, gap table, scale-law asymptote, oracle/capacity, VQA random/teacher/M1/M2, TTO proxy, ranked paths + figure includes. |
| `reports/report-body.tex` | `\input` of new diagnosis section after Execution status; execution bullet; Discussion rewritten so supervised FiLM-MSE / “more teacher diversity” is no longer the next mainline. |
| `reports/results/main_results_fillin.tex` | Older 2026-11-29 campaign blurb points to diagnosis; drops “scale diversity alone” as sufficient next path. |
| `reports/figures/measured/multiagent_diagnosis/*.png` | Copied A/B/C/E (and related) diagnosis figures from `artifacts/multiagent_diagnosis/figures/`. |
| `artifacts/multiagent_diagnosis/REPORT_UPDATE_NOTES.md` | This note. |

## Narrative shift (author-facing)

- **Before:** improvement campaign framed residual HyperNoise / more pairs as active path with infra blockers (403, GPU).
- **After:** supervised ReNO→mapper MSE **failed** promote gate; scale law says MSE≪0.03 unreachable under same objective; next leverage is short TTO → true reward-tilt HyperNoise → LoRA objective ablation → VQA-primary gate.

## Author verification still required

- Confirm primary `expscale-0` still RUNNING at read time (recovery note timestamped).
- Confirm no unintended double-include of diagnosis if other variants/scripts also `\input` it (intended once via `report-body.tex`; campaign status only cross-refs `\S\ref{sec:multiagent-diagnosis}`).
- Rebuild a variant PDF (`reports/variant-1-balanced.tex` or project make target) and check figure paths resolve.
- Do **not** treat residual-MSE `hypernoise_*` summaries as paper HyperNoise reward-tilt success.
- TTO proxy table is teacher-latent MSE, not live reward/VQA — keep that caveat visible.

## Unresolved formatting

- Diagnosis figures are PNG (not vector); acceptable for measured diagnostics.
- Unnumbered `###*` headings match campaign style; may sit densely after Execution status — author may collapse tables for the 6–8 page final cut.
- `D_noise_to_signal.png` copied to figures dir but not included in TeX (A/B/C/E used); include if space allows.
