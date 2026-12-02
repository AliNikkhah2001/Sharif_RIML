# Measured figure manifest (`reports/figures/measured/`)

Classification for report use. Mix of copies, generated PDFs, and symlinks.

| File | Class | Caption / use | Source |
|------|-------|---------------|--------|
| `mapper_selection_val_mse.pdf` (+ `.png`) | **measured** | M1/M2/M3 frozen selection by validation latent MSE | `artifacts/kaggle_selection_bundle_v1/selection.json` via `_prepare_report_measured.py` |
| `path2_suite_val_mse.pdf` (+ `.png`) | **measured** | Path-2 suite validation MSE by trial | `artifacts/kaggle_path2_suite_output/.../suite_report.json` / plots |
| `path3_suite_val_mse.pdf` (+ `.png`) | **measured** | Path-3 suite validation MSE by trial | path3 suite |
| `path4_suite_val_mse.pdf` (+ `.png`) | **measured** | Path-4 suite validation MSE by trial | path4 suite |
| `path5_suite_val_mse.pdf` (+ `.png`) | **measured** | Path-5 suite validation MSE by trial | path5 suite |
| `path2_validation_mse_by_trial.png` | **measured** | Symlink to suite PNG | `artifacts/kaggle_path2_suite_output/.../plots/` |
| `path3_validation_mse_by_trial.png` | **measured** | Symlink to suite PNG | path3 plots |
| `path4_validation_mse_by_trial.png` | **measured** | Symlink to suite PNG | path4 plots |
| `path4_trial_{0,1,2}_val_curve.png` | **measured** | Path-4 per-trial val curves | path4 plots |
| `path5_validation_mse_by_trial.png` | **measured** | Symlink to suite PNG | path5 plots |
| `path{2,3,4,5}_suite/` | **measured** | Suite plot copies (if present) | suite `plots/` |
| `03_teacher_coverage_progress.png` / `teacher_coverage_progress.*` | **measured** (progress) | Teacher coverage progress | `research_parallel/03_*` |
| `04_mapper_trial_matrix.png` / `mapper_trial_matrix.*` | **measured**/config | Mapper trial matrix | `research_parallel/04_*` |
| `06_teacher_best_index_hist.png` / `teacher_best_index_hist.*` | **measured** | Teacher best-index histogram | `research_parallel/06_*` |
| `07_teacher_trace_reward_summary.png` / `teacher_trace_reward_summary.*` | **measured** | Teacher trace reward-loss summary | `research_parallel/07_*` |
| `01_system_architecture.png` / `system_architecture_schematic.png` | **schematic** | Planned pipeline; not empirical results | `research_parallel/01_*` |
| `02_research_paths_concept.png` / `research_paths_concept_schematic.png` | **schematic** | Five-path concept map | `research_parallel/02_*` |

## Explicitly excluded

| Asset | Reason |
|-------|--------|
| `figures/synthetic_smoke_vqa.*` | **synthetic** smoke; not Main Results |
| `figures/planned_*.pdf/svg` | **planned** schematics |
| `figures/research_path_*.pdf/svg` | Path TikZ conceptual exports |
| `figures/prior_art/*` | **literature** crops |
| `figures/research_parallel/05_report_variants_divergence.*` | Layout schematic |

## Held-out qualitative slots (empty)

When populated: `artifacts/heldout_images/<pair_id>/{random,teacher,m1,m2,m3_1,m3_2,m3_4,m3_8}.png`
(`src/heldout_images.py`). See `reports/QUALITATIVE_PANEL_PLAN.md`.
