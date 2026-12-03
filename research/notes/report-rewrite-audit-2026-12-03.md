# Evaluator audit: rewritten documented report (2026-12-03)

**Scope:** `reports/variant-2-columns.pdf`, `reports/report-body.tex`, `reports/results/*`, qualitative panels (incl. M3), templates/Makefile.  
**Ground truth:** `artifacts/heldout_equal_cat_complete_20261203/EQUAL_CAT.json`.  
**Overall:** **FAIL** (criterion 2 dual-version residue in active PDF figure + pipeline schematic).

## Checklist verdicts

| # | Check | Verdict | Evidence |
|---|--------|---------|----------|
| 1 | Fact fidelity vs EQUAL_CAT (0.6135 / 0.7427 / 0.5890 / 0.5881 / 0.5403; M3 val MSE 0.0806); no 1587 as published M3 | **PASS** (with note) | Abstract, Discussion, `auto/heldout_vqa_*.tex`, PDF header match rounded EQUAL_CAT. PDF text search: `1587` absent. `old_m3_val_mse: 1587.7` still in EQUAL_CAT.json / EQUAL_CAT.md (artifact companion, not PDF table). |
| 2 | No dual-version M3 story (original/repaired/soft-fail) in active report sources or PDF | **FAIL** | Embedded figure title still says “M3 repaired 2026-12-03”; pipeline node “M3 skip”; prepare script still names `m3_repaired_mse`. |
| 3 | Qualitative grid includes M3 color/shape/texture; panels on disk | **PASS** | `qualitative_panel_grid.tex` + `color_m3.png` / `shape_m3.png` / `texture_m3.png` present (~0.6 MB each); `M3_PANELS.json` / `PANELS.md` consistent. |
| 4 | Prose quality (1–5) | **3 / 5** | Abstract ~127 words, no `\textbf` in `report-body.tex`; Discussion coheres. Included diagnostics (esp. enhancement campaign) remain status-dump / bold spam. |
| 5 | Templates 1/3/4/5 under `reports/templates/layout-variants/`; Makefile builds only variant-2 | **PASS** | Four inactive `.tex` shells + README; `VARIANTS := variant-2-columns`; only `variant-2-columns.pdf` at reports root. |

## Critical fixes still required

1. **Regenerate** `reports/figures/measured/heldout_vqa_by_category.{pdf,png}` so the baked title is not “M3 repaired…”. Current plotter (`artifacts/plot_heldout_vqa_bars.py` L39) already has a clean title, but the on-disk figure (and therefore the PDF) was not rebuilt. Confirm the regenerator reads EQUAL_CAT (with M3), not only vqav9.
2. **Update** `reports/results/pipeline_flow_diagram.tex` L14: `720 PNG (M3 skip)` → reflect 180 M3 apply-path images (or a parallel M3 node). As written it contradicts Main Results / inventory.
3. **Resolve decode-path contradiction** before any claim of sealed provenance: EQUAL_CAT.json `limitations` say M3 used `diffusers AutoPipeline (not RewardStableDiffusion.apply)`, while report-body L68/L111, EQUAL_CAT.md, panel captions, and `main_results_fillin.tex` claim `RewardStableDiffusion.apply`. Pick the measured path and align JSON + prose.

## Criterion 1 detail (metrics)

From EQUAL_CAT.json → published rounding in report/PDF:

| Method | JSON | Report/PDF |
|--------|------|------------|
| random | 0.613508… | 0.6135 |
| teacher | 0.742712… | 0.7427 |
| m1 | 0.589001… | 0.5890 |
| m2 | 0.588146… | 0.5881 |
| m3 | 0.540344… | 0.5403 |
| M3 val MSE | 0.0806 | 0.0806 (also 0.080611202 in selection tables) |

Category cells in `auto/heldout_vqa_by_category.tex` match EQUAL_CAT by_category (4 d.p.).

## Criterion 2 detail (dual-version residue)

| Location | Residue | Severity |
|----------|---------|----------|
| `heldout_vqa_by_category.pdf` title (embedded in PDF) | “audited; M3 repaired 2026-12-03” | **Blocker** — visible in documented PDF |
| `pipeline_flow_diagram.tex:14` | “720 PNG (M3 skip)” | **Blocker** — active report source |
| `artifacts/_prepare_report_measured.py` | identifier `m3_repaired_mse` | Medium — generator naming, not user-facing if unused in PDF |
| `artifacts/heldout_v9_extract_audit/M3_STATUS.md` | table row “M3 repaired” | Low for this audit (not under `reports/`) |
| `EQUAL_CAT.md` | “val MSE 0.0806 vs old 1587.7” | Medium — companion to cited JSON |

No “soft-fail” / “original M3 Equal-cat” dual row found in `report-body.tex` or auto VQA tables. Single published Equal-cat M3 row is 0.5403.

## Prose score notes (3/5)

**Strengths:** Abstract states the negative result cleanly; Discussion (report-body ~L158–184) argues near-identity maps vs teacher without inventing Recovery%; body avoids bold spam.

**Clumsy / dump-like passages (file:line):**

1. `reports/results/pipeline_flow_diagram.tex:14` — stale “M3 skip” status language.
2. `reports/report-body.tex:125–138` — “Execution status” bullet inventory reads like an ops handoff inside the paper.
3. `reports/results/main_results_fillin.tex:72–89` — “Improvement Campaign Status” + root-cause dump after Main Results.
4. `reports/results/enhancement_campaign_2026-12-02.tex` — ~97 `\textbf{…}` honesty fences; e.g. ~L206–207, L224, and repeated “**not** Equal-cat $0.6135$” blocks.
5. `reports/report-body.tex:89` — overlong BLIP evaluator paragraph (run-on caveats).
6. `reports/results/win_paths_research_2026-12-03.tex:7` — `\mathbf{0.6135}` / `\mathbf{0.7427}` bar shouting; L82 rounds M3 to `$0.540$` vs published `0.5403`.

## Templates / Makefile

- Live inactive shells: `variant-{1-balanced,3-spacious,4-editorial,5-annotated}.tex` under `reports/templates/layout-variants/`.
- `reports/Makefile`: `VARIANTS := variant-2-columns`; `templates` target lists shells only; default builds `variant-2-columns.pdf`.
- Only documented PDF at reports root: `variant-2-columns.pdf`.

## Top 5 rewrite improvements still worth doing

1. Rebuild VQA bar figure without “repaired”; rebuild PDF.
2. Fix pipeline schematic M3 status.
3. Align EQUAL_CAT.json limitations with apply vs AutoPipeline (one truth).
4. Compress enhancement + improvement-campaign sections to a short honesty fence + pointers; strip bold spam.
5. Drop dual-history fields (`old_m3_val_mse` / “vs old 1587.7”) from any artifact the report cites as the sealed table, or keep them only in a private audit note.

## Residual uncertainty

- Which decode path was actually used for the scored M3 PNGs is not settled by this audit (JSON limitation vs prose).
- Plot regenerator still prefers `vqa_summary.json` candidates before EQUAL_CAT; a naive rerun of `plot_heldout_vqa_bars.py` may drop M3 unless updated.
- Page count (~42 form feeds) far exceeds assignment 6–8 pages; not a FAIL criterion here but remains a delivery risk.
