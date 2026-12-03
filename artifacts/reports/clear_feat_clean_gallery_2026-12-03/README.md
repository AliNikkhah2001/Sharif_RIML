# Clear-feat clean sample gallery (2026-12-03)

Curated, Read-audited samples from the laptop-CUDA **Idea A / H1 / Idea B** clear-feat campaign.

## What you may claim

| Claim | Status |
|-------|--------|
| Local BLIP **slot-product vs identity** lifts on many CompBench prompts (Tier A) | Supported (campaign ledger + val persistence `supported`) |
| Agent **Read** PASS/SOFT on a subset of majors (binding visible) | Supported for curated PASS/SOFT rows in `manifest.json` |
| Beats supervised **M1/M2 Equal-cat** (0.5890 / 0.5881) on sealed Equal-cat | **Not claimed** — different metric; no sealed Equal-cat score here |
| Beats random Equal-cat **0.6135** | **Not claimed** — Kaggle GPU blocked; dry-run only |
| Train latent-MSE mappers beat identity on eval VQA | **Falsified** in main report (identity collapse) |

**Fence:** `not_equal_cat_blip`. Tier A ≠ Tier B Read ≠ sealed Equal-cat BLIP-VQA.

## Layout

```
manifest.json          # machine-readable rows + captions + hashes
samples/pass/          # Read PASS
samples/soft_pass/     # Read SOFT-PASS
samples/fail_closed/   # honest failures (high Δ, bad binding)
README.md              # this file
```

Report figures (same PNGs): `reports/figures/clear_feat_massive_2026-12-03/`.  
LaTeX section: `reports/results/clear_feat_massive_campaign_2026-12-03.tex` (input from shared `report-body.tex`; two-column layout `variant-2-columns.tex`).

## Provenance

- Source campaign: `artifacts/reports/massive_clear_feat_5k_2026-12-03/`
- Protocol: SD-Turbo×N → CLIP shortlist → BLIP slot-product vs identity seed → agent Read
- Branch: `research/clear-feat-sample-gallery-2026-12-03`

## Reproduce selection

```bash
python3 -c "import json; print(json.load(open('artifacts/reports/clear_feat_clean_gallery_2026-12-03/manifest.json'))['n_samples'])"
```


## 2026-12-04 addendum
- Tier-B w6: color_val:213/138 PASS; texture_val:16 + color_val:126 SOFT-PASS.
- texture_val:30 Idea B: Δ↑ but FAIL-CLOSED (plastic container missing). `not_equal_cat_blip`.
