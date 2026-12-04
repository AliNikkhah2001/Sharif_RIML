# Files not uploaded to GitHub (and how to get them)

GitHub rejects single blobs **≥ 100 MB**. HTTPS also failed on multi‑GB packs. The public repo therefore ships code, reports, figures, JSON/MD metrics, and the agent handoff — **not** the multi‑GB tensors or upstream weight caches.

For the **laptop clear-feat continuation** (what to download first, what you can skip):  
[`research/notes/agent-handoff/LAPTOP_GPU_CONTINUE.md`](../research/notes/agent-handoff/LAPTOP_GPU_CONTINUE.md) §3.

Local machine still has the full tree at  
`/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro`.

## Clear inventory

| Not on GitHub | Approx size | Why omitted | How another agent obtains it |
|---------------|------------:|-------------|------------------------------|
| `data/raw/reno-staging/**` | ~18 GB | Upstream SD-Turbo / HPS / ImageReward / CLIP / PickScore caches | Re-download via ReNO / Hugging Face (`stabilityai/sd-turbo` rev `b261bac6fd2c` and reward checkpoints in ReNO inventory). Staging helpers: `src/stage_reno_inputs.py` |
| `data/external/blip/model_base_vqa_capfilt_large.pth` | ~1.4 GB | Official BLIP-VQA weights | CompBench / BLIP release; `src/stage_blip_vqa_weights.py` |
| `data/external/T2I-CompBench/` | clone | Nested git + size | `git clone https://github.com/Karine-Huang/T2I-CompBench.git data/external/T2I-CompBench` (see `data/external/README.md`) |
| `artifacts/kaggle_teacher_downloads/**` | ~4.1 GB | Duplicate kernel zip mirrors | Re-download from Kaggle kernels `alinikkhah2001/reno-teacher-expscale-{0,1}-of-2` (and related) after restoring credentials |
| `artifacts/kaggle_teacher_expscale0_primary_dl/` | ~0.4 GB+ | Extracted teacher pairs | Same Kaggle kernel outputs; unzip locally |
| `artifacts/kaggle_teacher_expscale1_primary_dl/` | ~0.7 GB+ | Extracted teacher pairs | Same |
| `artifacts/kaggle_teacher_expscale_resume_r1/` | ~0.9 GB | Resume notebook trees | Local only until Dec-5 push; notebooks under that path |
| `teacher-expscale-shard-*-of-2.zip` (root) | ~0.3 GB each | Zip &gt;100 MB | Kaggle teacher kernels |
| `artifacts/heldout_complete_v9/heldout-images.zip` | ~0.4 GB | Zip &gt;100 MB | Held-out panels already in `reports/figures/measured/heldout_panels/`; full zip local or rebuild held-out pipeline |
| `artifacts/mapper_export_*/**/*.safetensors` (large) | 100 MB–325 MB | Over GitHub file limit | Prefer Kaggle dataset `alinikkhah2001/mapper-expscale-partial-v1`; or copy from author’s disk / re-export with `src/export_partial_teacher_pairs.py` |
| Large `*.pt` checkpoints (M2 / bottleneck / HyperNoise) | tens–hundreds MB | Pack / file limits | Re-train from tracked configs/scripts, or copy from author’s local `artifacts/` |
| `research/literature/papers/*.pdf` | ~1.6 GB | ArXiv PDF corpus | Use arXiv links in `research/literature/*.md` |
| `reports/variant-{2,3,4,5}-*.pdf` | ~50 MB each | Duplicate layouts of same body | Rebuild: `make` in `reports/`; variant-1 PDF is on GitHub |
| `.venv/`, `.venv-tto/` | ~1.4 GB | Local Python envs | `uv sync` from `pyproject.toml` / `uv.lock` |

## Credentials (encrypted on GitHub)

Plaintext tokens are **not** in git. An AES-256 bundle is at [`secrets/agent_credentials.enc`](../secrets/agent_credentials.enc). Decrypt instructions and password: [`secrets/README.md`](../secrets/README.md). Restore script: `bash secrets/restore_credentials.sh`.

After restore, download large Kaggle artifacts with:

```bash
artifacts/kaggle_accounts/kaggle_as.sh primary kernels output -y -o /tmp/out <kernel-slug>
# or the project’s existing download helpers under artifacts/kaggle_accounts/
```

## What *is* on GitHub

Code (`src/`, `tests/`, `notebooks/`, `configs/`), LaTeX + measured figures, `reports/variant-1-balanced.pdf`, JSON/MD experiment logs, agent handoff + `riml-continue` skill, and this inventory.

## Equal-cat clear-feat decode bulk (2026-12-04)

Omitted from git (local only; recreate via decode scripts):
- `artifacts/reports/equal_cat_clearfeat_decode_180_2026-12-04/campaign/generated/` (~raw N=32 candidates)
- `artifacts/reports/equal_cat_clearfeat_decode_180_2026-12-04/campaign_ideab/generated/`
- `artifacts/reports/massive_clear_feat_5k_2026-12-03/amplify_n32/*/generated/`

**In git:** adapter `samples/` (180 scored PNGs), ledgers, BLIP stdout/stderr, manifests, dedicated report PDF.
