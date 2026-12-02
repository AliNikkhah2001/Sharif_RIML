# Self-contained gate / equal-cat notebooks (2026-12-02)

Built while T4 interactive queue sat at position **1377**. Kaggle notebook pushes upload **only the `.ipynb`**.

## Gate (prefer these)

| Folder | Kernel id |
|--------|-----------|
| `notebooks/kaggle_short_reno_gate_selfcontained_meysam/` | `meysamaghili425354/reno-short-multireward-gate-v1` |
| `notebooks/kaggle_short_reno_gate_selfcontained_cyrus/` | `cyrusgreatpowerful/reno-short-multireward-gate-v1` |
| `notebooks/kaggle_short_reno_gate/` (also rewritten self-contained; bak: `*.bak-pre-selfcontained-2026-12-02`) | primary slug |

Also present: lighter embeds at `notebooks/kaggle_short_reno_gate_{meysam,cyrus}/` (3 `.py` files). Prefer `*_selfcontained_*` if both exist (includes `requirements-kaggle.txt`).

## Equal-cat

- `notebooks/kaggle_equal_cat_180/equal_cat_180.ipynb` — self-contained; metadata → `meysamaghili425354/reno-equal-cat-180-v1` (public). Backup: `equal_cat_180.ipynb.bak-pre-selfcontained-2026-12-02`.
- `equal_cat_180_entry.py` resolves `KERNEL_ID` from `RIML_EQUAL_CAT_KERNEL_ID` / `KAGGLE_KERNEL_ID` / sibling `kernel-metadata.json`, defaulting to the meysam slug (no longer hard-coded primary).
- Regenerator: `src/build_kaggle_gate_equalcat_selfcontained.py`. Integrity: `tests/test_kaggle_selfcontained_gate_equalcat.py`.
- **Do not push** until noun gate Read passes (`research/notes/equal_cat_scarce_gpu_plan_2026-12-02.md`).

## Ops

**Do not push** gate on an account still waiting in interactive smoke Edit (competes for the slot). After the session starts: cancel smoke if needed, then `kaggle_as.sh quaternary|tertiary kernels push -p <folder>`.
