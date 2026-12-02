# Qualitative panel plan (12 matched panels)

**Status:** empty slots only. No images, rankings, or preference claims until held-out generation succeeds.

**Selection rule (precommit):** fix 12 `(category, prompt_id, seed)` identities from the sealed test manifest **before** viewing method outcomes. Span all three categories. Prefer four pairs per category (4×3 = 12). Do not replace failures with hand-picked successes after looking at scores.

## Held-out directory conventions (`src/heldout_images.py`)

Root (intended): `artifacts/heldout_images/` (currently empty).

Per pair folder:

```
artifacts/heldout_images/<pair_id>/
  random.png
  teacher.png
  m1.png
  m2.png
  m3_1.png
  m3_2.png
  m3_4.png
  m3_8.png
  initial.npy
  teacher.npy
  <method>-output.npy
```

- `<pair_id>` = SHA-256 hex from `_pair_id` in `heldout_images.py`.
- Checkpoints: `artifacts/heldout_images/checkpoints/<pair_id>--<method>.json`.
- VQA staging: `artifacts/heldout_vqa/<category>-<method>/`.

Primary report columns: `random`, `teacher`, `m1`, `m2`. Optional appendix: `m3_1`…`m3_8`.

## Panel slots (identities TBD until test manifest locked)

| Panel | Category | prompt_id | seed | pair_id | random.png | teacher.png | m1.png | m2.png |
|-------|----------|-----------|------|---------|------------|-------------|--------|--------|
| Q01 | color | TBD | TBD | TBD | empty | empty | empty | empty |
| Q02 | color | TBD | TBD | TBD | empty | empty | empty | empty |
| Q03 | color | TBD | TBD | TBD | empty | empty | empty | empty |
| Q04 | color | TBD | TBD | TBD | empty | empty | empty | empty |
| Q05 | shape | TBD | TBD | TBD | empty | empty | empty | empty |
| Q06 | shape | TBD | TBD | TBD | empty | empty | empty | empty |
| Q07 | shape | TBD | TBD | TBD | empty | empty | empty | empty |
| Q08 | shape | TBD | TBD | TBD | empty | empty | empty | empty |
| Q09 | texture | TBD | TBD | TBD | empty | empty | empty | empty |
| Q10 | texture | TBD | TBD | TBD | empty | empty | empty | empty |
| Q11 | texture | TBD | TBD | TBD | empty | empty | empty | empty |
| Q12 | texture | TBD | TBD | TBD | empty | empty | empty | empty |

## Report include naming (when ready)

```
reports/figures/measured/panels/Q01_color__random.png
…
reports/figures/measured/panels/Q12_texture__m2.png
```

Source: `artifacts/heldout_images/<pair_id>/<method>.png`.

## Gates before filling

1. Teacher test 180 pairs complete and provenance-checked.
2. Held-out image matrix complete for all `METHODS`.
3. Panel identities frozen in this file (real IDs only).
4. No post-hoc reordering by VQA or aesthetics.

Do not cherry-pick favorable images. Do not use synthetic smoke images.

