# Lane-B v2 ERROR — builder SyntaxError (2026-12-03 ~21:51Z)

## What you saw
`riml-clear-feat-longrun-10h-v2` → **ERROR** after ~6 min. Live CLI showed `status=ERROR`.

## Root cause (not disk, not GPU OOM)
```
SyntaxError: invalid syntax
  'id': os.environ.get('RIML_CKPT_DATASET_ID', {ckpt_dataset!r} or 'user/...')
```
Notebook builder left a **mangled f-string** in the extra-rounds cell. Papermill hit it after baseline had already started (bird prompt).

Also: `baseline_failed` at ~343s — **second bug** in `baseline_traceback.txt`:

```
ValueError: prompt index out of range
  seed_for_clear → gate.seed_for(ORIGINAL_INDEX[tin]=7)
```

After narrowing `GATE_PROMPTS` to 7 rows, `seed_for` still bounds-checks `len(GATE_PROMPTS)==7`, so **tin (full index 7)** and later textures crash. Bird (full index 2) runs first; next prompt kills the baseline.

## Fix
1. Replace f-string with `repr(ckpt_dataset or "user/...")` at build time.
2. **`ast.parse` every code cell** before writing the ipynb; refuse push on SyntaxError.
3. `seed_for_clear` uses `BASE_SEED + 17 * full_index` against the **full 15** list length, not the narrowed 7.
4. Deleted broken session; pushed fixed notebook → **RUNNING** again.

## Lesson
Resilience guards (disk, failure budget) do not catch **unparsable notebook source** or **subset/index mismatches**. Compile cells locally; unit-check seed maps for every clear-feat id before push.
