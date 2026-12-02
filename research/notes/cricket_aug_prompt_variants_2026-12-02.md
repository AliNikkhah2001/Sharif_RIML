# Cricket aug-prompt variants (CPU lane)

**Context:** `shape_val:96` “a big elephant and a small cricket”.  
Prior aug (`…tiny realistic cricket insect…`) raised BLIP product but Read **FAIL-CLOSED** (stick/humanoid blob, not a cricket).

**Not Equal-cat.** Noun gate does not require cricket; this is binding-diagnostic only.

## Failure mode
SD-Turbo + joint/BoN often absorbs “small cricket” into elephant limb debris or a tiny humanoid.

## Next gen_text candidates to try on CPU/MPS (N≤8 each)

1. `a huge African elephant standing in dry grass, and in the sharp foreground a green cricket insect with long antennae on a single leaf, cricket larger than a coin`
2. `macro photograph: a cricket with bent legs and antennae in focus; a large elephant softly blurred in the background`
3. `wildlife photo of an elephant; separate small cricket insect clearly crawling on a rock in the foreground, two distinct animals`
4. `an elephant and a cricket, side by side, cricket on the left leaf, elephant on the right, both fully visible`

## Score / Read protocol
- Generate with variant text; **score** original CompBench slots (`big elephant`, `small cricket`) + sep question `is there a small cricket insect separate from the elephant?`
- Read pass only if a recognizable insect/cricket appears (not stick/humanoid).
- Script hook: extend `src/cricket_augprompt_bon.py` `text_gen` and lower `n` to 8 for cheap probes.

## Decision
If no variant Reads clear after ≤3 CPU probes → **defer cricket**; keep noun-gate focus on bird/tin/volcano for Equal-cat.
