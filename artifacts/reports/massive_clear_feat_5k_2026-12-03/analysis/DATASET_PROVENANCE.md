# Dataset provenance — massive clear-feat 5k

**Verdict: existing CompBench prompt bank only — not extended.**

| Source | Path | Counts |
| --- | --- | --- |
| Color train/val | `data/external/T2I-CompBench/examples/dataset/color_{train,val}.txt` | 700 / 300 |
| Shape train/val | `…/shape_{train,val}.txt` | 700 / 300 |
| Texture train/val | `…/texture_{train,val}.txt` | 700 / 300 |

## What we changed (sampling, not data)

- **streams=6**: more independent seeds per *same* prompt_id (attempt keys `stream0`…`stream5`)
- **Idea A** BoN N=8 / shortlist=4 on those prompts
- **Slot-parse recovery** for sentence-style CompBench lines (still the same text lines)
- No new prompt files, no synthetic CompBench rows, no merged external caption sets

## Implication

Hitting ≥5000 successes requires multi-stream / multi-idea coverage of the **same** 3000 prompts, not a larger labeled corpus.
