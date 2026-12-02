# Runnable work while teacher GPUs finish (2026-11-22)

## Live blockers
- Teacher shard1: primary `fresh15-1` RUNNING; secondary `secfresh1-1` QUEUED.
- Merge / export / real mapper / held-out VQA / Main Results: **blocked** on teacher coverage.

## NOT blocked (can run now)

| Priority | Work | Needs GPU? | Est. |
|----------|------|------------|------|
| P0 | Literature depth agents (Attend / InitNO / HyperNoise / FreSca / Path5) | No | 2–3h |
| P0 | Watch secondary queue; resubmit if stuck | Ops | 15–30m |
| P1 | Fix path configs `text_dim` 768 → 1024 for SD-Turbo | No | 30–60m |
| P1 | §8 “why this baseline” notes into report drafts (after agents) | No | 1–2h |
| P2 | `main_results` config skeleton + dry-run on synthetic | CPU | 1–2h |
| P2 | Refresh STATUS/figures with 633+435 inventory | No | 30–60m |
| P3 | Path CPU assessment notebook 12 (already smoked) → written summary | CPU/local | 1h |
| P3 | Optional: secondary CPU literature/clone notebooks | CPU | 1–2h |

## Blocked until teacher merge+export
- Real M1/M2/M3 training
- Real Path 1–5 acceptance runs (held-out VQA)
- FID / qualitative panels / Main Results numbers

## Path runs specifically
- **Theory + literature + config + synthetic CPU**: not blocked.
- **Real path GPU that claims report metrics**: blocked (needs real pairs + usually trained mapper or teacher images).
