# Active goal status (retarget 2000)

Updated: 2026-12-03 after user retarget + agent-findings eval plan

## Target change
Train-quota gate: **2000** (was 5000). Enough for Tier A bank + H1–H5 probes.

## Overall: **NOT COMPLETE**

| Requirement | Status |
|-------------|--------|
| ≥2000 train-quota labeled improved samples | **IN PROGRESS** (~1360/2000) |
| Per-category / cluster error quantization | **DONE** → `analysis/CATEGORY_ERROR_QUANTIZATION.*` |
| Post-2000 agent-findings eval (H1→H5, worst-cat optimize) | **ARMED** (`wait-a1` at quota≥2000) |
| Distinct majors + Tier B Read | **PARTIAL** — growing |
| Val metric persistence | **supported** (Tier A only) |
| Sealed Equal-cat > 0.6135 | **MISSING** |

## Safe claim
Idea A continues to 2000; then A1 N=32 / H2 / B1 volcano per agents. No Equal-cat claim from BLIP-rr.
