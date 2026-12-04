# When N=32 BLIP-rr helps (local probe)

**Not** Equal-cat. Patterns from this campaign:

- Mean Δ so far: **+0.360** (n=15) — **full gate-15 covered**
- Large lifts (Δ>0.2): bird, tin, volcano, wallet, book_vase, container_jar, tire_*, elephant_*, stoplights
- Flat/negative (Δ≤0.05): leaf_butterfly, bracelet_jacket

**Helps** when identity misses an attribute.
**Does not help** when identity already high or pool lacks the attribute.
**Still weak absolute:** container/jar rr≈0.28 — next offline: aug-prompt gen → original-slot BLIP (volcano recipe).
**Dec5 path:** joint ReNO + `RIML_GATE_MULTISEED_K=4` + post-download BLIP-rr.

**Container/jar aug-prompt:** fail-closed (glass-only); do not promote over standard BoN for this prompt.

**Cricket aug-prompt:** BLIP/sep rise but **Read fail-closed** (no insect). Do not treat high BLIP-rr as noun pass for cricket.

**Mouse aug-prompt:** large BLIP/sep lift; **partial Read** (rodents visible, anatomy imperfect). Prefer over cricket aug for size-binding probes.

**Wallet aug-prompt:** sep↑ but Read still fail-closed (no clean separate architectural window).
**Book/vase decomp:** real color rebinding (yellow off vase onto book).

**Tire/bottle decomp:** bottle presence recovered (0.30→0.99) — exemplar clear-feat win.
