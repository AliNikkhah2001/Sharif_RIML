# Next experiments toward Equal-cat >0.6135 (2026-12-02)

OpenRouter call returned **402 Payment Required** — ideas below are local, evidence-grounded (not LLM-API).

## Ranked for Dec5 / offline

1. **Joint 50-pt ReNO × K seeds → BLIP-rr pick (REQUIRED_NOUN_IDS)**  
   Method: run K=4 joint trajectories per bird/tin/volcano; pick by BLIP slot-product.  
   Why: teacher already 0.7427; local BLIP-rr lifts binding among seeds.  
   Fail: joint may still miss bird; metric↑ without Read.  
   Offline proxy: already done — random-seed BLIP-rr gate15 +0.362 / bird +0.868.

2. **Larger N at acceptance only (N≥24–32 on hard nouns)**  
   Method: after joint (or instead, for diagnostics), BoN with N=32 on bird.  
   Why: N=8 bird was +0.251; N=32 recovered +0.868.  
   Fail: compute; still not amortized.  
   Offline: `blip_rerank_bird_bear_n32_fresh_2026-12-02` done.

3. **Attribute-decomposed VQA questions**  
   Method: score `is there a blue bear?` + `is the bear blue?` + noun presence separately; product or min.  
   Why: single `"blue bear?"` may game color-on-wrong-object.  
   Fail: still BLIP gaming.  
   Offline: probe identity vs BLIP-rr PNGs with decomposed questions.

4. **Do not promote CLIP-full / IR BoN**  
   Evidence: gloves/teddy and car/desk — CLIP-full hurt; IR historically anti-binds.

5. **Equal-cat 180 only after noun Read pass**  
   No local substitute clears 0.6135.
