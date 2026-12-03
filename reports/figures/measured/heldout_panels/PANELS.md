# Held-out qualitative panels (first prompt per category)

Sources: `artifacts/heldout_complete_v9/heldout-images.zip` (heldoutv9) for random/teacher/M1/M2;
M3 from `artifacts/heldout_m3_regen_20261203T133158Z/` (RewardStableDiffusion.apply decode).

- color: prompt_id=color_val:150
- shape: prompt_id=shape_val:12
- texture: prompt_id=texture_val:174

Files: `{category}_{random,teacher,m1,m2,m3}.png`. Prespecified as first random record encountered per category in `generation.json` order — not cherry-picked by score.
