# Specialist review synthesis (local Cursor agents; not external-provider votes)

Date: 2026-11-19. The following views came from distinct specialist subagents in the local Cursor environment. They are useful role-based critiques but share the current environment and do not satisfy the separate xAI/Grok, Google/Gemini, or Anthropic provider calls requested in the project goal.

## Researcher — source and teacher memory audit

- Full four-reward SD-Turbo ReNO is reported at about 15 GB, so not demonstrated under 14 GB.
- Existing `memsave`/checkpointing may lower activations but exact fit unknown; existing CPU offload is applied after SD-Turbo `.to(cuda)` and does not manage separately instantiated reward model weights.
- Sequential per-reward gradient accumulation w.r.t. the same image can preserve the mathematical sum of reward gradients, then propagate once through the retained generator graph; this is a hypothesis requiring gradient-equivalence and memory measurements.
- Do not change rewards to force a fit; one-pair pilot should instrument stage-wise peak memory and compare joint/sequential latent gradients.

## ML Engineer — mapper protocol proposal

- Split by prompt first; store prompt IDs/text/category/split/seeds and pin teacher/config versions; keep test prompts sealed.
- Use a frozen common SD-Turbo text encoder, fixed text pooling, and FiLM modulation across compact CNN/U-Net blocks; predict correction \(\Delta z=z_T^*-z_T\).
- Candidate M1: small multiresolution residual CNN; M2: conditional posterior/decoder and explicitly chosen standard-normal or learned conditional prior; M3: compact diffusion U-Net with a declared noise/velocity objective and 1/2/4/8-step inference sweep.
- Fit normalization only on train, report prompt-clustered uncertainty, predeclare selection rules, avoid reward loss in supervised mapping unless protocol changes.

## Evaluator — validity critique

- No research claim is supported until teacher data and mapper results exist. Synthetic smoke only validates limited plumbing.
- Five held-out prompts/category are small; report prompt-level uncertainty and treat custom subset as such, not official-scale benchmark evidence.
- ReNO target ambiguity remains: distinct seed pairs do not measure repeated targets for same \((z,p)\); assess teacher determinism if needed.
- Pin exact BLIP-VQA code/scoring, FID reference/preprocessing/sample count, matched prompt/seed mapping, stochastic inference, and latency/memory protocol.
- Noted smoke/proposal mismatch: smoke CVAE tests standard-normal prior only and a single synthetic update; it does not validate learned conditional prior or proposed production model.

## Implementation Engineer — readiness review

- Current code is prototype-only: M1 single-resolution vector concatenation rather than proposed multiresolution FiLM, M2 standard normal prior, M3 shallow CNN rather than U-Net; random text vectors and manufactured corrections.
- Add interfaces/config/manifests/tests for pinned latent shape/scaling, tokenizer, delta reconstruction, checkpointing, sampler edge cases, metrics and seeds.
- No training, SD-Turbo integration, ReNO target data, official evaluator, GPU profiling or empirical evidence exists.

## Convergence and disagreements

All four reviews agree the 14 GB full-ReNO feasibility is the controlling gate, no remote compute should start before an exact approved plan, and the current smoke test is not scientific validation. No substantive contradiction was reported. These observations are **not scored or voted** as independent foundation-model outputs; the external-provider absence is logged in `independent-ideas-status.md`. The next factual step is to settle whether 14 GB denotes physical GPU capacity or peak workload allocation, then identify a compliant accelerator and seek explicit pilot approval.
