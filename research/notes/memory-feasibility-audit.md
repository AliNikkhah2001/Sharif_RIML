# Full-ReNO teacher memory feasibility audit

**Decision:** Preserve all four rewards (ImageReward, HPSv2, PickScore, CLIPScore) while investigating memory strategies. Do not silently replace this objective with CLIP-only or remove a scorer. No GPU pilot has run.

## Evidence

- ReNO reports about **15 GB VRAM** for SD-Turbo, 512×512, full four-reward optimization (about 0.4 sec/iteration × 50 = 20 sec/sample) on an A100. This is above the assignment's strict 14 GB maximum. The result does not specify allocated vs reserved VRAM, so it cannot be treated as an exact limit on other software/hardware.
- ReNO supports `--memsave` and `--cpu_offloading`. The memory-saving paths convert supported frozen modules and checkpoint selected activations; scorer models also have memory-saving code paths. Their achieved peak for this exact workload is unverified.
- ReNO's current offload path does not establish whole-pipeline fit: the SD-Turbo pipeline is moved to CUDA before sequential CPU offload is enabled, while reward scorers are separately initialized on the selected device. Its README's offload-and-reward-drop example concerns HyperSDXL around 40 GB, not this 14 GB SD-Turbo case.
- The 15 GB reference was already measured after FP16 and the described ReNO memory-reduction technique. Do not assume those techniques alone buy another GB.

## Objective-preserving hypothesis

For one fixed generated image `x = G(z,p)`, the gradient of the weighted scalar sum is the sum of its component image-gradients:

`d/dz sum_i w_i R_i(x,p) = J_G(z)^T sum_i w_i dR_i(x,p)/dx`.

Therefore one can, in principle, evaluate each reward sequentially, calculate its weighted gradient with respect to the same `x`, free that scorer's activation graph, accumulate the image-gradient tensors, then backpropagate their sum once through the still-live SD-Turbo graph. This preserves the mathematical first-order objective (up to floating-point accumulation order), provided exact score preprocessing, normalization, reward weights, and a shared identical image tensor are retained.

This may reduce peak reward activation memory. It **does not** free SD-Turbo activations saved for the final latent gradient. It also does not reduce scorer weight memory if all scorer weights stay resident. CPU swapping of reward weights or scorer-specific checkpointing is a separate implementation hypothesis.

A generic implementation now exists in `src/sequential_reward_grad.py`, with a deterministic CPU toy test in `tests/test_sequential_reward_grad.py` that verifies latent-gradient equivalence to a joint weighted loss (including a separately differentiated latent regularizer) in float64. This establishes only the synthetic chain-rule implementation, **not** equivalence for actual ReNO's FP16 scorer preprocessing or GPU memory reduction; both remain unmeasured.

## Pilot plan to propose (not authorized or executed)

A future smallest valid pilot should be one prompt, batch size one, one optimization iteration, SD-Turbo FP16 at 512×512, exact full reward set/weights, and exact intended `memsave` configuration. Compare baseline joint reward backward with sequential reward-gradient accumulation on the same input/image, in a clean process.

Record:

1. GPU model and VRAM; PyTorch, CUDA, Diffusers, Transformers, ReNO, and `memsave_torch` revisions.
2. Device memory before weights; allocated and reserved peaks via CUDA stats and external device-level peak readings.
3. Stage-wise peaks after SD-Turbo load, after scorer load, after generation, each scorer forward/backward, final generator backprop, and optimizer step (synchronize around measures).
4. Latent-gradient absolute/relative difference between joint and accumulated paths; per-reward weighted gradient norms.
5. Whether scorer graphs are released; wall time per stage; output shape, finite values, and reward traces.
6. Cold-process repeat to detect allocator/caching effects.

A go decision requires measured feasibility on the selected Kaggle device and validated gradient equivalence for any sequential modification. The user directed use of available Kaggle hardware despite the assignment's 14 GB constraint; report physical capacity and measured peak against 14 GB, with 13.5 GB a headroom target rather than a revised hardware requirement. A deviation must not be reported as compliant. If pilot fails, stop and ask the user before changing reward, resolution, iteration count, or dataset size.
