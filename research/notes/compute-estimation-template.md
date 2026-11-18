# Compute and Cost Estimate Worksheet

> Do not provision or start paid compute from this template. Fill it only after the project brief and experiment protocol are reviewed. Rates and availability must be checked against the live provider at the time of planning.

## 1. Workload definition

- Research question / approved protocol:
- Dataset source, permission, and privacy constraints:
- Modality and data dimensions:
- Dataset size on disk:
- Training/validation/test sizes:
- Model architecture and parameter count:
- Initialization: from scratch / pretrained / fine-tuning:
- Input shape, sequence length, image resolution, or other workload-relevant size:
- Precision and optimizer:
- Batch size / gradient accumulation:
- Training steps or epochs per run:
- Number of configurations, repeats, and seeds:
- Checkpoint/evaluation frequency:
- Expected checkpoint retention:
- Framework/runtime requirements:

## 2. Local profiling gate

- Synthetic/local smoke-test command and result:
- Representative data/profile sample and why it is representative:
- Peak host RAM:
- Peak GPU VRAM (if locally measurable):
- Throughput (examples/sec or steps/sec), warm-up excluded:
- Output/checkpoint size:
- Data transfer/preprocessing bottleneck:
- Profiling limitations and safety margin:

Do not extrapolate a throughput measurement from an unrepresentative toy workload without labeling the uncertainty.

## 3. Candidate instance comparison

For each candidate, record provider listing URL/ID, retrieval time, GPU model/count, VRAM, host RAM, vCPU, disk, region, availability/interruption risk, and hourly rate. Confirm any storage, bandwidth, startup, minimum-duration, and tax/fee charges.

| Candidate | GPU / VRAM | Host RAM / vCPU | Disk | Rate + fee basis | Estimated wall time | Estimated total |
|---|---|---|---|---|---|---|
| A | pending | pending | pending | pending | pending | pending |
| B | pending | pending | pending | pending | pending | pending |

## 4. Estimate method

- Total training steps = steps per run × configurations × seeds/repeats, adjusted for any early stopping.
- Measured runtime estimate = projected steps ÷ measured representative steps per second.
- Add separately justified time for setup, data staging, validation, checkpointing, evaluation, and reruns.
- Storage estimate = staged data + active checkpoints + retained outputs + logs, with documented headroom.
- Cost estimate = expected billable hours × verified rate + separately itemized storage/network/other fees.
- Report best-case, expected, and conservative ranges; identify every assumption and source.
- Apply an explicit cap; do not rely on a balance check as budget approval.

## 5. Go/no-go approval gate

- Selected instance and exact maximum spending cap:
- Approved workload and run duration:
- Approved data handling and egress:
- Stop/termination plan:
- User approval (date and exact scope):
- Credential/authentication method (describe only; never store secret values here):

**No-go unless all required entries are reviewed and the user explicitly approves the exact resource and spending cap.** A credential alone is not approval to spend. Do not record account balances or secret material in this versioned worksheet.
