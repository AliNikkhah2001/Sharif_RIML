# Reproducibility checklist

## Pre-flight (once per machine)

- [ ] `data/raw/reno-staging/sd_turbo/` complete (UNet+VAE+TE FP16), revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`
- [ ] `data/external/blip/model_base_vqa_capfilt_large.pth` present (MD5 per `LAPTOP_GPU_CONTINUE.md`)
- [ ] `data/external/T2I-CompBench` @ revision `4aa404212eb5d06e5adbcd9cee696c750d0d25a5`
- [ ] `.venv` torch CUDA visible: `python -c "import torch; print(torch.cuda.get_device_name(0))"`
- [ ] `.venv-blip` transformers **4.49.x**: `.venv-blip/bin/python -c "import transformers; print(transformers.__version__)"`
- [ ] CompBench BLIP config `pretrained:` points at local `.pth`
- [ ] Record `git rev-parse HEAD` in each ledger `provenance.git_rev`

## Per-shard

- [ ] `prompt_id`, `text`, `slots` match `prompt_bank.jsonl` hash
- [ ] `--seed` logged as `latent_seed`
- [ ] `not_equal_cat_blip: true` in summary
- [ ] SD unloaded before BLIP (log line or memory drop)
- [ ] `summary.json` schema `blip-rerank-bon-v1` compatible
- [ ] Map to `binding-improvement-label-v1` with `record_id` SHA-256
- [ ] Append `ledger.jsonl` atomically (single writer process)

## Periodic

- [ ] `counters.json` matches ledger recount
- [ ] Eval wave JSON after each 500 successes (`TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md`)
- [ ] 1% Read sample on train; 100% Read on val successes
- [ ] Append milestone to `artifacts/IMPROVEMENT_LOG.md` (counts only — no invented Δ)

## Forbidden

- [ ] Do not claim Equal-cat 0.6135 clearance from this ledger
- [ ] Do not run BLIP scoring with `.venv` transformers 5.x
- [ ] Do not count `validation`/`test` rows toward 5k (`split_policy`)