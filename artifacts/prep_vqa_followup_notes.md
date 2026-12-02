# VQA follow-up (after heldout images)

## Ready assets

- CompBench BLIP-VQA source dataset: `alinikkhah2001/t2i-compbench-blipvqa-4aa4042` (pinned `4aa4042`, `verify_source` OK)
- BLIP checkpoint local: `artifacts/blip_vqa_checkpoint_v1/model_base_vqa_capfilt_large.pth`
  - SHA256: `7a7d546209f1ccfa8b3cd3a0138c53e0d1e95e4a4bc280bef8f67e20fe4925ae`
  - Dataset READY: `alinikkhah2001/blip-vqa-capfilt-large-official` (pth 1,446,244,375 bytes)
- Bert tokenizer already staged by `stage_reno_inputs` under teacher-inputs

## Gap in heldoutv6 notebook

`build_eval_pipeline_kaggle.py` only generates images. It optionally stages VQA dirs if CompBench is found under `/kaggle/working`, but:
1. CompBench was not attached/cloned
2. `heldout_images.stage_vqa` does not execute `BLIP_vqa.py`
3. Full scoring lives in `heldout_kaggle_runner.py` (needs `vqa_source`, `vqa_checkpoint`, `bert_dir`)

## Plan after heldoutv6 COMPLETE

1. Download heldout images + `generation.json` (exclude `teacher-inputs/memsave_source` experiments)
2. Confirm BLIP checkpoint dataset ready
3. Push VQA-only notebook attaching: heldout-images, CompBench, BLIP ckpt
4. Run official `BLIP_vqa.py --np_num 8` per category×method via `heldout_kaggle_runner` pattern
5. Fill `reports/results/auto/heldout_*.tex` from audited JSON — no invented metrics
