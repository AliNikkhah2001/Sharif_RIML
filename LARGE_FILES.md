# LARGE_FILES — what is NOT in git and where it lives

Generated 2026-12-04 (IRST) from the Mac working tree during the Step A snapshot. Per Ali (2026-12-04 17:03 IRST): large files are **not uploaded**; they are gitignored and cited here.

Where copies live:
- **Ali Mac**: `~/Documents/02 Research/Labs/RIML Sharif/Intro/<path>` (all rows below unless noted).
- **Mac backup bundle**: `~/Backups/sharif_riml_full_20261204.bundle` (all git refs incl. local-only history; untracked files are *not* in the bundle).
- **Laptop** (RTX 4050, Linux): `/home/ali/Documents/sharif_riml` — its own SD-Turbo/BLIP staging and the massive clear-feat campaign outputs (not inventoried).
- **Kaggle**: datasets `alinikkhah2001/{mapper-real-export-v1, mapper-selection-v1, teacher-test-180-v1, teacher-merged-1260-v1, heldout-images-png-v2}`, `alinikkhahiyan/teacher-merged-1260-v1`, `meysamaghili425354/{riml-clear-feat-ckpt-v1, riml-clear-feat-src-v1}`; kernel outputs of the teacher shards (primary/secondary accounts), the Lane-A gate (cyrus, meysam) and Lane-B long-run v2 (cyrus; Mac copy in `~/Documents/RIML_kaggle_outputs/`).
- **Upstream**: SD-Turbo / reward models via Hugging Face (`src/stage_reno_inputs.py`), BLIP-VQA weights (`src/stage_blip_vqa_weights.py`), T2I-CompBench (GitHub).

Machine-readable version with full sha256: `artifacts/LARGE_FILES_MANIFEST.json`.

## Local-only git refs (kept in backups, not pushed)

| Ref | SHA | Note |
|---|---|---|
| `publish-github` | `07babb5` | 2 unpushed commits; ~1.9 GB new blobs |
| `archive/mac-reflog-3` | `6d5b763` | pre-publish history / stash; contains ~5 GB checkpoints |
| `archive/mac-reflog-5` | `337ab32` | pre-publish history / stash; contains ~5 GB checkpoints |
| `archive/mac-reflog-6` | `f327e8c` | pre-publish history / stash; contains ~5 GB checkpoints |
| `archive/mac-stash-0` | `1e0b554` | pre-publish history / stash; contains ~5 GB checkpoints |
| `archive/mac-stash-1` | `908c103` | pre-publish history / stash; contains ~5 GB checkpoints |

## Ignored directories (summary)

| Directory | Files | Size |
|---|---:|---:|
| `artifacts/kaggle_cyrus_gate_download_pre_complete_bak/hf-cache/.cache/` | 5 | 0.0 MB |
| `artifacts/kaggle_cyrus_gate_download_pre_complete_bak/hf-cache/.cache/huggingface/` | 5 | 0.0 MB |
| `artifacts/kaggle_cyrus_gate_download_pre_complete_bak/hf-cache/.cache/huggingface/download/` | 4 | 0.0 MB |
| `artifacts/kaggle_cyrus_gate_v3_download/hf-cache/.cache/` | 5 | 0.0 MB |
| `artifacts/kaggle_cyrus_gate_v3_download/hf-cache/.cache/huggingface/` | 5 | 0.0 MB |
| `artifacts/kaggle_cyrus_gate_v3_download/hf-cache/.cache/huggingface/download/` | 4 | 0.0 MB |
| `artifacts/kaggle_cyrus_gate_v4_download/hf-cache/.cache/` | 5 | 0.0 MB |
| `artifacts/kaggle_cyrus_gate_v4_download/hf-cache/.cache/huggingface/` | 5 | 0.0 MB |
| `artifacts/kaggle_cyrus_gate_v4_download/hf-cache/.cache/huggingface/download/` | 4 | 0.0 MB |
| `artifacts/kaggle_teacher_downloads/` | 11,802 | 4,317.4 MB |
| `artifacts/kaggle_teacher_expscale0_primary_dl/` | 3,010 | 427.8 MB |
| `artifacts/kaggle_teacher_expscale1_primary_dl/` | 3,144 | 764.5 MB |
| `artifacts/kaggle_teacher_expscale_resume_r1/` | 6,163 | 876.1 MB |
| `data/external/T2I-CompBench/` | 299 | 75.2 MB |
| `data/external/blip/` | 1 | 1,446.2 MB |
| `data/raw/reno-staging/` | 1,772 | 18,869.8 MB |
| `reports/templates/layout-variants/archive-pdfs/` | 4 | 345.3 MB |
| `research/literature/papers/` | 97 | 1,651.5 MB |
| `teacher-expscale-shard-0-of-2/` | 83 | 9.2 MB |
| `teacher-fresh5-shard-1-of-2/` | 100 | 10.8 MB |

## Large / weight files (excluded)

| Path | Size | sha256 (prefix) | Reason |
|---|---:|---|---|
| `artifacts/amortize_tto_smoke/best.pt` | 0.2 MB | `90dfc728fefa3cef` | weights/archive |
| `artifacts/amortize_tto_smoke/last.pt` | 0.2 MB | `8e605502a994cd12` | weights/archive |
| `artifacts/amortize_tto_union/best.pt` | 0.2 MB | `d3cb2b67d9fa9315` | weights/archive |
| `artifacts/amortize_tto_union/last.pt` | 0.2 MB | `338ebb020ac479cf` | weights/archive |
| `artifacts/amortize_tto_v2/best.pt` | 0.2 MB | `69ddf8245cdee873` | weights/archive |
| `artifacts/amortize_tto_v2/best_pre_v2.pt` | 0.2 MB | `442b0103bd047922` | weights/archive |
| `artifacts/amortize_tto_v2/last.pt` | 0.2 MB | `895eef8e87077551` | weights/archive |
| `artifacts/amortize_tto_v3/best.pt` | 0.2 MB | `705f3494d2f5249b` | weights/archive |
| `artifacts/amortize_tto_v3/last.pt` | 0.2 MB | `1cf205f6ee1e5a54` | weights/archive |
| `artifacts/colab_short_reno_gate/colab_short_reno_gate_bundle.zip` | 0.0 MB | `771a32ac4d616d23` | weights/archive |
| `artifacts/heldout_complete_v9/heldout-images.zip` | 393.0 MB | `cb8bd5728df6ddc6` | gitignored |
| `artifacts/heldout_m3_regen_20261203T094100Z/heldout-images/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m3-output.npy` | 0.1 MB | `6c2bb5f228616855` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094100Z/heldout-images/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m3_4-output.npy` | 0.1 MB | `6c2bb5f228616855` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094100Z/heldout-images/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m3-output.npy` | 0.1 MB | `199f1f2971936806` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094100Z/heldout-images/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m3_4-output.npy` | 0.1 MB | `199f1f2971936806` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m3-output.npy` | 0.1 MB | `6c2bb5f228616855` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m3_4-output.npy` | 0.1 MB | `6c2bb5f228616855` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m3-output.npy` | 0.1 MB | `199f1f2971936806` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m3_4-output.npy` | 0.1 MB | `199f1f2971936806` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/m3-output.npy` | 0.1 MB | `1c692921117dbebc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/m3_4-output.npy` | 0.1 MB | `1c692921117dbebc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/m3-output.npy` | 0.1 MB | `6055480558a57df9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/m3_4-output.npy` | 0.1 MB | `6055480558a57df9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/m3-output.npy` | 0.1 MB | `0fa0111625a05d75` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/m3_4-output.npy` | 0.1 MB | `0fa0111625a05d75` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/m3-output.npy` | 0.1 MB | `85e45cd15674d8d5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/m3_4-output.npy` | 0.1 MB | `85e45cd15674d8d5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/m3-output.npy` | 0.1 MB | `2ab1f6f401978066` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/m3_4-output.npy` | 0.1 MB | `2ab1f6f401978066` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/m3-output.npy` | 0.1 MB | `f8ad35e13081a5d1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/m3_4-output.npy` | 0.1 MB | `f8ad35e13081a5d1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1554a0a9c4a0a12b13e35470fe4aaa57dd55a33200069ba8e7174b20335fb8f4/m3-output.npy` | 0.1 MB | `9f6cb7be27ad0844` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1554a0a9c4a0a12b13e35470fe4aaa57dd55a33200069ba8e7174b20335fb8f4/m3_4-output.npy` | 0.1 MB | `9f6cb7be27ad0844` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/15fd26fab917050f8c0a3915e5869cad3ee51c6c8cbbe51b4fa18460a5f37db6/m3-output.npy` | 0.1 MB | `cda3d50732646583` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/15fd26fab917050f8c0a3915e5869cad3ee51c6c8cbbe51b4fa18460a5f37db6/m3_4-output.npy` | 0.1 MB | `cda3d50732646583` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/16dd23d8c25840060089d42468b2217c9fd6ea92905555b452ddec90ce98dd5a/m3-output.npy` | 0.1 MB | `2a6923dc58ec2a83` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/16dd23d8c25840060089d42468b2217c9fd6ea92905555b452ddec90ce98dd5a/m3_4-output.npy` | 0.1 MB | `2a6923dc58ec2a83` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1701c0deba34606fcaf195aa3c6adee1b41d913fef34b7d0e9925f8e6c4e94ba/m3-output.npy` | 0.1 MB | `c0dabfbbe57e9d4a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1701c0deba34606fcaf195aa3c6adee1b41d913fef34b7d0e9925f8e6c4e94ba/m3_4-output.npy` | 0.1 MB | `c0dabfbbe57e9d4a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1aaf1a0e691dddbef6ce70f07b10ff313dff437e553a95b1fd06bfe33290da0e/m3-output.npy` | 0.1 MB | `24cfaf489a2bd946` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1aaf1a0e691dddbef6ce70f07b10ff313dff437e553a95b1fd06bfe33290da0e/m3_4-output.npy` | 0.1 MB | `24cfaf489a2bd946` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1b16788934fdeaf4b293c72898d57b927f2169095b641967a3192e09c2ac8ebf/m3-output.npy` | 0.1 MB | `bfb372ad63884970` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1b16788934fdeaf4b293c72898d57b927f2169095b641967a3192e09c2ac8ebf/m3_4-output.npy` | 0.1 MB | `bfb372ad63884970` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1b3038747f12a0b73aef99a05d73b4158f9c6cf00e25e5d91b8be59ca7c71223/m3-output.npy` | 0.1 MB | `bdbb45db8c353fae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1b3038747f12a0b73aef99a05d73b4158f9c6cf00e25e5d91b8be59ca7c71223/m3_4-output.npy` | 0.1 MB | `bdbb45db8c353fae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1bb89717ef3874a65d7097d762fe1c441d4e3511429c18c701a740296554d1cc/m3-output.npy` | 0.1 MB | `075e251acc3a564c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1bb89717ef3874a65d7097d762fe1c441d4e3511429c18c701a740296554d1cc/m3_4-output.npy` | 0.1 MB | `075e251acc3a564c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1eec94dcf793978a6b4232509654a63509bc1b2a13db76b0d4ea245aa5610055/m3-output.npy` | 0.1 MB | `80188534bbf0ca76` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/1eec94dcf793978a6b4232509654a63509bc1b2a13db76b0d4ea245aa5610055/m3_4-output.npy` | 0.1 MB | `80188534bbf0ca76` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/20ac917ed78d2414808351b1728ca382e4c0c3e8edfcc34904b59162f6c48972/m3-output.npy` | 0.1 MB | `ca180f19a1ce0cf9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/20ac917ed78d2414808351b1728ca382e4c0c3e8edfcc34904b59162f6c48972/m3_4-output.npy` | 0.1 MB | `ca180f19a1ce0cf9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/20beb68f8fad455c1e30bbb279bf374e68c12483e8afa505f2a251a19daa990c/m3-output.npy` | 0.1 MB | `aa08de5074479fbc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/20beb68f8fad455c1e30bbb279bf374e68c12483e8afa505f2a251a19daa990c/m3_4-output.npy` | 0.1 MB | `aa08de5074479fbc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2123f685c230626acfc519fc47ec9c6fefbed208234ffb8d0de2cef4728cbe1e/m3-output.npy` | 0.1 MB | `7d4eded1d2a674b2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2123f685c230626acfc519fc47ec9c6fefbed208234ffb8d0de2cef4728cbe1e/m3_4-output.npy` | 0.1 MB | `7d4eded1d2a674b2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/21f1f24c73a419299698c31485002bdb3f076c9465f5c8259a5c9cf79985a1d0/m3-output.npy` | 0.1 MB | `8172380aad6987ac` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/21f1f24c73a419299698c31485002bdb3f076c9465f5c8259a5c9cf79985a1d0/m3_4-output.npy` | 0.1 MB | `8172380aad6987ac` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2326d2577f3598fb74c19dd88bec81a083c1c9a1356ba968c35cbb652e869ddd/m3-output.npy` | 0.1 MB | `1077f676b1f4a2dc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2326d2577f3598fb74c19dd88bec81a083c1c9a1356ba968c35cbb652e869ddd/m3_4-output.npy` | 0.1 MB | `1077f676b1f4a2dc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/24670b4fc47117073056be9acaaaa4b47efb87129061ace6144836b5df572cce/m3-output.npy` | 0.1 MB | `30e530cb9ac7d0d8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/24670b4fc47117073056be9acaaaa4b47efb87129061ace6144836b5df572cce/m3_4-output.npy` | 0.1 MB | `30e530cb9ac7d0d8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2706ab340c329a5d011cd8fd894f9a68393ce96f8e4009916755b9be81bd1f5e/m3-output.npy` | 0.1 MB | `73ea4b71a4a5dd11` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2706ab340c329a5d011cd8fd894f9a68393ce96f8e4009916755b9be81bd1f5e/m3_4-output.npy` | 0.1 MB | `73ea4b71a4a5dd11` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2763367b3120b60c4dffd7ee0037f6d47d4da0b495b3ad08c6048276a4819ea3/m3-output.npy` | 0.1 MB | `f0d063a4c2c04b0a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2763367b3120b60c4dffd7ee0037f6d47d4da0b495b3ad08c6048276a4819ea3/m3_4-output.npy` | 0.1 MB | `f0d063a4c2c04b0a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/27e723c4f90012048b5ffaad0bbf933f379443eeaf60cc6335b672f22433e3a8/m3-output.npy` | 0.1 MB | `84c5c2c5e4eb19f8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/27e723c4f90012048b5ffaad0bbf933f379443eeaf60cc6335b672f22433e3a8/m3_4-output.npy` | 0.1 MB | `84c5c2c5e4eb19f8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/281ec7a684c8d101e7426bae571afa52f2e5fa0006cc1eda4d19e422f61970cf/m3-output.npy` | 0.1 MB | `8635f55109a35359` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/281ec7a684c8d101e7426bae571afa52f2e5fa0006cc1eda4d19e422f61970cf/m3_4-output.npy` | 0.1 MB | `8635f55109a35359` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2827dd3c24c108438b55aa92534419e42209296b9d8b77ce63db5e77d3cfbc51/m3-output.npy` | 0.1 MB | `212ada9726b2f95e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2827dd3c24c108438b55aa92534419e42209296b9d8b77ce63db5e77d3cfbc51/m3_4-output.npy` | 0.1 MB | `212ada9726b2f95e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2b6d3a18745491296868a3ddfc215eb6d25a65f6477bb6f9408b67649ba15758/m3-output.npy` | 0.1 MB | `28887531ec07d9da` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/2b6d3a18745491296868a3ddfc215eb6d25a65f6477bb6f9408b67649ba15758/m3_4-output.npy` | 0.1 MB | `28887531ec07d9da` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/32e08f6613a9393dcb75698afc36e5184f6705008386a006cb994da124e88d61/m3-output.npy` | 0.1 MB | `8fb663fe66bbc4cb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/32e08f6613a9393dcb75698afc36e5184f6705008386a006cb994da124e88d61/m3_4-output.npy` | 0.1 MB | `8fb663fe66bbc4cb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/33ba910f7ab8990a4880e662965ef771877c88bfd681e3d3b136f3099271f57c/m3-output.npy` | 0.1 MB | `074ee06c8367f61c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/33ba910f7ab8990a4880e662965ef771877c88bfd681e3d3b136f3099271f57c/m3_4-output.npy` | 0.1 MB | `074ee06c8367f61c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/34012ab5b4655032a5eb419171882678d3b7e32d44deb35dc68ae1d8eb4c05d5/m3-output.npy` | 0.1 MB | `d63a0171f33564b8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/34012ab5b4655032a5eb419171882678d3b7e32d44deb35dc68ae1d8eb4c05d5/m3_4-output.npy` | 0.1 MB | `d63a0171f33564b8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3486fbd6b6879a8f2186e37c072fa91ac896c7afc7d944376edd758ec7774d7d/m3-output.npy` | 0.1 MB | `8db6fd589a39a3bc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3486fbd6b6879a8f2186e37c072fa91ac896c7afc7d944376edd758ec7774d7d/m3_4-output.npy` | 0.1 MB | `8db6fd589a39a3bc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3520fd37f7e51741ad5375e57d2c4a6ede6db980d6827d09fbac7ce6737a78db/m3-output.npy` | 0.1 MB | `92fee985c522f9e7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3520fd37f7e51741ad5375e57d2c4a6ede6db980d6827d09fbac7ce6737a78db/m3_4-output.npy` | 0.1 MB | `92fee985c522f9e7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/37de111d7005941d350ea3b421eb12467e262c41bce1a25b2c21714230ef4577/m3-output.npy` | 0.1 MB | `89cf2fd208ebfd97` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/37de111d7005941d350ea3b421eb12467e262c41bce1a25b2c21714230ef4577/m3_4-output.npy` | 0.1 MB | `89cf2fd208ebfd97` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/38a5e4fef0b336485e263db43849f10c3f4e7b46969ea6e35c303a23532e0a8c/m3-output.npy` | 0.1 MB | `9b3353a7198972dd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/38a5e4fef0b336485e263db43849f10c3f4e7b46969ea6e35c303a23532e0a8c/m3_4-output.npy` | 0.1 MB | `9b3353a7198972dd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3c1aa1cfcab5591e8e4d5141c4829d2baa242cee1169b6cf2c7d5a8ee66d5db6/m3-output.npy` | 0.1 MB | `3e7fe293251b09f4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3c1aa1cfcab5591e8e4d5141c4829d2baa242cee1169b6cf2c7d5a8ee66d5db6/m3_4-output.npy` | 0.1 MB | `3e7fe293251b09f4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3c91272a2352c31fff17b11b030d54cfc9969a7baa1eab75c49e9b52a3a108af/m3-output.npy` | 0.1 MB | `dc2c68cffe7d70c8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3c91272a2352c31fff17b11b030d54cfc9969a7baa1eab75c49e9b52a3a108af/m3_4-output.npy` | 0.1 MB | `dc2c68cffe7d70c8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3e9cc8fcd41cc13b4a6f4117fc9843ef71704437cccb4d92f83f61666247c9bc/m3-output.npy` | 0.1 MB | `cd93320286ce94c6` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3e9cc8fcd41cc13b4a6f4117fc9843ef71704437cccb4d92f83f61666247c9bc/m3_4-output.npy` | 0.1 MB | `cd93320286ce94c6` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3f704be27fd42a2b2fff0df5908e09003754894e9d88f7c544976727a2c04431/m3-output.npy` | 0.1 MB | `dbd4197e700d5696` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/3f704be27fd42a2b2fff0df5908e09003754894e9d88f7c544976727a2c04431/m3_4-output.npy` | 0.1 MB | `dbd4197e700d5696` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/419308aff57b5be2aa11ae89e9a44497f77bef0f5c908d77dba5c07e9a70434b/m3-output.npy` | 0.1 MB | `b7a3a6d175fd7d0e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/419308aff57b5be2aa11ae89e9a44497f77bef0f5c908d77dba5c07e9a70434b/m3_4-output.npy` | 0.1 MB | `b7a3a6d175fd7d0e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/41f5af5b0c0cf69c3930acda4c2e576ebf0810ecf81f6df06babffe8522a4fbd/m3-output.npy` | 0.1 MB | `b739afeadbc3829d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/41f5af5b0c0cf69c3930acda4c2e576ebf0810ecf81f6df06babffe8522a4fbd/m3_4-output.npy` | 0.1 MB | `b739afeadbc3829d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/42b6a91f186a229cae89c45091f5d47250d233f5451d7e5dfbbbcc02a9979de5/m3-output.npy` | 0.1 MB | `4665af810e76a1f3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/42b6a91f186a229cae89c45091f5d47250d233f5451d7e5dfbbbcc02a9979de5/m3_4-output.npy` | 0.1 MB | `4665af810e76a1f3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/446eb1d48e99e8250540522c64fb257832f99140e0095347b9d1d80b630da955/m3-output.npy` | 0.1 MB | `455917f17df506b1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/446eb1d48e99e8250540522c64fb257832f99140e0095347b9d1d80b630da955/m3_4-output.npy` | 0.1 MB | `455917f17df506b1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/45ab605b3c5c05cc66a928012fc661cf0a40f500a316ef5a6a4be548a01c4174/m3-output.npy` | 0.1 MB | `7174da9f7a3c2956` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/45ab605b3c5c05cc66a928012fc661cf0a40f500a316ef5a6a4be548a01c4174/m3_4-output.npy` | 0.1 MB | `7174da9f7a3c2956` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4ae71ee3d0bc061e710e3297891b026a29b041b54dbe04c63aea81ba7c167a7e/m3-output.npy` | 0.1 MB | `051cc2e4949dd69e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4ae71ee3d0bc061e710e3297891b026a29b041b54dbe04c63aea81ba7c167a7e/m3_4-output.npy` | 0.1 MB | `051cc2e4949dd69e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4eb3ed0f981acc96d0cbd552db30720e59682aa44d6c9b1649a8c467ff5a01cc/m3-output.npy` | 0.1 MB | `a5404dddb2064f79` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4eb3ed0f981acc96d0cbd552db30720e59682aa44d6c9b1649a8c467ff5a01cc/m3_4-output.npy` | 0.1 MB | `a5404dddb2064f79` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4f3599caab134cb728b9701b89ae82b1a958e86e01a584334d34281dac313d7c/m3-output.npy` | 0.1 MB | `b1ac05a0a579ec14` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4f3599caab134cb728b9701b89ae82b1a958e86e01a584334d34281dac313d7c/m3_4-output.npy` | 0.1 MB | `b1ac05a0a579ec14` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4f52c8aeb080091880c671fc1e17b197bc17730f6c10f88118149ee962ab3540/m3-output.npy` | 0.1 MB | `ec01484373a5c63c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4f52c8aeb080091880c671fc1e17b197bc17730f6c10f88118149ee962ab3540/m3_4-output.npy` | 0.1 MB | `ec01484373a5c63c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4fbbb3a78c588814061e9b64353f9503f2fb82cf2abdee3cb09cc1654f95c7ac/m3-output.npy` | 0.1 MB | `197ef06e9facddd1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4fbbb3a78c588814061e9b64353f9503f2fb82cf2abdee3cb09cc1654f95c7ac/m3_4-output.npy` | 0.1 MB | `197ef06e9facddd1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4fcf1747e6e11541935ac460c2f91ecdda9713babb954109784b500118bce452/m3-output.npy` | 0.1 MB | `34d90b0ce08df613` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/4fcf1747e6e11541935ac460c2f91ecdda9713babb954109784b500118bce452/m3_4-output.npy` | 0.1 MB | `34d90b0ce08df613` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/5129b0b6865bc48fc4c12293c92d910ce2bb7ca6668d7becdd2a8c3044ec71ff/m3-output.npy` | 0.1 MB | `e6f0c844d7fb6cbe` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/5129b0b6865bc48fc4c12293c92d910ce2bb7ca6668d7becdd2a8c3044ec71ff/m3_4-output.npy` | 0.1 MB | `e6f0c844d7fb6cbe` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/529f7e0a6bd55f6b7dbd11624bcd6937911283fdbe4f8e7f1a92ac61511b6d03/m3-output.npy` | 0.1 MB | `b1ea6cf5e09a488d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/529f7e0a6bd55f6b7dbd11624bcd6937911283fdbe4f8e7f1a92ac61511b6d03/m3_4-output.npy` | 0.1 MB | `b1ea6cf5e09a488d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/5484b17cd5e8d7a871dfdab9cffecbc3569067a788f564714ffa486b762776f4/m3-output.npy` | 0.1 MB | `cb137a25e2c98271` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/5484b17cd5e8d7a871dfdab9cffecbc3569067a788f564714ffa486b762776f4/m3_4-output.npy` | 0.1 MB | `cb137a25e2c98271` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/551be9d12f857c83d6e2f211bec1874a3ddda0107e9c1c1ee3e3ce1f4de0312c/m3-output.npy` | 0.1 MB | `3f4c14f24418b5bb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/551be9d12f857c83d6e2f211bec1874a3ddda0107e9c1c1ee3e3ce1f4de0312c/m3_4-output.npy` | 0.1 MB | `3f4c14f24418b5bb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/56dd59f9c7bf2ce831066c5a2f5291564027eb5488f7490b9e98815c7bc262e7/m3-output.npy` | 0.1 MB | `1b8a792c0b1a8382` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/56dd59f9c7bf2ce831066c5a2f5291564027eb5488f7490b9e98815c7bc262e7/m3_4-output.npy` | 0.1 MB | `1b8a792c0b1a8382` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/59d1f3040feacd1c507229de66ff900fab6f376f047981864a578b96b18f4bfd/m3-output.npy` | 0.1 MB | `9a1f1f02c4ed0186` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/59d1f3040feacd1c507229de66ff900fab6f376f047981864a578b96b18f4bfd/m3_4-output.npy` | 0.1 MB | `9a1f1f02c4ed0186` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/59e3334046c78397a6ae149b7aaf6bab746c2d92a4a587480c8a34c575155cb4/m3-output.npy` | 0.1 MB | `85df1b0ecc5aa1ee` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/59e3334046c78397a6ae149b7aaf6bab746c2d92a4a587480c8a34c575155cb4/m3_4-output.npy` | 0.1 MB | `85df1b0ecc5aa1ee` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/5f4c7b00dbc69a57d4437616d8ae2e033c9d0000ffee22b7a34dc155902bb848/m3-output.npy` | 0.1 MB | `bb828bcb808c20ec` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/5f4c7b00dbc69a57d4437616d8ae2e033c9d0000ffee22b7a34dc155902bb848/m3_4-output.npy` | 0.1 MB | `bb828bcb808c20ec` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/624bb81e666912140b69b76b9d2231aae11f92cd30a3a8d938ce887c99611695/m3-output.npy` | 0.1 MB | `d11c2b827bc19a38` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/624bb81e666912140b69b76b9d2231aae11f92cd30a3a8d938ce887c99611695/m3_4-output.npy` | 0.1 MB | `d11c2b827bc19a38` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/63ac5b3a36b32331b3806db71242e859472ecb4cfc2c1d0102624fdccb476168/m3-output.npy` | 0.1 MB | `9e0929f6c4c365b1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/63ac5b3a36b32331b3806db71242e859472ecb4cfc2c1d0102624fdccb476168/m3_4-output.npy` | 0.1 MB | `9e0929f6c4c365b1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/64b970b22607138c0220df0e0805cc425eae85b0610552490c8f5f31608ef19f/m3-output.npy` | 0.1 MB | `a43d21d25750ed6b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/64b970b22607138c0220df0e0805cc425eae85b0610552490c8f5f31608ef19f/m3_4-output.npy` | 0.1 MB | `a43d21d25750ed6b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/66cbb8b2f2deed71650a8efa4a0a72694173c9275d90369ce118e71dbe48e3db/m3-output.npy` | 0.1 MB | `41b60b75f1da2b9a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/66cbb8b2f2deed71650a8efa4a0a72694173c9275d90369ce118e71dbe48e3db/m3_4-output.npy` | 0.1 MB | `41b60b75f1da2b9a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/67660317a71ada983d2a1866ff80ccf8f291b4fa93122d74fa0a77a2c2c8e993/m3-output.npy` | 0.1 MB | `df02bd77f3dd68ba` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/67660317a71ada983d2a1866ff80ccf8f291b4fa93122d74fa0a77a2c2c8e993/m3_4-output.npy` | 0.1 MB | `df02bd77f3dd68ba` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/6769cef626640e84c7bb449110c90fa2864ea090f10e5a83d3a170f687eb7ca0/m3-output.npy` | 0.1 MB | `df9a5671af8a8ca1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/6769cef626640e84c7bb449110c90fa2864ea090f10e5a83d3a170f687eb7ca0/m3_4-output.npy` | 0.1 MB | `df9a5671af8a8ca1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/68047ce219eaaf5a278ab658bf399b4d7ffb378439272ff54e7f57491de72964/m3-output.npy` | 0.1 MB | `e37479f92dcbd4a0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/68047ce219eaaf5a278ab658bf399b4d7ffb378439272ff54e7f57491de72964/m3_4-output.npy` | 0.1 MB | `e37479f92dcbd4a0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/68ed29fb5aeb5dc62483d970723885808b9056d70deece6527398fb98d4321c2/m3-output.npy` | 0.1 MB | `6a15d63bef76c458` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/68ed29fb5aeb5dc62483d970723885808b9056d70deece6527398fb98d4321c2/m3_4-output.npy` | 0.1 MB | `6a15d63bef76c458` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/69048688ed91ce5a7a49762e3d2da138ad6e95469718860f7f52c32908ebdd6c/m3-output.npy` | 0.1 MB | `fa5baf0565a26d00` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/69048688ed91ce5a7a49762e3d2da138ad6e95469718860f7f52c32908ebdd6c/m3_4-output.npy` | 0.1 MB | `fa5baf0565a26d00` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/699f2cb4e8d24c144650b542232ed42ab87bac05c9d1884d11ad1bd29eb226d5/m3-output.npy` | 0.1 MB | `ecd9c521546d7a39` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/699f2cb4e8d24c144650b542232ed42ab87bac05c9d1884d11ad1bd29eb226d5/m3_4-output.npy` | 0.1 MB | `ecd9c521546d7a39` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/6d958ce1d7d29b5e4720dd8251f6e167ca0464c06667601f733cc6f600f7469d/m3-output.npy` | 0.1 MB | `1441a869557f2b4c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/6d958ce1d7d29b5e4720dd8251f6e167ca0464c06667601f733cc6f600f7469d/m3_4-output.npy` | 0.1 MB | `1441a869557f2b4c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/6f1dfca017a78c6271148ca86e634ed912c4ff5e546a8f4bc198efa726a0a7b6/m3-output.npy` | 0.1 MB | `7541e9100acd35ed` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/6f1dfca017a78c6271148ca86e634ed912c4ff5e546a8f4bc198efa726a0a7b6/m3_4-output.npy` | 0.1 MB | `7541e9100acd35ed` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/6f65f336a8ba8410749138076c91dcef2cc955dee3be73dab7dc00721d1f3aef/m3-output.npy` | 0.1 MB | `fc8edca8e9d5ae7a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/6f65f336a8ba8410749138076c91dcef2cc955dee3be73dab7dc00721d1f3aef/m3_4-output.npy` | 0.1 MB | `fc8edca8e9d5ae7a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/71ce218bf98004cf4b2e3eb1909c7dec71dfa3e1d5d6a4996df754243fd2904e/m3-output.npy` | 0.1 MB | `9fe26ccf4fa1b949` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/71ce218bf98004cf4b2e3eb1909c7dec71dfa3e1d5d6a4996df754243fd2904e/m3_4-output.npy` | 0.1 MB | `9fe26ccf4fa1b949` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/744e798d0e8cb7ece9695a6345a2da458054dd9f90dfd01c5aeb740d316ed84a/m3-output.npy` | 0.1 MB | `4cbf02058ad0ea4c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/744e798d0e8cb7ece9695a6345a2da458054dd9f90dfd01c5aeb740d316ed84a/m3_4-output.npy` | 0.1 MB | `4cbf02058ad0ea4c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7687183b7904bcf395ff98b8d03872d2ea4e17893dc652e3b84303dbc299c3dc/m3-output.npy` | 0.1 MB | `84724001b8997d08` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7687183b7904bcf395ff98b8d03872d2ea4e17893dc652e3b84303dbc299c3dc/m3_4-output.npy` | 0.1 MB | `84724001b8997d08` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7769816c9ea82fbf59b8244e13b2b3641bb20bd01db891ee3f2f9b3e58ef1871/m3-output.npy` | 0.1 MB | `537acf4522ca13f2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7769816c9ea82fbf59b8244e13b2b3641bb20bd01db891ee3f2f9b3e58ef1871/m3_4-output.npy` | 0.1 MB | `537acf4522ca13f2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/77c10054132b8a39e5b86ba7230713cc9af6a4466c664381cfbc3b195f2b7162/m3-output.npy` | 0.1 MB | `15076a570dae5ebd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/77c10054132b8a39e5b86ba7230713cc9af6a4466c664381cfbc3b195f2b7162/m3_4-output.npy` | 0.1 MB | `15076a570dae5ebd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7b7025adce312769ef99f95b92cb33b60b104cf196f7eb18e3dc2ffcd2caa107/m3-output.npy` | 0.1 MB | `7e57cbe5045e022e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7b7025adce312769ef99f95b92cb33b60b104cf196f7eb18e3dc2ffcd2caa107/m3_4-output.npy` | 0.1 MB | `7e57cbe5045e022e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7f0c293c92deaa9bb93d727df77331534580533f3502296409a55cbefc463b0c/m3-output.npy` | 0.1 MB | `5b5fd7cd61586cee` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7f0c293c92deaa9bb93d727df77331534580533f3502296409a55cbefc463b0c/m3_4-output.npy` | 0.1 MB | `5b5fd7cd61586cee` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7f37e225a4ac7eb6c1b34a158e2d6a1ce1e917f71be725c08ba91fbfd6e7923c/m3-output.npy` | 0.1 MB | `728a824100fe849c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/7f37e225a4ac7eb6c1b34a158e2d6a1ce1e917f71be725c08ba91fbfd6e7923c/m3_4-output.npy` | 0.1 MB | `728a824100fe849c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8325341ebe775895180d0c648c95c70a5d65c29db08bc4fc3b29380937c66a69/m3-output.npy` | 0.1 MB | `336ff0d929d7ba53` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8325341ebe775895180d0c648c95c70a5d65c29db08bc4fc3b29380937c66a69/m3_4-output.npy` | 0.1 MB | `336ff0d929d7ba53` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/847cec123ccbcf069b217b2a80112ec3b6a92d69caa7257e889fd80342b7abfd/m3-output.npy` | 0.1 MB | `1b6bc132b2ad84cf` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/847cec123ccbcf069b217b2a80112ec3b6a92d69caa7257e889fd80342b7abfd/m3_4-output.npy` | 0.1 MB | `1b6bc132b2ad84cf` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/849572f41716fb0f21d73700da4ed6593ab52f301c8d11ddca7fef65f5f82e02/m3-output.npy` | 0.1 MB | `5a6301000ef52806` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/849572f41716fb0f21d73700da4ed6593ab52f301c8d11ddca7fef65f5f82e02/m3_4-output.npy` | 0.1 MB | `5a6301000ef52806` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/860ed59d49cdf004f7ae9a5f54f6a3504bd654563ef1fdd6486bf87b37440871/m3-output.npy` | 0.1 MB | `565d4cac9d9e870c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/860ed59d49cdf004f7ae9a5f54f6a3504bd654563ef1fdd6486bf87b37440871/m3_4-output.npy` | 0.1 MB | `565d4cac9d9e870c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/879945d49272fa5a8f9e4d98134423f711919ac2e7aaba2d3518069abf3bc50f/m3-output.npy` | 0.1 MB | `be079a95b9435bad` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/879945d49272fa5a8f9e4d98134423f711919ac2e7aaba2d3518069abf3bc50f/m3_4-output.npy` | 0.1 MB | `be079a95b9435bad` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/87e3a5315efa153a0a44127b959d3b18d044769e4bdf3c7e467c6fd5f9848da5/m3-output.npy` | 0.1 MB | `52e41616c3f4b6d3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/87e3a5315efa153a0a44127b959d3b18d044769e4bdf3c7e467c6fd5f9848da5/m3_4-output.npy` | 0.1 MB | `52e41616c3f4b6d3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8809d284a05515bc1224876547fca658467c56bad9e1e8a079ffb8a22171363d/m3-output.npy` | 0.1 MB | `5d25fa254719850a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8809d284a05515bc1224876547fca658467c56bad9e1e8a079ffb8a22171363d/m3_4-output.npy` | 0.1 MB | `5d25fa254719850a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8a62b4138be587c1e9a689daca31db444f49d9e5425c6c4943ef69573c0abb70/m3-output.npy` | 0.1 MB | `de83ae9a9ed2b84e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8a62b4138be587c1e9a689daca31db444f49d9e5425c6c4943ef69573c0abb70/m3_4-output.npy` | 0.1 MB | `de83ae9a9ed2b84e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8c47c237418ab23e6faf0d7211d3773f2533bbe635d91072cfed88256c75d030/m3-output.npy` | 0.1 MB | `99beca90f70b50e5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8c47c237418ab23e6faf0d7211d3773f2533bbe635d91072cfed88256c75d030/m3_4-output.npy` | 0.1 MB | `99beca90f70b50e5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8d0eb24192a28bfd5000f71473f5165e3e5bdf0fff4cea16858374c45b4a5c0b/m3-output.npy` | 0.1 MB | `da04d1d95102b2ae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8d0eb24192a28bfd5000f71473f5165e3e5bdf0fff4cea16858374c45b4a5c0b/m3_4-output.npy` | 0.1 MB | `da04d1d95102b2ae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8ddb632488a2d7abdb2a37d76d68968552f2bd7d7c5101224b931f600cfd642f/m3-output.npy` | 0.1 MB | `51847f2db1851011` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8ddb632488a2d7abdb2a37d76d68968552f2bd7d7c5101224b931f600cfd642f/m3_4-output.npy` | 0.1 MB | `51847f2db1851011` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8e9d8b7c415f8affb2c30dc7090c9902e1f526ff932a82a40a9c568f7b807713/m3-output.npy` | 0.1 MB | `eea65629ee0120b7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8e9d8b7c415f8affb2c30dc7090c9902e1f526ff932a82a40a9c568f7b807713/m3_4-output.npy` | 0.1 MB | `eea65629ee0120b7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8fa9918b8081f01a54295f527d5ac6fa8aab2893ddd9c6b25482fb5df526e5e6/m3-output.npy` | 0.1 MB | `f91ab4dd3beda30d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/8fa9918b8081f01a54295f527d5ac6fa8aab2893ddd9c6b25482fb5df526e5e6/m3_4-output.npy` | 0.1 MB | `f91ab4dd3beda30d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/91a466167ff01bd90725f78d288fae7f772b65f0a7e9f309e5bac78054e4ddb4/m3-output.npy` | 0.1 MB | `5a395f8b7507a768` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/91a466167ff01bd90725f78d288fae7f772b65f0a7e9f309e5bac78054e4ddb4/m3_4-output.npy` | 0.1 MB | `5a395f8b7507a768` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9545ed5aa30c382b3e0ebeb051f29f355813cbf4133b1ae5fb402f69955ca549/m3-output.npy` | 0.1 MB | `3e7a2c2abd6a8847` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9545ed5aa30c382b3e0ebeb051f29f355813cbf4133b1ae5fb402f69955ca549/m3_4-output.npy` | 0.1 MB | `3e7a2c2abd6a8847` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/973ad439401b6a429229d39d6937cb4a53c33bdb11f11d2b3d7895449a1eafad/m3-output.npy` | 0.1 MB | `c55095cf28bbe169` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/973ad439401b6a429229d39d6937cb4a53c33bdb11f11d2b3d7895449a1eafad/m3_4-output.npy` | 0.1 MB | `c55095cf28bbe169` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/98a5dff111134646e6d53d513309f5b2843bd832e5ac5812c468ce3a9162486c/m3-output.npy` | 0.1 MB | `0dc494a5c60e1f80` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/98a5dff111134646e6d53d513309f5b2843bd832e5ac5812c468ce3a9162486c/m3_4-output.npy` | 0.1 MB | `0dc494a5c60e1f80` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/99fa03fbbcacf8277813a8c1cdafc519b569a1a23063b966972565598f8c84ec/m3-output.npy` | 0.1 MB | `63862df2f1e21984` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/99fa03fbbcacf8277813a8c1cdafc519b569a1a23063b966972565598f8c84ec/m3_4-output.npy` | 0.1 MB | `63862df2f1e21984` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9a2f33b6b88430ff25d738fe22a28b79d9e8570c220571c764102346516565eb/m3-output.npy` | 0.1 MB | `613c594ca40745f1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9a2f33b6b88430ff25d738fe22a28b79d9e8570c220571c764102346516565eb/m3_4-output.npy` | 0.1 MB | `613c594ca40745f1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9a8e427f7c52506aa01b93ffc1c3eb01c5d503f8a5c4392464acf51395251ece/m3-output.npy` | 0.1 MB | `fd5a0e673cf6497c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9a8e427f7c52506aa01b93ffc1c3eb01c5d503f8a5c4392464acf51395251ece/m3_4-output.npy` | 0.1 MB | `fd5a0e673cf6497c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9b31a340bce4dde245d1afff96ccfb00260fbad3489dc33552f97e3c4386fa17/m3-output.npy` | 0.1 MB | `8cef685035eccfbb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9b31a340bce4dde245d1afff96ccfb00260fbad3489dc33552f97e3c4386fa17/m3_4-output.npy` | 0.1 MB | `8cef685035eccfbb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9c2917abffde1050d6b0cd016ba186b52a94111c4cd194a576efb25459082057/m3-output.npy` | 0.1 MB | `2cce7c375385fa07` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9c2917abffde1050d6b0cd016ba186b52a94111c4cd194a576efb25459082057/m3_4-output.npy` | 0.1 MB | `2cce7c375385fa07` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9d28b1726aab7cd66e75de60a83093e28c55d5252bb7051f483a9d312b932860/m3-output.npy` | 0.1 MB | `4cb14a987f2ba81a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/9d28b1726aab7cd66e75de60a83093e28c55d5252bb7051f483a9d312b932860/m3_4-output.npy` | 0.1 MB | `4cb14a987f2ba81a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a0234cd88c1645701e83173e2c0b126b4314c7e9756eefdf21097e2f5d1255ff/m3-output.npy` | 0.1 MB | `69ca284cc32600f2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a0234cd88c1645701e83173e2c0b126b4314c7e9756eefdf21097e2f5d1255ff/m3_4-output.npy` | 0.1 MB | `69ca284cc32600f2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a08ca04118aa9cc20c8c1a24eeeef0c4f9d5a79a71aa678769b0e6d328700fc6/m3-output.npy` | 0.1 MB | `9cfbe2e6675dab1c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a08ca04118aa9cc20c8c1a24eeeef0c4f9d5a79a71aa678769b0e6d328700fc6/m3_4-output.npy` | 0.1 MB | `9cfbe2e6675dab1c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a0ebeed3c0b9f4e8f1c576cb5fd7e06d619fe5e20c5daf0e9478a87e32644c8d/m3-output.npy` | 0.1 MB | `d89bfda720cdf6aa` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a0ebeed3c0b9f4e8f1c576cb5fd7e06d619fe5e20c5daf0e9478a87e32644c8d/m3_4-output.npy` | 0.1 MB | `d89bfda720cdf6aa` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a2ab8542d4c577f1b64d81abbbe47f1f5cee412c32035664160b720f46621f9c/m3-output.npy` | 0.1 MB | `d494cb729f98320f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a2ab8542d4c577f1b64d81abbbe47f1f5cee412c32035664160b720f46621f9c/m3_4-output.npy` | 0.1 MB | `d494cb729f98320f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a2cd37ebd5db6391e79159322537ae1cdeb319ad2d68a382e6d5839c25ed4c8b/m3-output.npy` | 0.1 MB | `140833eab9f313e1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a2cd37ebd5db6391e79159322537ae1cdeb319ad2d68a382e6d5839c25ed4c8b/m3_4-output.npy` | 0.1 MB | `140833eab9f313e1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a2ee51046b62e8a34a7dc92d2f47d5b13116c5b96127c6ee65d606959e407b56/m3-output.npy` | 0.1 MB | `2c570d510b5af2dd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a2ee51046b62e8a34a7dc92d2f47d5b13116c5b96127c6ee65d606959e407b56/m3_4-output.npy` | 0.1 MB | `2c570d510b5af2dd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a59e3e4c1397a8aa1d3fadf27f65c39d72899d0d23bb2f151f4082b08a50a4c1/m3-output.npy` | 0.1 MB | `602353afe32cb5f7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a59e3e4c1397a8aa1d3fadf27f65c39d72899d0d23bb2f151f4082b08a50a4c1/m3_4-output.npy` | 0.1 MB | `602353afe32cb5f7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a5d74790c3889b5155ac09294c4fe369508814677040ac47e7f8bfe6c51d38ac/m3-output.npy` | 0.1 MB | `8833420116bba54c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a5d74790c3889b5155ac09294c4fe369508814677040ac47e7f8bfe6c51d38ac/m3_4-output.npy` | 0.1 MB | `8833420116bba54c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a718535b6e55cf51a8502d5a11b3b57002cb576a9a57308d983457cf16d70a4b/m3-output.npy` | 0.1 MB | `0d592f2b59bbc84b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a718535b6e55cf51a8502d5a11b3b57002cb576a9a57308d983457cf16d70a4b/m3_4-output.npy` | 0.1 MB | `0d592f2b59bbc84b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a989a4e1e228a13962fb2c25a6a4b22fdf3cdac7a3838369b1d7c4bfc1bb0a27/m3-output.npy` | 0.1 MB | `40d2fea8c1eadf8d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/a989a4e1e228a13962fb2c25a6a4b22fdf3cdac7a3838369b1d7c4bfc1bb0a27/m3_4-output.npy` | 0.1 MB | `40d2fea8c1eadf8d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ab55d1f14527e66c598b28a929265f0a6802a3dabda6b23f4c96ce29ef2b521b/m3-output.npy` | 0.1 MB | `ee9d010fe0d42386` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ab55d1f14527e66c598b28a929265f0a6802a3dabda6b23f4c96ce29ef2b521b/m3_4-output.npy` | 0.1 MB | `ee9d010fe0d42386` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ac27128c98ec33a02f9f2d371397fc7550bfbfb96f90370a3eae10fb50f4f503/m3-output.npy` | 0.1 MB | `a4844480688923e9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ac27128c98ec33a02f9f2d371397fc7550bfbfb96f90370a3eae10fb50f4f503/m3_4-output.npy` | 0.1 MB | `a4844480688923e9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ac2e1bfed22812be22f56756b65c799eb06d64c1b8275f6d36402e5a71e4804e/m3-output.npy` | 0.1 MB | `4bbdaa69a6b79df5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ac2e1bfed22812be22f56756b65c799eb06d64c1b8275f6d36402e5a71e4804e/m3_4-output.npy` | 0.1 MB | `4bbdaa69a6b79df5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ad2595325175e974ad573a26af821018780c4d1d3345c5aa0a406012e63124ff/m3-output.npy` | 0.1 MB | `399621a89c6fa816` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ad2595325175e974ad573a26af821018780c4d1d3345c5aa0a406012e63124ff/m3_4-output.npy` | 0.1 MB | `399621a89c6fa816` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/adea75743d62e977de571a2eaded77a64004ac0d30a54f64967053e44bce1c3c/m3-output.npy` | 0.1 MB | `6c0e6df11ac22994` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/adea75743d62e977de571a2eaded77a64004ac0d30a54f64967053e44bce1c3c/m3_4-output.npy` | 0.1 MB | `6c0e6df11ac22994` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ae3c99daca02f4045fc3a359ecce7f4f7472945b93766fd1516a3600668dc98d/m3-output.npy` | 0.1 MB | `e0fb21caa50c8d45` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ae3c99daca02f4045fc3a359ecce7f4f7472945b93766fd1516a3600668dc98d/m3_4-output.npy` | 0.1 MB | `e0fb21caa50c8d45` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/aef295cc64bad86188a50210beec48de5ecfb01d95a1d218b161412da8a848f7/m3-output.npy` | 0.1 MB | `6a068c5f4a7ff0fe` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/aef295cc64bad86188a50210beec48de5ecfb01d95a1d218b161412da8a848f7/m3_4-output.npy` | 0.1 MB | `6a068c5f4a7ff0fe` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/aff22f1217098b7bbfc6434da29f8846c1a7e7ac0df8c883d738e43984a9c5cd/m3-output.npy` | 0.1 MB | `4dbf7f305cb05831` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/aff22f1217098b7bbfc6434da29f8846c1a7e7ac0df8c883d738e43984a9c5cd/m3_4-output.npy` | 0.1 MB | `4dbf7f305cb05831` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b01325b97683bb4b211f8b226962f6ed12c9663ab3ebadb2cb09cd5ece269718/m3-output.npy` | 0.1 MB | `238e163dcecbd4f7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b01325b97683bb4b211f8b226962f6ed12c9663ab3ebadb2cb09cd5ece269718/m3_4-output.npy` | 0.1 MB | `238e163dcecbd4f7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b0725ea0b66645990e05dd08856ea5504e8ab2154eb94ea05176622e0ac0fec0/m3-output.npy` | 0.1 MB | `3cd728d3ecda8e25` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b0725ea0b66645990e05dd08856ea5504e8ab2154eb94ea05176622e0ac0fec0/m3_4-output.npy` | 0.1 MB | `3cd728d3ecda8e25` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b10ef3831590b909e11ebd26401c1a990653c2ac9db5ffa9bafcb148739308ab/m3-output.npy` | 0.1 MB | `c4d270b03027bff9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b10ef3831590b909e11ebd26401c1a990653c2ac9db5ffa9bafcb148739308ab/m3_4-output.npy` | 0.1 MB | `c4d270b03027bff9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b26b2db08a9c249836f5858268cf575328131074e86af9f1b9593e15ba4d4c0e/m3-output.npy` | 0.1 MB | `9d18596bdfba2b2f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b26b2db08a9c249836f5858268cf575328131074e86af9f1b9593e15ba4d4c0e/m3_4-output.npy` | 0.1 MB | `9d18596bdfba2b2f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b3e1f6456b96d843b843f1e813df0e8bcc6fd3aba79611c8a376151cad1eec7a/m3-output.npy` | 0.1 MB | `a5658a35d6cf2739` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b3e1f6456b96d843b843f1e813df0e8bcc6fd3aba79611c8a376151cad1eec7a/m3_4-output.npy` | 0.1 MB | `a5658a35d6cf2739` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b5001d452bd0556c41f9621d4042ce69656b21f0bd09e53aa697e91485b368c4/m3-output.npy` | 0.1 MB | `99f218e3eb1df4bb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b5001d452bd0556c41f9621d4042ce69656b21f0bd09e53aa697e91485b368c4/m3_4-output.npy` | 0.1 MB | `99f218e3eb1df4bb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b53c6aac93cd6db805dd85c2c1601537a5b9cd02750a7155528bef3728bf0cda/m3-output.npy` | 0.1 MB | `f2c0ddf584498091` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b53c6aac93cd6db805dd85c2c1601537a5b9cd02750a7155528bef3728bf0cda/m3_4-output.npy` | 0.1 MB | `f2c0ddf584498091` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b5eb997487302d950182736992f282fc2f2e2c075cce3fd24cfa7626ed2e1fd6/m3-output.npy` | 0.1 MB | `2978a881a0fac4a4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b5eb997487302d950182736992f282fc2f2e2c075cce3fd24cfa7626ed2e1fd6/m3_4-output.npy` | 0.1 MB | `2978a881a0fac4a4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b7401ebe7efc907984d1f0ed1597ca1236b2ea0f2fa377e3991960c1eda2b831/m3-output.npy` | 0.1 MB | `368f7c02bce68103` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b7401ebe7efc907984d1f0ed1597ca1236b2ea0f2fa377e3991960c1eda2b831/m3_4-output.npy` | 0.1 MB | `368f7c02bce68103` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b76d00894aba44e51eebe4abf792f6def7a96019e258d45a2bddb4ba3f4fa259/m3-output.npy` | 0.1 MB | `c20edab9caffbe21` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b76d00894aba44e51eebe4abf792f6def7a96019e258d45a2bddb4ba3f4fa259/m3_4-output.npy` | 0.1 MB | `c20edab9caffbe21` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b7d8a5d344c530b6b20631b5f5c832ee74cbb7cc06233d17c4512eba3b596f8c/m3-output.npy` | 0.1 MB | `e99ffc1b7a9857e7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b7d8a5d344c530b6b20631b5f5c832ee74cbb7cc06233d17c4512eba3b596f8c/m3_4-output.npy` | 0.1 MB | `e99ffc1b7a9857e7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b7f56784244353d3bfd274b118ed5cecf5b56f544c7e7787644e482bd3bdbfe4/m3-output.npy` | 0.1 MB | `826c819deebfc098` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b7f56784244353d3bfd274b118ed5cecf5b56f544c7e7787644e482bd3bdbfe4/m3_4-output.npy` | 0.1 MB | `826c819deebfc098` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b915c1c4e9f53c1e2df3ee8dad30ade7cf6177a3240d4074e6df0c0a0104ab54/m3-output.npy` | 0.1 MB | `19197716c973ccb0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b915c1c4e9f53c1e2df3ee8dad30ade7cf6177a3240d4074e6df0c0a0104ab54/m3_4-output.npy` | 0.1 MB | `19197716c973ccb0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b98faeada4ca3e925e2cb6660dfa8a15aaf6e494e1735ad554187255a459ad1e/m3-output.npy` | 0.1 MB | `6da566aa49617b93` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b98faeada4ca3e925e2cb6660dfa8a15aaf6e494e1735ad554187255a459ad1e/m3_4-output.npy` | 0.1 MB | `6da566aa49617b93` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b9bc5343ed79e640893051395ac6ac4312a5b3df4bf0ad8a9e270fae05a7d7a9/m3-output.npy` | 0.1 MB | `545b2be598ba0a8d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/b9bc5343ed79e640893051395ac6ac4312a5b3df4bf0ad8a9e270fae05a7d7a9/m3_4-output.npy` | 0.1 MB | `545b2be598ba0a8d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/bb5684a3b511c82488e13d7ad32cea2523e0af06bf435c9ae496c686d357aaae/m3-output.npy` | 0.1 MB | `c3910288fa0b728c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/bb5684a3b511c82488e13d7ad32cea2523e0af06bf435c9ae496c686d357aaae/m3_4-output.npy` | 0.1 MB | `c3910288fa0b728c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/bd5185258144925aa91555d182c3e7aba9f4597f56b81393c0ca4eac43b53fd6/m3-output.npy` | 0.1 MB | `e62d8e235f306d18` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/bd5185258144925aa91555d182c3e7aba9f4597f56b81393c0ca4eac43b53fd6/m3_4-output.npy` | 0.1 MB | `e62d8e235f306d18` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/be393d1dcd544e26eaede030f65bd204c5cf5c59533c897eef8dc212382fe0a9/m3-output.npy` | 0.1 MB | `72476ad74995db03` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/be393d1dcd544e26eaede030f65bd204c5cf5c59533c897eef8dc212382fe0a9/m3_4-output.npy` | 0.1 MB | `72476ad74995db03` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/c4afe7e06a5c1e2e8d7afb0dee485ebe4d0f17f8f5d18ca1f6b35d04002e7b37/m3-output.npy` | 0.1 MB | `6a3a75ada34caa28` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/c4afe7e06a5c1e2e8d7afb0dee485ebe4d0f17f8f5d18ca1f6b35d04002e7b37/m3_4-output.npy` | 0.1 MB | `6a3a75ada34caa28` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/c85a3be0f6cc296c2298c2d284d7b9670971c0f258abc82cf94ebc8ed48f137d/m3-output.npy` | 0.1 MB | `3a6714a87aa93eb1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/c85a3be0f6cc296c2298c2d284d7b9670971c0f258abc82cf94ebc8ed48f137d/m3_4-output.npy` | 0.1 MB | `3a6714a87aa93eb1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/c8a3fa27cb07ea0cf03d4fe33b7c9fcb85c571130335a7169aa13da769a6607d/m3-output.npy` | 0.1 MB | `09d02f6163ebc87f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/c8a3fa27cb07ea0cf03d4fe33b7c9fcb85c571130335a7169aa13da769a6607d/m3_4-output.npy` | 0.1 MB | `09d02f6163ebc87f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/c9420321f6eeae56e4a182955f4a719032c34f4261d34ef40f6c42ed16545fcc/m3-output.npy` | 0.1 MB | `616e9f6ee8315382` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/c9420321f6eeae56e4a182955f4a719032c34f4261d34ef40f6c42ed16545fcc/m3_4-output.npy` | 0.1 MB | `616e9f6ee8315382` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ca5d9ef42f7273e580190ddd79fd9cf0d2890afda4da18732ee23137df3a1d2f/m3-output.npy` | 0.1 MB | `50a4244443e975fd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ca5d9ef42f7273e580190ddd79fd9cf0d2890afda4da18732ee23137df3a1d2f/m3_4-output.npy` | 0.1 MB | `50a4244443e975fd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ca91e26fe5225e13e50d5fb682365e36a3af2fd8d1adb4a74d271d8cfe8a47ed/m3-output.npy` | 0.1 MB | `fb36e50029aadc52` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ca91e26fe5225e13e50d5fb682365e36a3af2fd8d1adb4a74d271d8cfe8a47ed/m3_4-output.npy` | 0.1 MB | `fb36e50029aadc52` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/cb9f20694a5d09d9217a05560981d52fac3aad5aee08af75275108ac2fc8c2bc/m3-output.npy` | 0.1 MB | `826e597c64c8b89c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/cb9f20694a5d09d9217a05560981d52fac3aad5aee08af75275108ac2fc8c2bc/m3_4-output.npy` | 0.1 MB | `826e597c64c8b89c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/cf607749ab99da4ba79b5e1189498c593b6ec97b97ea876a665cd2b0b02aa557/m3-output.npy` | 0.1 MB | `b9ce8fe607e9ffe1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/cf607749ab99da4ba79b5e1189498c593b6ec97b97ea876a665cd2b0b02aa557/m3_4-output.npy` | 0.1 MB | `b9ce8fe607e9ffe1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d1b5b4f3ed928fc62d67075a6f6dcfd396547bd762ab4058f4e8e4b288597ef7/m3-output.npy` | 0.1 MB | `5e8dd35cf436f1b7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d1b5b4f3ed928fc62d67075a6f6dcfd396547bd762ab4058f4e8e4b288597ef7/m3_4-output.npy` | 0.1 MB | `5e8dd35cf436f1b7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d3840e406c9a6f860be345230fe9fe2726dd42322baab4773fa88ec5e6e61ff1/m3-output.npy` | 0.1 MB | `80d132e28a6d9779` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d3840e406c9a6f860be345230fe9fe2726dd42322baab4773fa88ec5e6e61ff1/m3_4-output.npy` | 0.1 MB | `80d132e28a6d9779` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d50484909c071d9e583c52d7a349b62c79b6b491bd4ea6dae74b99a248e4ffdd/m3-output.npy` | 0.1 MB | `5b6835ff8e78f958` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d50484909c071d9e583c52d7a349b62c79b6b491bd4ea6dae74b99a248e4ffdd/m3_4-output.npy` | 0.1 MB | `5b6835ff8e78f958` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d646d3447ba7a4095ec1cac716715fb2b3ec5d1883284bb21c4ea2a091f8ed37/m3-output.npy` | 0.1 MB | `b702b233c438c673` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d646d3447ba7a4095ec1cac716715fb2b3ec5d1883284bb21c4ea2a091f8ed37/m3_4-output.npy` | 0.1 MB | `b702b233c438c673` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d6cfdce50941100da1c9f88e4b626a6a4766f84e5df2036ab6ee450004b201cc/m3-output.npy` | 0.1 MB | `0d6199e5ac1df12d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/d6cfdce50941100da1c9f88e4b626a6a4766f84e5df2036ab6ee450004b201cc/m3_4-output.npy` | 0.1 MB | `0d6199e5ac1df12d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/dcd63ba31ebbe201e75a012e5cc5071ff0d915b5c0a2cd6b2ba03ddf990560ea/m3-output.npy` | 0.1 MB | `d5f7b57beb44c3ac` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/dcd63ba31ebbe201e75a012e5cc5071ff0d915b5c0a2cd6b2ba03ddf990560ea/m3_4-output.npy` | 0.1 MB | `d5f7b57beb44c3ac` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/dd73250279a0ff5bd3b0dab7fcfbfd28c1914e7b74d8b81cfa5775016b587f94/m3-output.npy` | 0.1 MB | `9a00b4a807868979` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/dd73250279a0ff5bd3b0dab7fcfbfd28c1914e7b74d8b81cfa5775016b587f94/m3_4-output.npy` | 0.1 MB | `9a00b4a807868979` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/df18cd95fb789fc1e7047c85c8dfe397a4aa195f77bc9208d5129f28bef5f2fb/m3-output.npy` | 0.1 MB | `823f063b0fefc4b8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/df18cd95fb789fc1e7047c85c8dfe397a4aa195f77bc9208d5129f28bef5f2fb/m3_4-output.npy` | 0.1 MB | `823f063b0fefc4b8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e05b36bce1f0f96e31f07fc90285e5aed927d77221add3b32c1b69dc6227326a/m3-output.npy` | 0.1 MB | `813cc782b5300482` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e05b36bce1f0f96e31f07fc90285e5aed927d77221add3b32c1b69dc6227326a/m3_4-output.npy` | 0.1 MB | `813cc782b5300482` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e1ef4499c358b194d8cd4a0493157df55f831472dded8b8f069eb1b8cb55573b/m3-output.npy` | 0.1 MB | `198212e3f8c441a3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e1ef4499c358b194d8cd4a0493157df55f831472dded8b8f069eb1b8cb55573b/m3_4-output.npy` | 0.1 MB | `198212e3f8c441a3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e3daecfb2b9540be20398f28b247b05f27e50e6164220e4f66f1fe4f9df84ca9/m3-output.npy` | 0.1 MB | `0ae812636c452b21` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e3daecfb2b9540be20398f28b247b05f27e50e6164220e4f66f1fe4f9df84ca9/m3_4-output.npy` | 0.1 MB | `0ae812636c452b21` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e5e177f2dcdf62cbde163e826363a2991c34f7f7b7aa7c48018a576fa7a3f4a2/m3-output.npy` | 0.1 MB | `49192d8d40b95fda` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e5e177f2dcdf62cbde163e826363a2991c34f7f7b7aa7c48018a576fa7a3f4a2/m3_4-output.npy` | 0.1 MB | `49192d8d40b95fda` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e6658e100231fde911f806cdeda52a2a9a1b2f4ee047abd4a42a719dc9dde71c/m3-output.npy` | 0.1 MB | `c169e32844bc56dc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e6658e100231fde911f806cdeda52a2a9a1b2f4ee047abd4a42a719dc9dde71c/m3_4-output.npy` | 0.1 MB | `c169e32844bc56dc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e6cfab4c5488631210745044d26da51c57cf44a626224fb75b22426dbaec6903/m3-output.npy` | 0.1 MB | `469052e8ee4704c8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e6cfab4c5488631210745044d26da51c57cf44a626224fb75b22426dbaec6903/m3_4-output.npy` | 0.1 MB | `469052e8ee4704c8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e7e2425abe3c72671c30e42743ecef9384c343db804a8b3f6b3364e5fbeb050f/m3-output.npy` | 0.1 MB | `09353cc2ad43d8a6` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e7e2425abe3c72671c30e42743ecef9384c343db804a8b3f6b3364e5fbeb050f/m3_4-output.npy` | 0.1 MB | `09353cc2ad43d8a6` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e94c611767dbb420f971e956ed97cc62500cd16a1c45cf3dc82e40976a00d169/m3-output.npy` | 0.1 MB | `9d3e228bd331fd3e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e94c611767dbb420f971e956ed97cc62500cd16a1c45cf3dc82e40976a00d169/m3_4-output.npy` | 0.1 MB | `9d3e228bd331fd3e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e9f22d529fb1716c7b2a6cf32b7a7e25c287dc254982c8079600882285543757/m3-output.npy` | 0.1 MB | `a7eec4f4701ba948` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/e9f22d529fb1716c7b2a6cf32b7a7e25c287dc254982c8079600882285543757/m3_4-output.npy` | 0.1 MB | `a7eec4f4701ba948` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ebe2161a6b5e48205f11ea1aa16a3b30294f07d0b5c8fd762c5e12ad97327dae/m3-output.npy` | 0.1 MB | `17518a84302e3ecb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ebe2161a6b5e48205f11ea1aa16a3b30294f07d0b5c8fd762c5e12ad97327dae/m3_4-output.npy` | 0.1 MB | `17518a84302e3ecb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/eca7a040057972a8a5d417af674d9594504f6db12b172aabc61be38c40d48dab/m3-output.npy` | 0.1 MB | `a53c64b6ade00f4f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/eca7a040057972a8a5d417af674d9594504f6db12b172aabc61be38c40d48dab/m3_4-output.npy` | 0.1 MB | `a53c64b6ade00f4f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ecce1ba616e445f8f6878f7eef56fb0ae0c701df3e4275f96361e062c25a8ed5/m3-output.npy` | 0.1 MB | `4dbb68872738e121` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ecce1ba616e445f8f6878f7eef56fb0ae0c701df3e4275f96361e062c25a8ed5/m3_4-output.npy` | 0.1 MB | `4dbb68872738e121` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ed2aeac03c3a530d7ccc2fd3a37c416b828b60d65793f592b4f672aecd2c9781/m3-output.npy` | 0.1 MB | `996a64f9feaccdff` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ed2aeac03c3a530d7ccc2fd3a37c416b828b60d65793f592b4f672aecd2c9781/m3_4-output.npy` | 0.1 MB | `996a64f9feaccdff` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/eec11b98ae0296c369ea3abe628f206350e6695466f55a4e2b9a5a9db63a86cb/m3-output.npy` | 0.1 MB | `4f3e151d33679dc1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/eec11b98ae0296c369ea3abe628f206350e6695466f55a4e2b9a5a9db63a86cb/m3_4-output.npy` | 0.1 MB | `4f3e151d33679dc1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f0ed2f638a1ee9ba651c869a8926d6c6082348b0bc04be557db3d4b75409a2d5/m3-output.npy` | 0.1 MB | `eca62d1bb8a64a89` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f0ed2f638a1ee9ba651c869a8926d6c6082348b0bc04be557db3d4b75409a2d5/m3_4-output.npy` | 0.1 MB | `eca62d1bb8a64a89` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f16fa2efe6b29912c787516725b9ff37a8c1e295e06e90e49ffd1e5ba84b9b19/m3-output.npy` | 0.1 MB | `f717e8eaddd7669e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f16fa2efe6b29912c787516725b9ff37a8c1e295e06e90e49ffd1e5ba84b9b19/m3_4-output.npy` | 0.1 MB | `f717e8eaddd7669e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f22e390e8c00581585cd338c779965f61e5794d1fc63cd1530257d9972b80b2e/m3-output.npy` | 0.1 MB | `6fc845ca6c1056c4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f22e390e8c00581585cd338c779965f61e5794d1fc63cd1530257d9972b80b2e/m3_4-output.npy` | 0.1 MB | `6fc845ca6c1056c4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f8710475c746164f38156d9405041ba9c29978d1793d5e8acccc9ee52100a8ee/m3-output.npy` | 0.1 MB | `ff7b0dcb156541c8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f8710475c746164f38156d9405041ba9c29978d1793d5e8acccc9ee52100a8ee/m3_4-output.npy` | 0.1 MB | `ff7b0dcb156541c8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f8f52d567dacdb078faa292d00d64abaf1afcfc37a0c6e1d7e6872d165297aa4/m3-output.npy` | 0.1 MB | `b88d32bdfda053a4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/f8f52d567dacdb078faa292d00d64abaf1afcfc37a0c6e1d7e6872d165297aa4/m3_4-output.npy` | 0.1 MB | `b88d32bdfda053a4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fbd379449779e9c9020bbb6ddb3260070c0abdd47e89e14b880d3213fd776e58/m3-output.npy` | 0.1 MB | `688f8c25ecc14c25` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fbd379449779e9c9020bbb6ddb3260070c0abdd47e89e14b880d3213fd776e58/m3_4-output.npy` | 0.1 MB | `688f8c25ecc14c25` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fbe0c6759f7010b42d6078fff80c7f34a996f05d967f5b9fbd490b74977c3cb7/m3-output.npy` | 0.1 MB | `4836e64ac28c4d7c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fbe0c6759f7010b42d6078fff80c7f34a996f05d967f5b9fbd490b74977c3cb7/m3_4-output.npy` | 0.1 MB | `4836e64ac28c4d7c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fdca85bfd2e50482dca2edf7c9d5551959e0c683830df3d9eb08ee926bb63f0d/m3-output.npy` | 0.1 MB | `2202585d50b639c0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fdca85bfd2e50482dca2edf7c9d5551959e0c683830df3d9eb08ee926bb63f0d/m3_4-output.npy` | 0.1 MB | `2202585d50b639c0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fe832c2d66587d9607017008f42b9498495372dc466d07b9079a2d93c5aaee6e/m3-output.npy` | 0.1 MB | `e319845cc38f9917` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fe832c2d66587d9607017008f42b9498495372dc466d07b9079a2d93c5aaee6e/m3_4-output.npy` | 0.1 MB | `e319845cc38f9917` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fe9b18851fb02fc121e90c27f0272ad36dd31971f1a915485c65ae7ba7edb3a6/m3-output.npy` | 0.1 MB | `9f6e13129ca939ba` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/fe9b18851fb02fc121e90c27f0272ad36dd31971f1a915485c65ae7ba7edb3a6/m3_4-output.npy` | 0.1 MB | `9f6e13129ca939ba` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ff27e0f3e9a21c78e871bdfe9fa5420e89518b2ab8243eb68ce81c0378533145/m3-output.npy` | 0.1 MB | `b531ced4c518c627` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T094117Z/heldout-images/ff27e0f3e9a21c78e871bdfe9fa5420e89518b2ab8243eb68ce81c0378533145/m3_4-output.npy` | 0.1 MB | `b531ced4c518c627` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133144Z/heldout-images/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m3-output.npy` | 0.1 MB | `bfcd56f0d50e5177` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133144Z/heldout-images/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m3_4-output.npy` | 0.1 MB | `bfcd56f0d50e5177` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133144Z/heldout-images/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m3-output.npy` | 0.1 MB | `997b12046467da37` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133144Z/heldout-images/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m3_4-output.npy` | 0.1 MB | `997b12046467da37` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m3-output.npy` | 0.1 MB | `bfcd56f0d50e5177` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m3_4-output.npy` | 0.1 MB | `bfcd56f0d50e5177` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m3-output.npy` | 0.1 MB | `997b12046467da37` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m3_4-output.npy` | 0.1 MB | `997b12046467da37` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/m3-output.npy` | 0.1 MB | `e8ea219a76a75479` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/m3_4-output.npy` | 0.1 MB | `e8ea219a76a75479` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/m3-output.npy` | 0.1 MB | `4cb4453fd668e38d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/m3_4-output.npy` | 0.1 MB | `4cb4453fd668e38d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/m3-output.npy` | 0.1 MB | `610ef54118d831d4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/m3_4-output.npy` | 0.1 MB | `610ef54118d831d4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/m3-output.npy` | 0.1 MB | `0eb0db518a07b5da` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/m3_4-output.npy` | 0.1 MB | `0eb0db518a07b5da` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/m3-output.npy` | 0.1 MB | `93f21d562f1f3579` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/m3_4-output.npy` | 0.1 MB | `93f21d562f1f3579` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/m3-output.npy` | 0.1 MB | `0dc4b7e1f4aa43ff` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/m3_4-output.npy` | 0.1 MB | `0dc4b7e1f4aa43ff` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1554a0a9c4a0a12b13e35470fe4aaa57dd55a33200069ba8e7174b20335fb8f4/m3-output.npy` | 0.1 MB | `e9780e70612dc91a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1554a0a9c4a0a12b13e35470fe4aaa57dd55a33200069ba8e7174b20335fb8f4/m3_4-output.npy` | 0.1 MB | `e9780e70612dc91a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/15fd26fab917050f8c0a3915e5869cad3ee51c6c8cbbe51b4fa18460a5f37db6/m3-output.npy` | 0.1 MB | `1612b7b001faea3d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/15fd26fab917050f8c0a3915e5869cad3ee51c6c8cbbe51b4fa18460a5f37db6/m3_4-output.npy` | 0.1 MB | `1612b7b001faea3d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/16dd23d8c25840060089d42468b2217c9fd6ea92905555b452ddec90ce98dd5a/m3-output.npy` | 0.1 MB | `5585eed518d73637` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/16dd23d8c25840060089d42468b2217c9fd6ea92905555b452ddec90ce98dd5a/m3_4-output.npy` | 0.1 MB | `5585eed518d73637` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1701c0deba34606fcaf195aa3c6adee1b41d913fef34b7d0e9925f8e6c4e94ba/m3-output.npy` | 0.1 MB | `d1a018963992da3c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1701c0deba34606fcaf195aa3c6adee1b41d913fef34b7d0e9925f8e6c4e94ba/m3_4-output.npy` | 0.1 MB | `d1a018963992da3c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1aaf1a0e691dddbef6ce70f07b10ff313dff437e553a95b1fd06bfe33290da0e/m3-output.npy` | 0.1 MB | `8e6dad7c165882f7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1aaf1a0e691dddbef6ce70f07b10ff313dff437e553a95b1fd06bfe33290da0e/m3_4-output.npy` | 0.1 MB | `8e6dad7c165882f7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1b16788934fdeaf4b293c72898d57b927f2169095b641967a3192e09c2ac8ebf/m3-output.npy` | 0.1 MB | `dcf2d608ccdd2d9a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1b16788934fdeaf4b293c72898d57b927f2169095b641967a3192e09c2ac8ebf/m3_4-output.npy` | 0.1 MB | `dcf2d608ccdd2d9a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1b3038747f12a0b73aef99a05d73b4158f9c6cf00e25e5d91b8be59ca7c71223/m3-output.npy` | 0.1 MB | `d05e1efc751c0e60` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1b3038747f12a0b73aef99a05d73b4158f9c6cf00e25e5d91b8be59ca7c71223/m3_4-output.npy` | 0.1 MB | `d05e1efc751c0e60` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1bb89717ef3874a65d7097d762fe1c441d4e3511429c18c701a740296554d1cc/m3-output.npy` | 0.1 MB | `ed41fad6cb5496ef` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1bb89717ef3874a65d7097d762fe1c441d4e3511429c18c701a740296554d1cc/m3_4-output.npy` | 0.1 MB | `ed41fad6cb5496ef` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1eec94dcf793978a6b4232509654a63509bc1b2a13db76b0d4ea245aa5610055/m3-output.npy` | 0.1 MB | `bf4427ab0ffe908f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/1eec94dcf793978a6b4232509654a63509bc1b2a13db76b0d4ea245aa5610055/m3_4-output.npy` | 0.1 MB | `bf4427ab0ffe908f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/20ac917ed78d2414808351b1728ca382e4c0c3e8edfcc34904b59162f6c48972/m3-output.npy` | 0.1 MB | `10a725779d20aa6e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/20ac917ed78d2414808351b1728ca382e4c0c3e8edfcc34904b59162f6c48972/m3_4-output.npy` | 0.1 MB | `10a725779d20aa6e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/20beb68f8fad455c1e30bbb279bf374e68c12483e8afa505f2a251a19daa990c/m3-output.npy` | 0.1 MB | `472559c48403a0c8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/20beb68f8fad455c1e30bbb279bf374e68c12483e8afa505f2a251a19daa990c/m3_4-output.npy` | 0.1 MB | `472559c48403a0c8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2123f685c230626acfc519fc47ec9c6fefbed208234ffb8d0de2cef4728cbe1e/m3-output.npy` | 0.1 MB | `7c158384fd7ee230` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2123f685c230626acfc519fc47ec9c6fefbed208234ffb8d0de2cef4728cbe1e/m3_4-output.npy` | 0.1 MB | `7c158384fd7ee230` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/21f1f24c73a419299698c31485002bdb3f076c9465f5c8259a5c9cf79985a1d0/m3-output.npy` | 0.1 MB | `eb775e3d51acc6b7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/21f1f24c73a419299698c31485002bdb3f076c9465f5c8259a5c9cf79985a1d0/m3_4-output.npy` | 0.1 MB | `eb775e3d51acc6b7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2326d2577f3598fb74c19dd88bec81a083c1c9a1356ba968c35cbb652e869ddd/m3-output.npy` | 0.1 MB | `69648e39d5c2210d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2326d2577f3598fb74c19dd88bec81a083c1c9a1356ba968c35cbb652e869ddd/m3_4-output.npy` | 0.1 MB | `69648e39d5c2210d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/24670b4fc47117073056be9acaaaa4b47efb87129061ace6144836b5df572cce/m3-output.npy` | 0.1 MB | `869720a730ea32ba` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/24670b4fc47117073056be9acaaaa4b47efb87129061ace6144836b5df572cce/m3_4-output.npy` | 0.1 MB | `869720a730ea32ba` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2706ab340c329a5d011cd8fd894f9a68393ce96f8e4009916755b9be81bd1f5e/m3-output.npy` | 0.1 MB | `89d550425b861765` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2706ab340c329a5d011cd8fd894f9a68393ce96f8e4009916755b9be81bd1f5e/m3_4-output.npy` | 0.1 MB | `89d550425b861765` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2763367b3120b60c4dffd7ee0037f6d47d4da0b495b3ad08c6048276a4819ea3/m3-output.npy` | 0.1 MB | `d74b7b481432e512` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2763367b3120b60c4dffd7ee0037f6d47d4da0b495b3ad08c6048276a4819ea3/m3_4-output.npy` | 0.1 MB | `d74b7b481432e512` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/27e723c4f90012048b5ffaad0bbf933f379443eeaf60cc6335b672f22433e3a8/m3-output.npy` | 0.1 MB | `e85b35c7c0b2d4bd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/27e723c4f90012048b5ffaad0bbf933f379443eeaf60cc6335b672f22433e3a8/m3_4-output.npy` | 0.1 MB | `e85b35c7c0b2d4bd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/281ec7a684c8d101e7426bae571afa52f2e5fa0006cc1eda4d19e422f61970cf/m3-output.npy` | 0.1 MB | `9484a1f73c3988c2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/281ec7a684c8d101e7426bae571afa52f2e5fa0006cc1eda4d19e422f61970cf/m3_4-output.npy` | 0.1 MB | `9484a1f73c3988c2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2827dd3c24c108438b55aa92534419e42209296b9d8b77ce63db5e77d3cfbc51/m3-output.npy` | 0.1 MB | `6258bfe36d39c6ae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2827dd3c24c108438b55aa92534419e42209296b9d8b77ce63db5e77d3cfbc51/m3_4-output.npy` | 0.1 MB | `6258bfe36d39c6ae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2b6d3a18745491296868a3ddfc215eb6d25a65f6477bb6f9408b67649ba15758/m3-output.npy` | 0.1 MB | `db11e66f772b30eb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/2b6d3a18745491296868a3ddfc215eb6d25a65f6477bb6f9408b67649ba15758/m3_4-output.npy` | 0.1 MB | `db11e66f772b30eb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/32e08f6613a9393dcb75698afc36e5184f6705008386a006cb994da124e88d61/m3-output.npy` | 0.1 MB | `c35eca37097618dd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/32e08f6613a9393dcb75698afc36e5184f6705008386a006cb994da124e88d61/m3_4-output.npy` | 0.1 MB | `c35eca37097618dd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/33ba910f7ab8990a4880e662965ef771877c88bfd681e3d3b136f3099271f57c/m3-output.npy` | 0.1 MB | `86ad67c8b7397ffa` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/33ba910f7ab8990a4880e662965ef771877c88bfd681e3d3b136f3099271f57c/m3_4-output.npy` | 0.1 MB | `86ad67c8b7397ffa` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/34012ab5b4655032a5eb419171882678d3b7e32d44deb35dc68ae1d8eb4c05d5/m3-output.npy` | 0.1 MB | `75d3a51297f3acde` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/34012ab5b4655032a5eb419171882678d3b7e32d44deb35dc68ae1d8eb4c05d5/m3_4-output.npy` | 0.1 MB | `75d3a51297f3acde` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3486fbd6b6879a8f2186e37c072fa91ac896c7afc7d944376edd758ec7774d7d/m3-output.npy` | 0.1 MB | `4cf1ba8b9cde6a1f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3486fbd6b6879a8f2186e37c072fa91ac896c7afc7d944376edd758ec7774d7d/m3_4-output.npy` | 0.1 MB | `4cf1ba8b9cde6a1f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3520fd37f7e51741ad5375e57d2c4a6ede6db980d6827d09fbac7ce6737a78db/m3-output.npy` | 0.1 MB | `c28e6ec021cd4b5a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3520fd37f7e51741ad5375e57d2c4a6ede6db980d6827d09fbac7ce6737a78db/m3_4-output.npy` | 0.1 MB | `c28e6ec021cd4b5a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/37de111d7005941d350ea3b421eb12467e262c41bce1a25b2c21714230ef4577/m3-output.npy` | 0.1 MB | `6e4db321565bcede` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/37de111d7005941d350ea3b421eb12467e262c41bce1a25b2c21714230ef4577/m3_4-output.npy` | 0.1 MB | `6e4db321565bcede` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/38a5e4fef0b336485e263db43849f10c3f4e7b46969ea6e35c303a23532e0a8c/m3-output.npy` | 0.1 MB | `488bc9606521ac44` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/38a5e4fef0b336485e263db43849f10c3f4e7b46969ea6e35c303a23532e0a8c/m3_4-output.npy` | 0.1 MB | `488bc9606521ac44` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3c1aa1cfcab5591e8e4d5141c4829d2baa242cee1169b6cf2c7d5a8ee66d5db6/m3-output.npy` | 0.1 MB | `f2b7bb0bae2ba30c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3c1aa1cfcab5591e8e4d5141c4829d2baa242cee1169b6cf2c7d5a8ee66d5db6/m3_4-output.npy` | 0.1 MB | `f2b7bb0bae2ba30c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3c91272a2352c31fff17b11b030d54cfc9969a7baa1eab75c49e9b52a3a108af/m3-output.npy` | 0.1 MB | `6f61e8d7ffca13f4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3c91272a2352c31fff17b11b030d54cfc9969a7baa1eab75c49e9b52a3a108af/m3_4-output.npy` | 0.1 MB | `6f61e8d7ffca13f4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3e9cc8fcd41cc13b4a6f4117fc9843ef71704437cccb4d92f83f61666247c9bc/m3-output.npy` | 0.1 MB | `af0c81051789c9a0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3e9cc8fcd41cc13b4a6f4117fc9843ef71704437cccb4d92f83f61666247c9bc/m3_4-output.npy` | 0.1 MB | `af0c81051789c9a0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3f704be27fd42a2b2fff0df5908e09003754894e9d88f7c544976727a2c04431/m3-output.npy` | 0.1 MB | `094284ad73d21bb6` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/3f704be27fd42a2b2fff0df5908e09003754894e9d88f7c544976727a2c04431/m3_4-output.npy` | 0.1 MB | `094284ad73d21bb6` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/419308aff57b5be2aa11ae89e9a44497f77bef0f5c908d77dba5c07e9a70434b/m3-output.npy` | 0.1 MB | `4f86672bec875d3a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/419308aff57b5be2aa11ae89e9a44497f77bef0f5c908d77dba5c07e9a70434b/m3_4-output.npy` | 0.1 MB | `4f86672bec875d3a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/41f5af5b0c0cf69c3930acda4c2e576ebf0810ecf81f6df06babffe8522a4fbd/m3-output.npy` | 0.1 MB | `264a024c05a9687a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/41f5af5b0c0cf69c3930acda4c2e576ebf0810ecf81f6df06babffe8522a4fbd/m3_4-output.npy` | 0.1 MB | `264a024c05a9687a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/42b6a91f186a229cae89c45091f5d47250d233f5451d7e5dfbbbcc02a9979de5/m3-output.npy` | 0.1 MB | `f75fcba9c94c7fc1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/42b6a91f186a229cae89c45091f5d47250d233f5451d7e5dfbbbcc02a9979de5/m3_4-output.npy` | 0.1 MB | `f75fcba9c94c7fc1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/446eb1d48e99e8250540522c64fb257832f99140e0095347b9d1d80b630da955/m3-output.npy` | 0.1 MB | `470a49731472dad7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/446eb1d48e99e8250540522c64fb257832f99140e0095347b9d1d80b630da955/m3_4-output.npy` | 0.1 MB | `470a49731472dad7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/45ab605b3c5c05cc66a928012fc661cf0a40f500a316ef5a6a4be548a01c4174/m3-output.npy` | 0.1 MB | `1c196ef23582c6c3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/45ab605b3c5c05cc66a928012fc661cf0a40f500a316ef5a6a4be548a01c4174/m3_4-output.npy` | 0.1 MB | `1c196ef23582c6c3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4ae71ee3d0bc061e710e3297891b026a29b041b54dbe04c63aea81ba7c167a7e/m3-output.npy` | 0.1 MB | `f03c91a27ef31b78` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4ae71ee3d0bc061e710e3297891b026a29b041b54dbe04c63aea81ba7c167a7e/m3_4-output.npy` | 0.1 MB | `f03c91a27ef31b78` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4eb3ed0f981acc96d0cbd552db30720e59682aa44d6c9b1649a8c467ff5a01cc/m3-output.npy` | 0.1 MB | `da51e469389343a2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4eb3ed0f981acc96d0cbd552db30720e59682aa44d6c9b1649a8c467ff5a01cc/m3_4-output.npy` | 0.1 MB | `da51e469389343a2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4f3599caab134cb728b9701b89ae82b1a958e86e01a584334d34281dac313d7c/m3-output.npy` | 0.1 MB | `34a0bc391b585c5f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4f3599caab134cb728b9701b89ae82b1a958e86e01a584334d34281dac313d7c/m3_4-output.npy` | 0.1 MB | `34a0bc391b585c5f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4f52c8aeb080091880c671fc1e17b197bc17730f6c10f88118149ee962ab3540/m3-output.npy` | 0.1 MB | `3afea7edcadd075f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4f52c8aeb080091880c671fc1e17b197bc17730f6c10f88118149ee962ab3540/m3_4-output.npy` | 0.1 MB | `3afea7edcadd075f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4fbbb3a78c588814061e9b64353f9503f2fb82cf2abdee3cb09cc1654f95c7ac/m3-output.npy` | 0.1 MB | `3be3f118904581e5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4fbbb3a78c588814061e9b64353f9503f2fb82cf2abdee3cb09cc1654f95c7ac/m3_4-output.npy` | 0.1 MB | `3be3f118904581e5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4fcf1747e6e11541935ac460c2f91ecdda9713babb954109784b500118bce452/m3-output.npy` | 0.1 MB | `437bcaa817dd3cae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/4fcf1747e6e11541935ac460c2f91ecdda9713babb954109784b500118bce452/m3_4-output.npy` | 0.1 MB | `437bcaa817dd3cae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/5129b0b6865bc48fc4c12293c92d910ce2bb7ca6668d7becdd2a8c3044ec71ff/m3-output.npy` | 0.1 MB | `969b99f929274b96` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/5129b0b6865bc48fc4c12293c92d910ce2bb7ca6668d7becdd2a8c3044ec71ff/m3_4-output.npy` | 0.1 MB | `969b99f929274b96` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/529f7e0a6bd55f6b7dbd11624bcd6937911283fdbe4f8e7f1a92ac61511b6d03/m3-output.npy` | 0.1 MB | `d850c5a1e727a099` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/529f7e0a6bd55f6b7dbd11624bcd6937911283fdbe4f8e7f1a92ac61511b6d03/m3_4-output.npy` | 0.1 MB | `d850c5a1e727a099` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/5484b17cd5e8d7a871dfdab9cffecbc3569067a788f564714ffa486b762776f4/m3-output.npy` | 0.1 MB | `0167d8ed5b73f49c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/5484b17cd5e8d7a871dfdab9cffecbc3569067a788f564714ffa486b762776f4/m3_4-output.npy` | 0.1 MB | `0167d8ed5b73f49c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/551be9d12f857c83d6e2f211bec1874a3ddda0107e9c1c1ee3e3ce1f4de0312c/m3-output.npy` | 0.1 MB | `d00ca6bbc9aff38f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/551be9d12f857c83d6e2f211bec1874a3ddda0107e9c1c1ee3e3ce1f4de0312c/m3_4-output.npy` | 0.1 MB | `d00ca6bbc9aff38f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/56dd59f9c7bf2ce831066c5a2f5291564027eb5488f7490b9e98815c7bc262e7/m3-output.npy` | 0.1 MB | `1739e17b08ed68c9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/56dd59f9c7bf2ce831066c5a2f5291564027eb5488f7490b9e98815c7bc262e7/m3_4-output.npy` | 0.1 MB | `1739e17b08ed68c9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/59d1f3040feacd1c507229de66ff900fab6f376f047981864a578b96b18f4bfd/m3-output.npy` | 0.1 MB | `17991c9c398135e5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/59d1f3040feacd1c507229de66ff900fab6f376f047981864a578b96b18f4bfd/m3_4-output.npy` | 0.1 MB | `17991c9c398135e5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/59e3334046c78397a6ae149b7aaf6bab746c2d92a4a587480c8a34c575155cb4/m3-output.npy` | 0.1 MB | `358cc9c12db6f464` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/59e3334046c78397a6ae149b7aaf6bab746c2d92a4a587480c8a34c575155cb4/m3_4-output.npy` | 0.1 MB | `358cc9c12db6f464` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/5f4c7b00dbc69a57d4437616d8ae2e033c9d0000ffee22b7a34dc155902bb848/m3-output.npy` | 0.1 MB | `1b4d95067bd77ff2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/5f4c7b00dbc69a57d4437616d8ae2e033c9d0000ffee22b7a34dc155902bb848/m3_4-output.npy` | 0.1 MB | `1b4d95067bd77ff2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/624bb81e666912140b69b76b9d2231aae11f92cd30a3a8d938ce887c99611695/m3-output.npy` | 0.1 MB | `1439e61d5b5de6a3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/624bb81e666912140b69b76b9d2231aae11f92cd30a3a8d938ce887c99611695/m3_4-output.npy` | 0.1 MB | `1439e61d5b5de6a3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/63ac5b3a36b32331b3806db71242e859472ecb4cfc2c1d0102624fdccb476168/m3-output.npy` | 0.1 MB | `caddbb335456959f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/63ac5b3a36b32331b3806db71242e859472ecb4cfc2c1d0102624fdccb476168/m3_4-output.npy` | 0.1 MB | `caddbb335456959f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/64b970b22607138c0220df0e0805cc425eae85b0610552490c8f5f31608ef19f/m3-output.npy` | 0.1 MB | `9ff2d4fdac9c6d4b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/64b970b22607138c0220df0e0805cc425eae85b0610552490c8f5f31608ef19f/m3_4-output.npy` | 0.1 MB | `9ff2d4fdac9c6d4b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/66cbb8b2f2deed71650a8efa4a0a72694173c9275d90369ce118e71dbe48e3db/m3-output.npy` | 0.1 MB | `71a01b45f3bdffc7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/66cbb8b2f2deed71650a8efa4a0a72694173c9275d90369ce118e71dbe48e3db/m3_4-output.npy` | 0.1 MB | `71a01b45f3bdffc7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/67660317a71ada983d2a1866ff80ccf8f291b4fa93122d74fa0a77a2c2c8e993/m3-output.npy` | 0.1 MB | `fdcae23d14b5f373` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/67660317a71ada983d2a1866ff80ccf8f291b4fa93122d74fa0a77a2c2c8e993/m3_4-output.npy` | 0.1 MB | `fdcae23d14b5f373` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/6769cef626640e84c7bb449110c90fa2864ea090f10e5a83d3a170f687eb7ca0/m3-output.npy` | 0.1 MB | `4ddebfe8a3d16742` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/6769cef626640e84c7bb449110c90fa2864ea090f10e5a83d3a170f687eb7ca0/m3_4-output.npy` | 0.1 MB | `4ddebfe8a3d16742` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/68047ce219eaaf5a278ab658bf399b4d7ffb378439272ff54e7f57491de72964/m3-output.npy` | 0.1 MB | `1b2568bec36200f2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/68047ce219eaaf5a278ab658bf399b4d7ffb378439272ff54e7f57491de72964/m3_4-output.npy` | 0.1 MB | `1b2568bec36200f2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/68ed29fb5aeb5dc62483d970723885808b9056d70deece6527398fb98d4321c2/m3-output.npy` | 0.1 MB | `c00f93d74c0e2d21` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/68ed29fb5aeb5dc62483d970723885808b9056d70deece6527398fb98d4321c2/m3_4-output.npy` | 0.1 MB | `c00f93d74c0e2d21` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/69048688ed91ce5a7a49762e3d2da138ad6e95469718860f7f52c32908ebdd6c/m3-output.npy` | 0.1 MB | `1ffb486016f32ff5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/69048688ed91ce5a7a49762e3d2da138ad6e95469718860f7f52c32908ebdd6c/m3_4-output.npy` | 0.1 MB | `1ffb486016f32ff5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/699f2cb4e8d24c144650b542232ed42ab87bac05c9d1884d11ad1bd29eb226d5/m3-output.npy` | 0.1 MB | `0112e827ffead664` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/699f2cb4e8d24c144650b542232ed42ab87bac05c9d1884d11ad1bd29eb226d5/m3_4-output.npy` | 0.1 MB | `0112e827ffead664` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/6d958ce1d7d29b5e4720dd8251f6e167ca0464c06667601f733cc6f600f7469d/m3-output.npy` | 0.1 MB | `f50fbf6c4e8a0cb2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/6d958ce1d7d29b5e4720dd8251f6e167ca0464c06667601f733cc6f600f7469d/m3_4-output.npy` | 0.1 MB | `f50fbf6c4e8a0cb2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/6f1dfca017a78c6271148ca86e634ed912c4ff5e546a8f4bc198efa726a0a7b6/m3-output.npy` | 0.1 MB | `5c1129e1f16eeb1e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/6f1dfca017a78c6271148ca86e634ed912c4ff5e546a8f4bc198efa726a0a7b6/m3_4-output.npy` | 0.1 MB | `5c1129e1f16eeb1e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/6f65f336a8ba8410749138076c91dcef2cc955dee3be73dab7dc00721d1f3aef/m3-output.npy` | 0.1 MB | `a1be3cfe0a9d965f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/6f65f336a8ba8410749138076c91dcef2cc955dee3be73dab7dc00721d1f3aef/m3_4-output.npy` | 0.1 MB | `a1be3cfe0a9d965f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/71ce218bf98004cf4b2e3eb1909c7dec71dfa3e1d5d6a4996df754243fd2904e/m3-output.npy` | 0.1 MB | `23b6539530b929da` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/71ce218bf98004cf4b2e3eb1909c7dec71dfa3e1d5d6a4996df754243fd2904e/m3_4-output.npy` | 0.1 MB | `23b6539530b929da` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/744e798d0e8cb7ece9695a6345a2da458054dd9f90dfd01c5aeb740d316ed84a/m3-output.npy` | 0.1 MB | `da2906114c5256be` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/744e798d0e8cb7ece9695a6345a2da458054dd9f90dfd01c5aeb740d316ed84a/m3_4-output.npy` | 0.1 MB | `da2906114c5256be` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7687183b7904bcf395ff98b8d03872d2ea4e17893dc652e3b84303dbc299c3dc/m3-output.npy` | 0.1 MB | `013961212d04b4cd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7687183b7904bcf395ff98b8d03872d2ea4e17893dc652e3b84303dbc299c3dc/m3_4-output.npy` | 0.1 MB | `013961212d04b4cd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7769816c9ea82fbf59b8244e13b2b3641bb20bd01db891ee3f2f9b3e58ef1871/m3-output.npy` | 0.1 MB | `84c11eead5ecf0a3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7769816c9ea82fbf59b8244e13b2b3641bb20bd01db891ee3f2f9b3e58ef1871/m3_4-output.npy` | 0.1 MB | `84c11eead5ecf0a3` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/77c10054132b8a39e5b86ba7230713cc9af6a4466c664381cfbc3b195f2b7162/m3-output.npy` | 0.1 MB | `18e2e128a95084d1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/77c10054132b8a39e5b86ba7230713cc9af6a4466c664381cfbc3b195f2b7162/m3_4-output.npy` | 0.1 MB | `18e2e128a95084d1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7b7025adce312769ef99f95b92cb33b60b104cf196f7eb18e3dc2ffcd2caa107/m3-output.npy` | 0.1 MB | `d8f157109e387d99` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7b7025adce312769ef99f95b92cb33b60b104cf196f7eb18e3dc2ffcd2caa107/m3_4-output.npy` | 0.1 MB | `d8f157109e387d99` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7f0c293c92deaa9bb93d727df77331534580533f3502296409a55cbefc463b0c/m3-output.npy` | 0.1 MB | `eee4f4c6c224fdd0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7f0c293c92deaa9bb93d727df77331534580533f3502296409a55cbefc463b0c/m3_4-output.npy` | 0.1 MB | `eee4f4c6c224fdd0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7f37e225a4ac7eb6c1b34a158e2d6a1ce1e917f71be725c08ba91fbfd6e7923c/m3-output.npy` | 0.1 MB | `5829716b8c3f8357` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/7f37e225a4ac7eb6c1b34a158e2d6a1ce1e917f71be725c08ba91fbfd6e7923c/m3_4-output.npy` | 0.1 MB | `5829716b8c3f8357` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8325341ebe775895180d0c648c95c70a5d65c29db08bc4fc3b29380937c66a69/m3-output.npy` | 0.1 MB | `c5a05fa696109af6` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8325341ebe775895180d0c648c95c70a5d65c29db08bc4fc3b29380937c66a69/m3_4-output.npy` | 0.1 MB | `c5a05fa696109af6` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/847cec123ccbcf069b217b2a80112ec3b6a92d69caa7257e889fd80342b7abfd/m3-output.npy` | 0.1 MB | `2ecb9f983fab1bfe` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/847cec123ccbcf069b217b2a80112ec3b6a92d69caa7257e889fd80342b7abfd/m3_4-output.npy` | 0.1 MB | `2ecb9f983fab1bfe` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/849572f41716fb0f21d73700da4ed6593ab52f301c8d11ddca7fef65f5f82e02/m3-output.npy` | 0.1 MB | `529a244ad5b376bd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/849572f41716fb0f21d73700da4ed6593ab52f301c8d11ddca7fef65f5f82e02/m3_4-output.npy` | 0.1 MB | `529a244ad5b376bd` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/860ed59d49cdf004f7ae9a5f54f6a3504bd654563ef1fdd6486bf87b37440871/m3-output.npy` | 0.1 MB | `663a76ecde2c5f7a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/860ed59d49cdf004f7ae9a5f54f6a3504bd654563ef1fdd6486bf87b37440871/m3_4-output.npy` | 0.1 MB | `663a76ecde2c5f7a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/879945d49272fa5a8f9e4d98134423f711919ac2e7aaba2d3518069abf3bc50f/m3-output.npy` | 0.1 MB | `7838a39bc588f693` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/879945d49272fa5a8f9e4d98134423f711919ac2e7aaba2d3518069abf3bc50f/m3_4-output.npy` | 0.1 MB | `7838a39bc588f693` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/87e3a5315efa153a0a44127b959d3b18d044769e4bdf3c7e467c6fd5f9848da5/m3-output.npy` | 0.1 MB | `21bded4ac9aca924` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/87e3a5315efa153a0a44127b959d3b18d044769e4bdf3c7e467c6fd5f9848da5/m3_4-output.npy` | 0.1 MB | `21bded4ac9aca924` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8809d284a05515bc1224876547fca658467c56bad9e1e8a079ffb8a22171363d/m3-output.npy` | 0.1 MB | `1ad6ba28c92150ae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8809d284a05515bc1224876547fca658467c56bad9e1e8a079ffb8a22171363d/m3_4-output.npy` | 0.1 MB | `1ad6ba28c92150ae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8a62b4138be587c1e9a689daca31db444f49d9e5425c6c4943ef69573c0abb70/m3-output.npy` | 0.1 MB | `cff3e5f1700a245c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8a62b4138be587c1e9a689daca31db444f49d9e5425c6c4943ef69573c0abb70/m3_4-output.npy` | 0.1 MB | `cff3e5f1700a245c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8c47c237418ab23e6faf0d7211d3773f2533bbe635d91072cfed88256c75d030/m3-output.npy` | 0.1 MB | `76680740d95e2d27` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8c47c237418ab23e6faf0d7211d3773f2533bbe635d91072cfed88256c75d030/m3_4-output.npy` | 0.1 MB | `76680740d95e2d27` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8d0eb24192a28bfd5000f71473f5165e3e5bdf0fff4cea16858374c45b4a5c0b/m3-output.npy` | 0.1 MB | `dc1f5473439866c1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8d0eb24192a28bfd5000f71473f5165e3e5bdf0fff4cea16858374c45b4a5c0b/m3_4-output.npy` | 0.1 MB | `dc1f5473439866c1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8ddb632488a2d7abdb2a37d76d68968552f2bd7d7c5101224b931f600cfd642f/m3-output.npy` | 0.1 MB | `2f8d059f7ed1106d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8ddb632488a2d7abdb2a37d76d68968552f2bd7d7c5101224b931f600cfd642f/m3_4-output.npy` | 0.1 MB | `2f8d059f7ed1106d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8e9d8b7c415f8affb2c30dc7090c9902e1f526ff932a82a40a9c568f7b807713/m3-output.npy` | 0.1 MB | `65ac7aacf2d680c4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8e9d8b7c415f8affb2c30dc7090c9902e1f526ff932a82a40a9c568f7b807713/m3_4-output.npy` | 0.1 MB | `65ac7aacf2d680c4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8fa9918b8081f01a54295f527d5ac6fa8aab2893ddd9c6b25482fb5df526e5e6/m3-output.npy` | 0.1 MB | `9ba4483067dc4e6e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/8fa9918b8081f01a54295f527d5ac6fa8aab2893ddd9c6b25482fb5df526e5e6/m3_4-output.npy` | 0.1 MB | `9ba4483067dc4e6e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/91a466167ff01bd90725f78d288fae7f772b65f0a7e9f309e5bac78054e4ddb4/m3-output.npy` | 0.1 MB | `05966752f51dda3c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/91a466167ff01bd90725f78d288fae7f772b65f0a7e9f309e5bac78054e4ddb4/m3_4-output.npy` | 0.1 MB | `05966752f51dda3c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9545ed5aa30c382b3e0ebeb051f29f355813cbf4133b1ae5fb402f69955ca549/m3-output.npy` | 0.1 MB | `bf9562a4887b94a2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9545ed5aa30c382b3e0ebeb051f29f355813cbf4133b1ae5fb402f69955ca549/m3_4-output.npy` | 0.1 MB | `bf9562a4887b94a2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/973ad439401b6a429229d39d6937cb4a53c33bdb11f11d2b3d7895449a1eafad/m3-output.npy` | 0.1 MB | `6afa559cc21df0e9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/973ad439401b6a429229d39d6937cb4a53c33bdb11f11d2b3d7895449a1eafad/m3_4-output.npy` | 0.1 MB | `6afa559cc21df0e9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/98a5dff111134646e6d53d513309f5b2843bd832e5ac5812c468ce3a9162486c/m3-output.npy` | 0.1 MB | `63198a194f06abb9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/98a5dff111134646e6d53d513309f5b2843bd832e5ac5812c468ce3a9162486c/m3_4-output.npy` | 0.1 MB | `63198a194f06abb9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/99fa03fbbcacf8277813a8c1cdafc519b569a1a23063b966972565598f8c84ec/m3-output.npy` | 0.1 MB | `d58b8c249ad67446` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/99fa03fbbcacf8277813a8c1cdafc519b569a1a23063b966972565598f8c84ec/m3_4-output.npy` | 0.1 MB | `d58b8c249ad67446` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9a2f33b6b88430ff25d738fe22a28b79d9e8570c220571c764102346516565eb/m3-output.npy` | 0.1 MB | `d9715f66a5df28ae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9a2f33b6b88430ff25d738fe22a28b79d9e8570c220571c764102346516565eb/m3_4-output.npy` | 0.1 MB | `d9715f66a5df28ae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9a8e427f7c52506aa01b93ffc1c3eb01c5d503f8a5c4392464acf51395251ece/m3-output.npy` | 0.1 MB | `c41c456b600784a1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9a8e427f7c52506aa01b93ffc1c3eb01c5d503f8a5c4392464acf51395251ece/m3_4-output.npy` | 0.1 MB | `c41c456b600784a1` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9b31a340bce4dde245d1afff96ccfb00260fbad3489dc33552f97e3c4386fa17/m3-output.npy` | 0.1 MB | `3bbf2c7df8f4ffdc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9b31a340bce4dde245d1afff96ccfb00260fbad3489dc33552f97e3c4386fa17/m3_4-output.npy` | 0.1 MB | `3bbf2c7df8f4ffdc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9c2917abffde1050d6b0cd016ba186b52a94111c4cd194a576efb25459082057/m3-output.npy` | 0.1 MB | `65925939e7eaa693` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9c2917abffde1050d6b0cd016ba186b52a94111c4cd194a576efb25459082057/m3_4-output.npy` | 0.1 MB | `65925939e7eaa693` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9d28b1726aab7cd66e75de60a83093e28c55d5252bb7051f483a9d312b932860/m3-output.npy` | 0.1 MB | `ee3f99926015df5d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/9d28b1726aab7cd66e75de60a83093e28c55d5252bb7051f483a9d312b932860/m3_4-output.npy` | 0.1 MB | `ee3f99926015df5d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a0234cd88c1645701e83173e2c0b126b4314c7e9756eefdf21097e2f5d1255ff/m3-output.npy` | 0.1 MB | `4d3598199530e64c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a0234cd88c1645701e83173e2c0b126b4314c7e9756eefdf21097e2f5d1255ff/m3_4-output.npy` | 0.1 MB | `4d3598199530e64c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a08ca04118aa9cc20c8c1a24eeeef0c4f9d5a79a71aa678769b0e6d328700fc6/m3-output.npy` | 0.1 MB | `7f27a68570ff9203` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a08ca04118aa9cc20c8c1a24eeeef0c4f9d5a79a71aa678769b0e6d328700fc6/m3_4-output.npy` | 0.1 MB | `7f27a68570ff9203` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a0ebeed3c0b9f4e8f1c576cb5fd7e06d619fe5e20c5daf0e9478a87e32644c8d/m3-output.npy` | 0.1 MB | `9eb256345a7587f9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a0ebeed3c0b9f4e8f1c576cb5fd7e06d619fe5e20c5daf0e9478a87e32644c8d/m3_4-output.npy` | 0.1 MB | `9eb256345a7587f9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a2ab8542d4c577f1b64d81abbbe47f1f5cee412c32035664160b720f46621f9c/m3-output.npy` | 0.1 MB | `18a0a0512d43f7af` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a2ab8542d4c577f1b64d81abbbe47f1f5cee412c32035664160b720f46621f9c/m3_4-output.npy` | 0.1 MB | `18a0a0512d43f7af` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a2cd37ebd5db6391e79159322537ae1cdeb319ad2d68a382e6d5839c25ed4c8b/m3-output.npy` | 0.1 MB | `b80d6fd115733c82` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a2cd37ebd5db6391e79159322537ae1cdeb319ad2d68a382e6d5839c25ed4c8b/m3_4-output.npy` | 0.1 MB | `b80d6fd115733c82` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a2ee51046b62e8a34a7dc92d2f47d5b13116c5b96127c6ee65d606959e407b56/m3-output.npy` | 0.1 MB | `031f0bafcadd6fb0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a2ee51046b62e8a34a7dc92d2f47d5b13116c5b96127c6ee65d606959e407b56/m3_4-output.npy` | 0.1 MB | `031f0bafcadd6fb0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a59e3e4c1397a8aa1d3fadf27f65c39d72899d0d23bb2f151f4082b08a50a4c1/m3-output.npy` | 0.1 MB | `5acaade16ba56857` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a59e3e4c1397a8aa1d3fadf27f65c39d72899d0d23bb2f151f4082b08a50a4c1/m3_4-output.npy` | 0.1 MB | `5acaade16ba56857` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a5d74790c3889b5155ac09294c4fe369508814677040ac47e7f8bfe6c51d38ac/m3-output.npy` | 0.1 MB | `e708c13c95e61937` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a5d74790c3889b5155ac09294c4fe369508814677040ac47e7f8bfe6c51d38ac/m3_4-output.npy` | 0.1 MB | `e708c13c95e61937` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a718535b6e55cf51a8502d5a11b3b57002cb576a9a57308d983457cf16d70a4b/m3-output.npy` | 0.1 MB | `fa7dd6e1695ed65c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a718535b6e55cf51a8502d5a11b3b57002cb576a9a57308d983457cf16d70a4b/m3_4-output.npy` | 0.1 MB | `fa7dd6e1695ed65c` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a989a4e1e228a13962fb2c25a6a4b22fdf3cdac7a3838369b1d7c4bfc1bb0a27/m3-output.npy` | 0.1 MB | `a85f9339fe7986be` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/a989a4e1e228a13962fb2c25a6a4b22fdf3cdac7a3838369b1d7c4bfc1bb0a27/m3_4-output.npy` | 0.1 MB | `a85f9339fe7986be` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ab55d1f14527e66c598b28a929265f0a6802a3dabda6b23f4c96ce29ef2b521b/m3-output.npy` | 0.1 MB | `d0484a5a67e6a835` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ab55d1f14527e66c598b28a929265f0a6802a3dabda6b23f4c96ce29ef2b521b/m3_4-output.npy` | 0.1 MB | `d0484a5a67e6a835` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ac27128c98ec33a02f9f2d371397fc7550bfbfb96f90370a3eae10fb50f4f503/m3-output.npy` | 0.1 MB | `c90b3275d8f50ee5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ac27128c98ec33a02f9f2d371397fc7550bfbfb96f90370a3eae10fb50f4f503/m3_4-output.npy` | 0.1 MB | `c90b3275d8f50ee5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ac2e1bfed22812be22f56756b65c799eb06d64c1b8275f6d36402e5a71e4804e/m3-output.npy` | 0.1 MB | `09a4683d3e456d11` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ac2e1bfed22812be22f56756b65c799eb06d64c1b8275f6d36402e5a71e4804e/m3_4-output.npy` | 0.1 MB | `09a4683d3e456d11` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ad2595325175e974ad573a26af821018780c4d1d3345c5aa0a406012e63124ff/m3-output.npy` | 0.1 MB | `a62c1624674c561a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ad2595325175e974ad573a26af821018780c4d1d3345c5aa0a406012e63124ff/m3_4-output.npy` | 0.1 MB | `a62c1624674c561a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/adea75743d62e977de571a2eaded77a64004ac0d30a54f64967053e44bce1c3c/m3-output.npy` | 0.1 MB | `6828e25bb540529f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/adea75743d62e977de571a2eaded77a64004ac0d30a54f64967053e44bce1c3c/m3_4-output.npy` | 0.1 MB | `6828e25bb540529f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ae3c99daca02f4045fc3a359ecce7f4f7472945b93766fd1516a3600668dc98d/m3-output.npy` | 0.1 MB | `6b03f7707e47b78a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ae3c99daca02f4045fc3a359ecce7f4f7472945b93766fd1516a3600668dc98d/m3_4-output.npy` | 0.1 MB | `6b03f7707e47b78a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/aef295cc64bad86188a50210beec48de5ecfb01d95a1d218b161412da8a848f7/m3-output.npy` | 0.1 MB | `55673f38d92ddc9b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/aef295cc64bad86188a50210beec48de5ecfb01d95a1d218b161412da8a848f7/m3_4-output.npy` | 0.1 MB | `55673f38d92ddc9b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/aff22f1217098b7bbfc6434da29f8846c1a7e7ac0df8c883d738e43984a9c5cd/m3-output.npy` | 0.1 MB | `3b88fcfd21948445` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/aff22f1217098b7bbfc6434da29f8846c1a7e7ac0df8c883d738e43984a9c5cd/m3_4-output.npy` | 0.1 MB | `3b88fcfd21948445` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b01325b97683bb4b211f8b226962f6ed12c9663ab3ebadb2cb09cd5ece269718/m3-output.npy` | 0.1 MB | `dde4116d387f6094` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b01325b97683bb4b211f8b226962f6ed12c9663ab3ebadb2cb09cd5ece269718/m3_4-output.npy` | 0.1 MB | `dde4116d387f6094` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b0725ea0b66645990e05dd08856ea5504e8ab2154eb94ea05176622e0ac0fec0/m3-output.npy` | 0.1 MB | `f0ba3baafde65be7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b0725ea0b66645990e05dd08856ea5504e8ab2154eb94ea05176622e0ac0fec0/m3_4-output.npy` | 0.1 MB | `f0ba3baafde65be7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b10ef3831590b909e11ebd26401c1a990653c2ac9db5ffa9bafcb148739308ab/m3-output.npy` | 0.1 MB | `c2b0c2dc37b0b357` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b10ef3831590b909e11ebd26401c1a990653c2ac9db5ffa9bafcb148739308ab/m3_4-output.npy` | 0.1 MB | `c2b0c2dc37b0b357` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b26b2db08a9c249836f5858268cf575328131074e86af9f1b9593e15ba4d4c0e/m3-output.npy` | 0.1 MB | `395fc6cfb9a1a8e4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b26b2db08a9c249836f5858268cf575328131074e86af9f1b9593e15ba4d4c0e/m3_4-output.npy` | 0.1 MB | `395fc6cfb9a1a8e4` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b3e1f6456b96d843b843f1e813df0e8bcc6fd3aba79611c8a376151cad1eec7a/m3-output.npy` | 0.1 MB | `bbc14c378df69e6d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b3e1f6456b96d843b843f1e813df0e8bcc6fd3aba79611c8a376151cad1eec7a/m3_4-output.npy` | 0.1 MB | `bbc14c378df69e6d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b5001d452bd0556c41f9621d4042ce69656b21f0bd09e53aa697e91485b368c4/m3-output.npy` | 0.1 MB | `2c5ab5d5a430f5cf` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b5001d452bd0556c41f9621d4042ce69656b21f0bd09e53aa697e91485b368c4/m3_4-output.npy` | 0.1 MB | `2c5ab5d5a430f5cf` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b53c6aac93cd6db805dd85c2c1601537a5b9cd02750a7155528bef3728bf0cda/m3-output.npy` | 0.1 MB | `b0d0889a5c64a533` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b53c6aac93cd6db805dd85c2c1601537a5b9cd02750a7155528bef3728bf0cda/m3_4-output.npy` | 0.1 MB | `b0d0889a5c64a533` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b5eb997487302d950182736992f282fc2f2e2c075cce3fd24cfa7626ed2e1fd6/m3-output.npy` | 0.1 MB | `2693727cef56d2e7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b5eb997487302d950182736992f282fc2f2e2c075cce3fd24cfa7626ed2e1fd6/m3_4-output.npy` | 0.1 MB | `2693727cef56d2e7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b7401ebe7efc907984d1f0ed1597ca1236b2ea0f2fa377e3991960c1eda2b831/m3-output.npy` | 0.1 MB | `2caff41db7cfce2a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b7401ebe7efc907984d1f0ed1597ca1236b2ea0f2fa377e3991960c1eda2b831/m3_4-output.npy` | 0.1 MB | `2caff41db7cfce2a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b76d00894aba44e51eebe4abf792f6def7a96019e258d45a2bddb4ba3f4fa259/m3-output.npy` | 0.1 MB | `8eba5a9decd28f5f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b76d00894aba44e51eebe4abf792f6def7a96019e258d45a2bddb4ba3f4fa259/m3_4-output.npy` | 0.1 MB | `8eba5a9decd28f5f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b7d8a5d344c530b6b20631b5f5c832ee74cbb7cc06233d17c4512eba3b596f8c/m3-output.npy` | 0.1 MB | `dff539c5ceca8874` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b7d8a5d344c530b6b20631b5f5c832ee74cbb7cc06233d17c4512eba3b596f8c/m3_4-output.npy` | 0.1 MB | `dff539c5ceca8874` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b7f56784244353d3bfd274b118ed5cecf5b56f544c7e7787644e482bd3bdbfe4/m3-output.npy` | 0.1 MB | `473dd6b9637f0cf2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b7f56784244353d3bfd274b118ed5cecf5b56f544c7e7787644e482bd3bdbfe4/m3_4-output.npy` | 0.1 MB | `473dd6b9637f0cf2` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b915c1c4e9f53c1e2df3ee8dad30ade7cf6177a3240d4074e6df0c0a0104ab54/m3-output.npy` | 0.1 MB | `351120e152a2e092` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b915c1c4e9f53c1e2df3ee8dad30ade7cf6177a3240d4074e6df0c0a0104ab54/m3_4-output.npy` | 0.1 MB | `351120e152a2e092` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b98faeada4ca3e925e2cb6660dfa8a15aaf6e494e1735ad554187255a459ad1e/m3-output.npy` | 0.1 MB | `c99d933af39b491f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b98faeada4ca3e925e2cb6660dfa8a15aaf6e494e1735ad554187255a459ad1e/m3_4-output.npy` | 0.1 MB | `c99d933af39b491f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b9bc5343ed79e640893051395ac6ac4312a5b3df4bf0ad8a9e270fae05a7d7a9/m3-output.npy` | 0.1 MB | `37c1948fe6abc5f9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/b9bc5343ed79e640893051395ac6ac4312a5b3df4bf0ad8a9e270fae05a7d7a9/m3_4-output.npy` | 0.1 MB | `37c1948fe6abc5f9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/bb5684a3b511c82488e13d7ad32cea2523e0af06bf435c9ae496c686d357aaae/m3-output.npy` | 0.1 MB | `bebdd2fd10434082` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/bb5684a3b511c82488e13d7ad32cea2523e0af06bf435c9ae496c686d357aaae/m3_4-output.npy` | 0.1 MB | `bebdd2fd10434082` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/bd5185258144925aa91555d182c3e7aba9f4597f56b81393c0ca4eac43b53fd6/m3-output.npy` | 0.1 MB | `d062246ad2587775` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/bd5185258144925aa91555d182c3e7aba9f4597f56b81393c0ca4eac43b53fd6/m3_4-output.npy` | 0.1 MB | `d062246ad2587775` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/be393d1dcd544e26eaede030f65bd204c5cf5c59533c897eef8dc212382fe0a9/m3-output.npy` | 0.1 MB | `bfe2615a1319d2ec` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/be393d1dcd544e26eaede030f65bd204c5cf5c59533c897eef8dc212382fe0a9/m3_4-output.npy` | 0.1 MB | `bfe2615a1319d2ec` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/c4afe7e06a5c1e2e8d7afb0dee485ebe4d0f17f8f5d18ca1f6b35d04002e7b37/m3-output.npy` | 0.1 MB | `677477c01b8f3c25` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/c4afe7e06a5c1e2e8d7afb0dee485ebe4d0f17f8f5d18ca1f6b35d04002e7b37/m3_4-output.npy` | 0.1 MB | `677477c01b8f3c25` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/c85a3be0f6cc296c2298c2d284d7b9670971c0f258abc82cf94ebc8ed48f137d/m3-output.npy` | 0.1 MB | `4b4fceb73f4cb881` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/c85a3be0f6cc296c2298c2d284d7b9670971c0f258abc82cf94ebc8ed48f137d/m3_4-output.npy` | 0.1 MB | `4b4fceb73f4cb881` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/c8a3fa27cb07ea0cf03d4fe33b7c9fcb85c571130335a7169aa13da769a6607d/m3-output.npy` | 0.1 MB | `d5c92099c2549b63` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/c8a3fa27cb07ea0cf03d4fe33b7c9fcb85c571130335a7169aa13da769a6607d/m3_4-output.npy` | 0.1 MB | `d5c92099c2549b63` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/c9420321f6eeae56e4a182955f4a719032c34f4261d34ef40f6c42ed16545fcc/m3-output.npy` | 0.1 MB | `aa2981ec6a863aa5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/c9420321f6eeae56e4a182955f4a719032c34f4261d34ef40f6c42ed16545fcc/m3_4-output.npy` | 0.1 MB | `aa2981ec6a863aa5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ca5d9ef42f7273e580190ddd79fd9cf0d2890afda4da18732ee23137df3a1d2f/m3-output.npy` | 0.1 MB | `c15c4ab6b8a12768` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ca5d9ef42f7273e580190ddd79fd9cf0d2890afda4da18732ee23137df3a1d2f/m3_4-output.npy` | 0.1 MB | `c15c4ab6b8a12768` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ca91e26fe5225e13e50d5fb682365e36a3af2fd8d1adb4a74d271d8cfe8a47ed/m3-output.npy` | 0.1 MB | `9be584eef7813ea9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ca91e26fe5225e13e50d5fb682365e36a3af2fd8d1adb4a74d271d8cfe8a47ed/m3_4-output.npy` | 0.1 MB | `9be584eef7813ea9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/cb9f20694a5d09d9217a05560981d52fac3aad5aee08af75275108ac2fc8c2bc/m3-output.npy` | 0.1 MB | `efcd95cdf8f81457` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/cb9f20694a5d09d9217a05560981d52fac3aad5aee08af75275108ac2fc8c2bc/m3_4-output.npy` | 0.1 MB | `efcd95cdf8f81457` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/cf607749ab99da4ba79b5e1189498c593b6ec97b97ea876a665cd2b0b02aa557/m3-output.npy` | 0.1 MB | `270836e11fb35c60` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/cf607749ab99da4ba79b5e1189498c593b6ec97b97ea876a665cd2b0b02aa557/m3_4-output.npy` | 0.1 MB | `270836e11fb35c60` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d1b5b4f3ed928fc62d67075a6f6dcfd396547bd762ab4058f4e8e4b288597ef7/m3-output.npy` | 0.1 MB | `5a3f754ba15accb5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d1b5b4f3ed928fc62d67075a6f6dcfd396547bd762ab4058f4e8e4b288597ef7/m3_4-output.npy` | 0.1 MB | `5a3f754ba15accb5` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d3840e406c9a6f860be345230fe9fe2726dd42322baab4773fa88ec5e6e61ff1/m3-output.npy` | 0.1 MB | `7fd420e861353704` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d3840e406c9a6f860be345230fe9fe2726dd42322baab4773fa88ec5e6e61ff1/m3_4-output.npy` | 0.1 MB | `7fd420e861353704` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d50484909c071d9e583c52d7a349b62c79b6b491bd4ea6dae74b99a248e4ffdd/m3-output.npy` | 0.1 MB | `05d17f6fe42ed460` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d50484909c071d9e583c52d7a349b62c79b6b491bd4ea6dae74b99a248e4ffdd/m3_4-output.npy` | 0.1 MB | `05d17f6fe42ed460` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d646d3447ba7a4095ec1cac716715fb2b3ec5d1883284bb21c4ea2a091f8ed37/m3-output.npy` | 0.1 MB | `d5d1851ec0125814` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d646d3447ba7a4095ec1cac716715fb2b3ec5d1883284bb21c4ea2a091f8ed37/m3_4-output.npy` | 0.1 MB | `d5d1851ec0125814` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d6cfdce50941100da1c9f88e4b626a6a4766f84e5df2036ab6ee450004b201cc/m3-output.npy` | 0.1 MB | `c750fc5e5d8a855b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/d6cfdce50941100da1c9f88e4b626a6a4766f84e5df2036ab6ee450004b201cc/m3_4-output.npy` | 0.1 MB | `c750fc5e5d8a855b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/dcd63ba31ebbe201e75a012e5cc5071ff0d915b5c0a2cd6b2ba03ddf990560ea/m3-output.npy` | 0.1 MB | `8370f4fbd0b0720b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/dcd63ba31ebbe201e75a012e5cc5071ff0d915b5c0a2cd6b2ba03ddf990560ea/m3_4-output.npy` | 0.1 MB | `8370f4fbd0b0720b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/dd73250279a0ff5bd3b0dab7fcfbfd28c1914e7b74d8b81cfa5775016b587f94/m3-output.npy` | 0.1 MB | `40ff811fbb569ff8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/dd73250279a0ff5bd3b0dab7fcfbfd28c1914e7b74d8b81cfa5775016b587f94/m3_4-output.npy` | 0.1 MB | `40ff811fbb569ff8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/df18cd95fb789fc1e7047c85c8dfe397a4aa195f77bc9208d5129f28bef5f2fb/m3-output.npy` | 0.1 MB | `11ef97cd6fe79c09` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/df18cd95fb789fc1e7047c85c8dfe397a4aa195f77bc9208d5129f28bef5f2fb/m3_4-output.npy` | 0.1 MB | `11ef97cd6fe79c09` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e05b36bce1f0f96e31f07fc90285e5aed927d77221add3b32c1b69dc6227326a/m3-output.npy` | 0.1 MB | `e64bc7670714d185` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e05b36bce1f0f96e31f07fc90285e5aed927d77221add3b32c1b69dc6227326a/m3_4-output.npy` | 0.1 MB | `e64bc7670714d185` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e1ef4499c358b194d8cd4a0493157df55f831472dded8b8f069eb1b8cb55573b/m3-output.npy` | 0.1 MB | `bc82486c5726daaa` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e1ef4499c358b194d8cd4a0493157df55f831472dded8b8f069eb1b8cb55573b/m3_4-output.npy` | 0.1 MB | `bc82486c5726daaa` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e3daecfb2b9540be20398f28b247b05f27e50e6164220e4f66f1fe4f9df84ca9/m3-output.npy` | 0.1 MB | `231ddf5de3e7db94` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e3daecfb2b9540be20398f28b247b05f27e50e6164220e4f66f1fe4f9df84ca9/m3_4-output.npy` | 0.1 MB | `231ddf5de3e7db94` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e5e177f2dcdf62cbde163e826363a2991c34f7f7b7aa7c48018a576fa7a3f4a2/m3-output.npy` | 0.1 MB | `2378e6b18aee92b7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e5e177f2dcdf62cbde163e826363a2991c34f7f7b7aa7c48018a576fa7a3f4a2/m3_4-output.npy` | 0.1 MB | `2378e6b18aee92b7` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e6658e100231fde911f806cdeda52a2a9a1b2f4ee047abd4a42a719dc9dde71c/m3-output.npy` | 0.1 MB | `2f20874497b24a1b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e6658e100231fde911f806cdeda52a2a9a1b2f4ee047abd4a42a719dc9dde71c/m3_4-output.npy` | 0.1 MB | `2f20874497b24a1b` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e6cfab4c5488631210745044d26da51c57cf44a626224fb75b22426dbaec6903/m3-output.npy` | 0.1 MB | `cfcd03d9e4fdf23e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e6cfab4c5488631210745044d26da51c57cf44a626224fb75b22426dbaec6903/m3_4-output.npy` | 0.1 MB | `cfcd03d9e4fdf23e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e7e2425abe3c72671c30e42743ecef9384c343db804a8b3f6b3364e5fbeb050f/m3-output.npy` | 0.1 MB | `d6fac3720b0e8db0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e7e2425abe3c72671c30e42743ecef9384c343db804a8b3f6b3364e5fbeb050f/m3_4-output.npy` | 0.1 MB | `d6fac3720b0e8db0` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e94c611767dbb420f971e956ed97cc62500cd16a1c45cf3dc82e40976a00d169/m3-output.npy` | 0.1 MB | `d517f2378c6bb1b8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e94c611767dbb420f971e956ed97cc62500cd16a1c45cf3dc82e40976a00d169/m3_4-output.npy` | 0.1 MB | `d517f2378c6bb1b8` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e9f22d529fb1716c7b2a6cf32b7a7e25c287dc254982c8079600882285543757/m3-output.npy` | 0.1 MB | `12e5bb08752c9f1e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/e9f22d529fb1716c7b2a6cf32b7a7e25c287dc254982c8079600882285543757/m3_4-output.npy` | 0.1 MB | `12e5bb08752c9f1e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ebe2161a6b5e48205f11ea1aa16a3b30294f07d0b5c8fd762c5e12ad97327dae/m3-output.npy` | 0.1 MB | `603db82ead9685f9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ebe2161a6b5e48205f11ea1aa16a3b30294f07d0b5c8fd762c5e12ad97327dae/m3_4-output.npy` | 0.1 MB | `603db82ead9685f9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/eca7a040057972a8a5d417af674d9594504f6db12b172aabc61be38c40d48dab/m3-output.npy` | 0.1 MB | `3e42c4992b0b1dae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/eca7a040057972a8a5d417af674d9594504f6db12b172aabc61be38c40d48dab/m3_4-output.npy` | 0.1 MB | `3e42c4992b0b1dae` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ecce1ba616e445f8f6878f7eef56fb0ae0c701df3e4275f96361e062c25a8ed5/m3-output.npy` | 0.1 MB | `d8b26d354710f6fa` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ecce1ba616e445f8f6878f7eef56fb0ae0c701df3e4275f96361e062c25a8ed5/m3_4-output.npy` | 0.1 MB | `d8b26d354710f6fa` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ed2aeac03c3a530d7ccc2fd3a37c416b828b60d65793f592b4f672aecd2c9781/m3-output.npy` | 0.1 MB | `e264d602b1e48875` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ed2aeac03c3a530d7ccc2fd3a37c416b828b60d65793f592b4f672aecd2c9781/m3_4-output.npy` | 0.1 MB | `e264d602b1e48875` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/eec11b98ae0296c369ea3abe628f206350e6695466f55a4e2b9a5a9db63a86cb/m3-output.npy` | 0.1 MB | `7ce4ca0d32f07cfb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/eec11b98ae0296c369ea3abe628f206350e6695466f55a4e2b9a5a9db63a86cb/m3_4-output.npy` | 0.1 MB | `7ce4ca0d32f07cfb` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f0ed2f638a1ee9ba651c869a8926d6c6082348b0bc04be557db3d4b75409a2d5/m3-output.npy` | 0.1 MB | `3a15306ff2d36c44` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f0ed2f638a1ee9ba651c869a8926d6c6082348b0bc04be557db3d4b75409a2d5/m3_4-output.npy` | 0.1 MB | `3a15306ff2d36c44` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f16fa2efe6b29912c787516725b9ff37a8c1e295e06e90e49ffd1e5ba84b9b19/m3-output.npy` | 0.1 MB | `947ce83c4831f968` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f16fa2efe6b29912c787516725b9ff37a8c1e295e06e90e49ffd1e5ba84b9b19/m3_4-output.npy` | 0.1 MB | `947ce83c4831f968` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f22e390e8c00581585cd338c779965f61e5794d1fc63cd1530257d9972b80b2e/m3-output.npy` | 0.1 MB | `10f1e0575e95b479` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f22e390e8c00581585cd338c779965f61e5794d1fc63cd1530257d9972b80b2e/m3_4-output.npy` | 0.1 MB | `10f1e0575e95b479` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f8710475c746164f38156d9405041ba9c29978d1793d5e8acccc9ee52100a8ee/m3-output.npy` | 0.1 MB | `97a552d1a2ea932a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f8710475c746164f38156d9405041ba9c29978d1793d5e8acccc9ee52100a8ee/m3_4-output.npy` | 0.1 MB | `97a552d1a2ea932a` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f8f52d567dacdb078faa292d00d64abaf1afcfc37a0c6e1d7e6872d165297aa4/m3-output.npy` | 0.1 MB | `9a14fb876ae10275` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/f8f52d567dacdb078faa292d00d64abaf1afcfc37a0c6e1d7e6872d165297aa4/m3_4-output.npy` | 0.1 MB | `9a14fb876ae10275` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fbd379449779e9c9020bbb6ddb3260070c0abdd47e89e14b880d3213fd776e58/m3-output.npy` | 0.1 MB | `191cd1555592308f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fbd379449779e9c9020bbb6ddb3260070c0abdd47e89e14b880d3213fd776e58/m3_4-output.npy` | 0.1 MB | `191cd1555592308f` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fbe0c6759f7010b42d6078fff80c7f34a996f05d967f5b9fbd490b74977c3cb7/m3-output.npy` | 0.1 MB | `2ddf014bb13923c9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fbe0c6759f7010b42d6078fff80c7f34a996f05d967f5b9fbd490b74977c3cb7/m3_4-output.npy` | 0.1 MB | `2ddf014bb13923c9` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fdca85bfd2e50482dca2edf7c9d5551959e0c683830df3d9eb08ee926bb63f0d/m3-output.npy` | 0.1 MB | `d0f6c2e2121644fc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fdca85bfd2e50482dca2edf7c9d5551959e0c683830df3d9eb08ee926bb63f0d/m3_4-output.npy` | 0.1 MB | `d0f6c2e2121644fc` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fe832c2d66587d9607017008f42b9498495372dc466d07b9079a2d93c5aaee6e/m3-output.npy` | 0.1 MB | `a9c7bf7f2404d857` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fe832c2d66587d9607017008f42b9498495372dc466d07b9079a2d93c5aaee6e/m3_4-output.npy` | 0.1 MB | `a9c7bf7f2404d857` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fe9b18851fb02fc121e90c27f0272ad36dd31971f1a915485c65ae7ba7edb3a6/m3-output.npy` | 0.1 MB | `56bdb2929c50ef8d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/fe9b18851fb02fc121e90c27f0272ad36dd31971f1a915485c65ae7ba7edb3a6/m3_4-output.npy` | 0.1 MB | `56bdb2929c50ef8d` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ff27e0f3e9a21c78e871bdfe9fa5420e89518b2ab8243eb68ce81c0378533145/m3-output.npy` | 0.1 MB | `5c0d7128cac66c6e` | weights/archive |
| `artifacts/heldout_m3_regen_20261203T133158Z/heldout-images/ff27e0f3e9a21c78e871bdfe9fa5420e89518b2ab8243eb68ce81c0378533145/m3_4-output.npy` | 0.1 MB | `5c0d7128cac66c6e` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/initial.npy` | 0.1 MB | `93378886f4475924` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m1-output.npy` | 0.1 MB | `fe1de50b78f3ab71` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/m2-output.npy` | 0.1 MB | `fe584b7a8b69544e` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/random-output.npy` | 0.1 MB | `93378886f4475924` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/teacher-output.npy` | 0.1 MB | `4a6e06a39e43a0f0` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/teacher.npy` | 0.1 MB | `4a6e06a39e43a0f0` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/initial.npy` | 0.1 MB | `ab8f03b0964190dd` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m1-output.npy` | 0.1 MB | `00578c02200ea996` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/m2-output.npy` | 0.1 MB | `5fa8a74e777df366` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/random-output.npy` | 0.1 MB | `ab8f03b0964190dd` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/teacher-output.npy` | 0.1 MB | `5fdc70c07feed1b2` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/teacher.npy` | 0.1 MB | `5fdc70c07feed1b2` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/initial.npy` | 0.1 MB | `51942a5faa893e04` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/m1-output.npy` | 0.1 MB | `5bc0b1112cc89ad7` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/m2-output.npy` | 0.1 MB | `b226165e714bb06e` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/random-output.npy` | 0.1 MB | `51942a5faa893e04` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/teacher-output.npy` | 0.1 MB | `1c11654b207ea35f` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/teacher.npy` | 0.1 MB | `1c11654b207ea35f` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/initial.npy` | 0.1 MB | `02c73f6d98864890` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/m1-output.npy` | 0.1 MB | `761f2c7df2eaf170` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/m2-output.npy` | 0.1 MB | `e5edfd6be4495a55` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/random-output.npy` | 0.1 MB | `02c73f6d98864890` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/teacher-output.npy` | 0.1 MB | `e10492f87c4e2265` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/teacher.npy` | 0.1 MB | `e10492f87c4e2265` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/initial.npy` | 0.1 MB | `7f37f7695423a102` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/m1-output.npy` | 0.1 MB | `6065ab10cd8ee254` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/m2-output.npy` | 0.1 MB | `a946928320c26e9f` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/random-output.npy` | 0.1 MB | `7f37f7695423a102` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/teacher-output.npy` | 0.1 MB | `94ee33c520e57ea9` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/teacher.npy` | 0.1 MB | `94ee33c520e57ea9` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/initial.npy` | 0.1 MB | `058c3158afd4fe08` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/m1-output.npy` | 0.1 MB | `70837b88a7728cc1` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/m2-output.npy` | 0.1 MB | `c17db0a5231b214e` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/random-output.npy` | 0.1 MB | `058c3158afd4fe08` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/teacher-output.npy` | 0.1 MB | `b8413d975296d93f` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/teacher.npy` | 0.1 MB | `b8413d975296d93f` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/initial.npy` | 0.1 MB | `b2a65dfef6c89277` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/m1-output.npy` | 0.1 MB | `dd1794b7ec17993f` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/m2-output.npy` | 0.1 MB | `ac29e76acb6f483e` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/random-output.npy` | 0.1 MB | `b2a65dfef6c89277` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/teacher-output.npy` | 0.1 MB | `b366077cc00c8be3` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/teacher.npy` | 0.1 MB | `b366077cc00c8be3` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/initial.npy` | 0.1 MB | `1cddef2a70ffaa2a` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/m1-output.npy` | 0.1 MB | `92093ba0a4b32f19` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/m2-output.npy` | 0.1 MB | `ac62412671042515` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/random-output.npy` | 0.1 MB | `1cddef2a70ffaa2a` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/teacher-output.npy` | 0.1 MB | `ec40c3479a45b1a8` | weights/archive |
| `artifacts/heldout_v9_extract_audit/sample_groups/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/teacher.npy` | 0.1 MB | `ec40c3479a45b1a8` | weights/archive |
| `artifacts/hypernoise_expscalev2_shard2_v1/hyper_best.pt` | 1.2 MB | `6549e3431c7660c9` | weights/archive |
| `artifacts/hypernoise_expscalev2_shard2_v1/hyper_last.pt` | 1.2 MB | `860810701cb51bf8` | weights/archive |
| `artifacts/hypernoise_expscalev2_shard2_v1/mlp_best.pt` | 15.2 MB | `f2146fb8d357884b` | weights/archive |
| `artifacts/hypernoise_expscalev2_shard2_v1/mlp_last.pt` | 15.2 MB | `f518d9c2c1c78833` | weights/archive |
| `artifacts/hypernoise_local_v1/best.pt` | 0.7 MB | `37de085d903bcf95` | weights/archive |
| `artifacts/hypernoise_local_v1/last.pt` | 0.7 MB | `d1585c6cebed9042` | weights/archive |
| `artifacts/hypernoise_merged_v1/best.pt` | 1.2 MB | `c3afe641359b819b` | weights/archive |
| `artifacts/hypernoise_merged_v1/last.pt` | 1.2 MB | `321473c2f5443083` | weights/archive |
| `artifacts/hypernoise_merged_v2/best.pt` | 0.7 MB | `134c89909973a33d` | weights/archive |
| `artifacts/hypernoise_merged_v2/last.pt` | 0.7 MB | `14c552eed243d7b9` | weights/archive |
| `artifacts/hypernoise_merged_v2_dedup/best.pt` | 0.7 MB | `c1481674b130a9ce` | weights/archive |
| `artifacts/hypernoise_merged_v2_dedup/last.pt` | 0.7 MB | `1ece53c85c19a07f` | weights/archive |
| `artifacts/hypernoise_merged_v3/best.pt` | 1.2 MB | `af8c0844186e8f31` | weights/archive |
| `artifacts/hypernoise_merged_v3/last.pt` | 1.2 MB | `e345aee447620499` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/00_latents.pt` | 0.0 MB | `6bf3b6b8e56b5e12` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/01_latents.pt` | 0.0 MB | `09eb98dddab58877` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/02_latents.pt` | 0.0 MB | `c2f26f00fc20cbb9` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/03_latents.pt` | 0.0 MB | `20b5fc42e6d87c70` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/04_latents.pt` | 0.0 MB | `58af6d9941f5527d` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/05_latents.pt` | 0.0 MB | `aa1e78377394cf70` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/06_latents.pt` | 0.0 MB | `ee09c77638427ff9` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/07_latents.pt` | 0.0 MB | `fc06012dfcbd83bc` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/08_latents.pt` | 0.0 MB | `b90372d93fc10ef3` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/09_latents.pt` | 0.0 MB | `5f0a45203b35b590` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/10_latents.pt` | 0.0 MB | `6367d943afe21eb0` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/11_latents.pt` | 0.0 MB | `fcb8ca4078d7999f` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/12_latents.pt` | 0.0 MB | `eb7f75f1fcaaa5ff` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/13_latents.pt` | 0.0 MB | `be4f891e375026a8` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/14_latents.pt` | 0.0 MB | `38a9bc39e2c9efda` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_02_c1_latents.pt` | 0.0 MB | `064fa9c1416cff20` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_02_c2_latents.pt` | 0.0 MB | `32b91d23d6e2b10f` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_02_c3_latents.pt` | 0.0 MB | `3874f3a895f4bf47` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_05_c1_latents.pt` | 0.0 MB | `73a2a371c75c41ae` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_05_c2_latents.pt` | 0.0 MB | `1c02f9dba204a4ac` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_05_c3_latents.pt` | 0.0 MB | `b765b9d23e388679` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_07_c1_latents.pt` | 0.0 MB | `21b8b8564e3f0e9d` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_07_c2_latents.pt` | 0.0 MB | `aa24f74d1aba014e` | weights/archive |
| `artifacts/kaggle_cyrus_gate_curl/short_reno_gate/images/ms_07_c3_latents.pt` | 0.0 MB | `19709cd73c017afe` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/00_latents.pt` | 0.1 MB | `fd27a2aa4415881c` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/01_latents.pt` | 0.1 MB | `5c6844aeb2255dcf` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/02_latents.pt` | 0.1 MB | `118621c9ab341d44` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/03_latents.pt` | 0.1 MB | `bfe73df216049a26` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/04_latents.pt` | 0.1 MB | `a6d15094d500e306` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/05_latents.pt` | 0.1 MB | `66f23b35681ab446` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/06_latents.pt` | 0.1 MB | `1228873e4dd329a6` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/07_latents.pt` | 0.1 MB | `42c0ecdc4a06b0a0` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/08_latents.pt` | 0.1 MB | `40e566f86d057943` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/09_latents.pt` | 0.1 MB | `dc0dfbeb6e7c90e8` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/10_latents.pt` | 0.1 MB | `d620ba6520daed57` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/11_latents.pt` | 0.1 MB | `8e61872dab1cd7a1` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/12_latents.pt` | 0.1 MB | `b05efc6cc1e90503` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/13_latents.pt` | 0.1 MB | `085287d8f40a19a8` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/14_latents.pt` | 0.1 MB | `50388e6fb8073b2e` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_02_c1_latents.pt` | 0.1 MB | `7a8eda63a6ebe8bd` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_02_c2_latents.pt` | 0.1 MB | `33fb62222b70ae35` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_02_c3_latents.pt` | 0.1 MB | `8fb6a66522e7ed4e` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_05_c1_latents.pt` | 0.1 MB | `eceb734e2a6c653f` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_05_c2_latents.pt` | 0.1 MB | `31231998fc727eee` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_05_c3_latents.pt` | 0.1 MB | `beae814d9ac56da5` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_07_c1_latents.pt` | 0.1 MB | `1ff09d11cb9c9a09` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_07_c2_latents.pt` | 0.1 MB | `8d77417787f76e3e` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download/short_reno_gate/images/ms_07_c3_latents.pt` | 0.1 MB | `433f67a297156d75` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/00_latents.pt` | 0.1 MB | `fd27a2aa4415881c` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/01_latents.pt` | 0.1 MB | `5c6844aeb2255dcf` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/02_latents.pt` | 0.1 MB | `118621c9ab341d44` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/03_latents.pt` | 0.1 MB | `bfe73df216049a26` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/04_latents.pt` | 0.1 MB | `a6d15094d500e306` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/05_latents.pt` | 0.1 MB | `66f23b35681ab446` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/06_latents.pt` | 0.1 MB | `1228873e4dd329a6` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/07_latents.pt` | 0.1 MB | `42c0ecdc4a06b0a0` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/08_latents.pt` | 0.1 MB | `40e566f86d057943` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/09_latents.pt` | 0.1 MB | `dc0dfbeb6e7c90e8` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/10_latents.pt` | 0.1 MB | `d620ba6520daed57` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/11_latents.pt` | 0.1 MB | `8e61872dab1cd7a1` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/12_latents.pt` | 0.1 MB | `b05efc6cc1e90503` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/13_latents.pt` | 0.1 MB | `085287d8f40a19a8` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/14_latents.pt` | 0.1 MB | `50388e6fb8073b2e` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_02_c1_latents.pt` | 0.1 MB | `7a8eda63a6ebe8bd` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_02_c2_latents.pt` | 0.1 MB | `33fb62222b70ae35` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_02_c3_latents.pt` | 0.1 MB | `8fb6a66522e7ed4e` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_05_c1_latents.pt` | 0.1 MB | `eceb734e2a6c653f` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_05_c2_latents.pt` | 0.1 MB | `31231998fc727eee` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_05_c3_latents.pt` | 0.1 MB | `beae814d9ac56da5` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_07_c1_latents.pt` | 0.1 MB | `1ff09d11cb9c9a09` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_07_c2_latents.pt` | 0.1 MB | `8d77417787f76e3e` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_fresh/short_reno_gate/images/ms_07_c3_latents.pt` | 0.1 MB | `433f67a297156d75` | weights/archive |
| `artifacts/kaggle_cyrus_gate_download_pre_complete_bak/hf-cache/ImageReward.pt` | 1,786.9 MB | `d71dc8d4912bc633` | cache |
| `artifacts/kaggle_cyrus_gate_download_pre_complete_bak/hf-cache/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/blobs/036e6e2bd49697511f4f8b8cb5ee465f93025f7a69a145eadeb9a881ace9b18d` | 3,944.6 MB | `` | cache |
| `artifacts/kaggle_cyrus_gate_err_20261203/output.zip` | 1,660.2 MB | `536adb10292681e1` | weights/archive |
| `artifacts/kaggle_cyrus_gate_v3_download/hf-cache/ImageReward.pt` | 1,786.9 MB | `d71dc8d4912bc633` | cache |
| `artifacts/kaggle_cyrus_gate_v4_download/hf-cache/ImageReward.pt` | 1,786.9 MB | `d71dc8d4912bc633` | cache |
| `artifacts/kaggle_cyrus_gate_v4_download/hf-cache/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/blobs/036e6e2bd49697511f4f8b8cb5ee465f93025f7a69a145eadeb9a881ace9b18d` | 3,944.6 MB | `` | cache |
| `artifacts/kaggle_cyrus_gate_v4_download/hf-cache/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/blobs/9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4` | 3,944.7 MB | `` | cache |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/00_latents.pt` | 0.1 MB | `6e2f1992b83a5fb8` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/01_latents.pt` | 0.1 MB | `28d89a62797853f0` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/02_latents.pt` | 0.1 MB | `b46b92356d7d232f` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/03_latents.pt` | 0.1 MB | `a3ebc99b053c742b` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/04_latents.pt` | 0.1 MB | `f00b2aa2218a0558` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/05_latents.pt` | 0.1 MB | `0d637f86af22bc18` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/06_latents.pt` | 0.1 MB | `707e9ad072d3ed9d` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_00_c1_latents.pt` | 0.1 MB | `8a1302f873aa919a` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_00_c2_latents.pt` | 0.1 MB | `6de48b0145543dc2` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_00_c3_latents.pt` | 0.1 MB | `d32b498a2aa99e0d` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_01_c1_latents.pt` | 0.1 MB | `10a5bef030b1c5de` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_01_c2_latents.pt` | 0.1 MB | `725b89398c5c1af0` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_01_c3_latents.pt` | 0.1 MB | `cfa85e106f81c33f` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_02_c1_latents.pt` | 0.1 MB | `c92b0af4dca2462e` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_02_c2_latents.pt` | 0.1 MB | `c416e78663900310` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_download/clear_feat_longrun/images/ms_02_c3_latents.pt` | 0.1 MB | `7ec2bbe9ef1e4f1f` | weights/archive |
| `artifacts/kaggle_cyrus_longrun_v2_err/clear_feat_longrun/images/00_latents.pt` | 0.1 MB | `8f6ba49fc2e40463` | weights/archive |
| `artifacts/kaggle_ds_stage_vqa_recompute/blip-ckpt/model_base_vqa_capfilt_large.pth` | 1,446.2 MB | `7a7d546209f1ccfa` | weights/archive |
| `artifacts/kaggle_ds_stage_vqa_recompute/compbench/BLIPvqa_eval.zip` | 0.0 MB | `1d366965623aa6b3` | weights/archive |
| `artifacts/kaggle_ds_stage_vqa_recompute/heldout-v9/heldout-images.zip` | 393.0 MB | `cb8bd5728df6ddc6` | weights/archive |
| `artifacts/kaggle_mapper_cpu_preflight_v2_output/mapper-cpu-preflight.zip` | 0.1 MB | `77a9fe0e85910816` | weights/archive |
| `artifacts/kaggle_mapper_export_trial0_output/mapper-trial0-m1w16.zip` | 0.0 MB | `eaf0a5e4c8a6aba3` | weights/archive |
| `artifacts/kaggle_mapper_export_trial0r2_output/mapper-trial0r2-m1w16.zip` | 0.0 MB | `a730a7da4e741588` | weights/archive |
| `artifacts/kaggle_mapper_export_trial1_primary_output/mapper-trial1-m1w32.zip` | 0.0 MB | `33ea48df2f526210` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m1_w128_d3/mapper-imp-m1-w128-d3.zip` | 0.0 MB | `6fbf12fd2187f4e3` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m1_w128_d3/mapper-imp-m1-w128-d3/trial/best.pt` | 0.0 MB | `87b9ee97c049312b` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m1_w128_d3/mapper-imp-m1-w128-d3/trial/last.pt` | 0.0 MB | `1df0da92cad62e40` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m1_w128_d3/mapper-imp-m1-w128-d3/trial/snapshots/step-000000018709-validated-000138/last.pt` | 0.0 MB | `a1dc05d46365a29c` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m1_w128_d3/mapper-imp-m1-w128-d3/trial/snapshots/step-000000018710-validated-000138/last.pt` | 0.0 MB | `92fe2ad57f0cf430` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m2_w128_d2/mapper-imp-m2-w128-d2.zip` | 0.0 MB | `da4e5d9b3ecab736` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m2_w128_d2/mapper-imp-m2-w128-d2/trial/best.pt` | 0.0 MB | `c2306d71d4cb5c5b` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m2_w128_d2/mapper-imp-m2-w128-d2/trial/last.pt` | 0.0 MB | `0ebc7c25725e8e51` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m2_w128_d2/mapper-imp-m2-w128-d2/trial/snapshots/step-000000012607-validated-000093/last.pt` | 0.0 MB | `e29dde8ad7a3aa32` | weights/archive |
| `artifacts/kaggle_mapper_improved_v1/secondary_imp_m2_w128_d2/mapper-imp-m2-w128-d2/trial/snapshots/step-000000012608-validated-000093/last.pt` | 0.0 MB | `71fa58ee53b67869` | weights/archive |
| `artifacts/kaggle_mapper_partial_dataset_stage/train.safetensors` | 97.3 MB | `c303b6a858f61f7c` | weights/archive |
| `artifacts/kaggle_mapper_partial_dataset_stage/validation.safetensors` | 20.4 MB | `761619d1a999be35` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/00_latents.pt` | 0.1 MB | `ac25f17ca631b14f` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/01_latents.pt` | 0.1 MB | `8ba2745d8de5b7b8` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/02_latents.pt` | 0.1 MB | `e46519029034b40e` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/03_latents.pt` | 0.1 MB | `1902a374098eb6b3` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/04_latents.pt` | 0.1 MB | `1fc5c67ada144d82` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/05_latents.pt` | 0.1 MB | `6d0009a4872d5981` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/06_latents.pt` | 0.1 MB | `3e5fb8ae41cd0d51` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/07_latents.pt` | 0.1 MB | `42d05c327da73c5a` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/08_latents.pt` | 0.1 MB | `a4cf1a5b39437a6d` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/09_latents.pt` | 0.1 MB | `579e655c0f341f07` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/10_latents.pt` | 0.1 MB | `2cb8ca0729e7e6e2` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/11_latents.pt` | 0.1 MB | `82c90d47f509e352` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/12_latents.pt` | 0.1 MB | `80d920e0c1e5b284` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/13_latents.pt` | 0.1 MB | `499eb7de3c164ffa` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/14_latents.pt` | 0.1 MB | `22e74f20d85f7f86` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_02_c1_latents.pt` | 0.1 MB | `83d03b6a9edc2537` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_02_c2_latents.pt` | 0.1 MB | `eee6ad9ccdcce1fa` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_02_c3_latents.pt` | 0.1 MB | `97499006ea821bf7` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_05_c1_latents.pt` | 0.1 MB | `af28f8b7d672d681` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_05_c2_latents.pt` | 0.1 MB | `a31b068957c50bc8` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_05_c3_latents.pt` | 0.1 MB | `913e5f7c94057dc2` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_07_c1_latents.pt` | 0.1 MB | `655e5509d9b4913f` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_07_c2_latents.pt` | 0.1 MB | `6ad3de977862f966` | weights/archive |
| `artifacts/kaggle_meysam_gate_download/short_reno_gate/images/ms_07_c3_latents.pt` | 0.1 MB | `9bc9470c662d08e3` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/00_latents.pt` | 0.1 MB | `ac25f17ca631b14f` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/01_latents.pt` | 0.1 MB | `8ba2745d8de5b7b8` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/02_latents.pt` | 0.1 MB | `e46519029034b40e` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/03_latents.pt` | 0.1 MB | `1902a374098eb6b3` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/04_latents.pt` | 0.1 MB | `1fc5c67ada144d82` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/05_latents.pt` | 0.1 MB | `6d0009a4872d5981` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/06_latents.pt` | 0.1 MB | `3e5fb8ae41cd0d51` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/07_latents.pt` | 0.1 MB | `42d05c327da73c5a` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/08_latents.pt` | 0.1 MB | `a4cf1a5b39437a6d` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/09_latents.pt` | 0.1 MB | `579e655c0f341f07` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/10_latents.pt` | 0.1 MB | `2cb8ca0729e7e6e2` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/11_latents.pt` | 0.1 MB | `82c90d47f509e352` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/12_latents.pt` | 0.1 MB | `80d920e0c1e5b284` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/13_latents.pt` | 0.1 MB | `499eb7de3c164ffa` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/14_latents.pt` | 0.1 MB | `22e74f20d85f7f86` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_02_c1_latents.pt` | 0.1 MB | `83d03b6a9edc2537` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_02_c2_latents.pt` | 0.1 MB | `eee6ad9ccdcce1fa` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_02_c3_latents.pt` | 0.1 MB | `97499006ea821bf7` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_05_c1_latents.pt` | 0.1 MB | `af28f8b7d672d681` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_05_c2_latents.pt` | 0.1 MB | `a31b068957c50bc8` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_05_c3_latents.pt` | 0.1 MB | `913e5f7c94057dc2` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_07_c1_latents.pt` | 0.1 MB | `655e5509d9b4913f` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_07_c2_latents.pt` | 0.1 MB | `6ad3de977862f966` | weights/archive |
| `artifacts/kaggle_meysam_gate_download_fresh/short_reno_gate/images/ms_07_c3_latents.pt` | 0.1 MB | `9bc9470c662d08e3` | weights/archive |
| `artifacts/kaggle_meysam_gate_err_20261203/output.zip` | 1,307.5 MB | `1fa565d33b6ba71a` | weights/archive |
| `artifacts/kaggle_meysam_longrun_download/_output_.zip` | 465.8 MB | `4d3252c3e640890f` | weights/archive |
| `artifacts/kaggle_path1_real_output/research-path-1-trial-0.zip` | 0.0 MB | `d8349b18c7ac1a52` | weights/archive |
| `artifacts/kaggle_path3_cpu_smoke_v1/research-path-3-trial-0.zip` | 0.0 MB | `e544da1b736bf4f0` | weights/archive |
| `artifacts/kaggle_path3_cpu_smoke_v1/research-path-3-trial-0/synthetic-export/train.safetensors` | 0.0 MB | `3ca1110f5a0ac2fb` | weights/archive |
| `artifacts/kaggle_path3_cpu_smoke_v1/research-path-3-trial-0/synthetic-export/validation.safetensors` | 0.0 MB | `4cc7586fc22f16c2` | weights/archive |
| `artifacts/kaggle_path3_cpu_smoke_v1/research-path-3-trial-0/synthetic-sidecar/train.safetensors` | 0.0 MB | `8163d8754d3609ce` | weights/archive |
| `artifacts/kaggle_path3_cpu_smoke_v1/research-path-3-trial-0/synthetic-sidecar/validation.safetensors` | 0.0 MB | `7a7b7ff09e6274e2` | weights/archive |
| `artifacts/kaggle_path3_cpu_smoke_v1/research-path-3-trial-0/trial/best.pt` | 0.0 MB | `df1a20a46317a943` | weights/archive |
| `artifacts/kaggle_path3_real_output/research-path-3-trial-0.zip` | 0.0 MB | `38333abafe7d9227` | weights/archive |
| `artifacts/kaggle_reno_joint_v1/reno-joint-run.zip` | 0.2 MB | `dd74a86b2072a563` | weights/archive |
| `artifacts/kaggle_reno_joint_v1/reno-joint-run/code.zip` | 0.0 MB | `d2f900c2c505b016` | weights/archive |
| `artifacts/kaggle_reno_joint_v2/reno-joint-run.zip` | 0.2 MB | `5faf250605af087d` | weights/archive |
| `artifacts/kaggle_reno_joint_v2/reno-joint-run/code.zip` | 0.0 MB | `c5a2d87fe535875d` | weights/archive |
| `artifacts/kaggle_reno_joint_v3/reno-joint-run.zip` | 0.2 MB | `f58aa22766df96be` | weights/archive |
| `artifacts/kaggle_reno_joint_v3/reno-joint-run/code.zip` | 0.0 MB | `1dc40ed7fcee541a` | weights/archive |
| `artifacts/kaggle_reno_joint_v4/reno-joint-run.zip` | 0.2 MB | `31a1cf2973939e15` | weights/archive |
| `artifacts/kaggle_reno_joint_v4/reno-joint-run/code.zip` | 0.0 MB | `ea0ac3d0e86d0711` | weights/archive |
| `artifacts/kaggle_reno_joint_v5/reno-joint-run.zip` | 0.2 MB | `47b50ec24a06d418` | weights/archive |
| `artifacts/kaggle_reno_joint_v5/reno-joint-run/code.zip` | 0.0 MB | `464357bfcac89f82` | weights/archive |
| `artifacts/kaggle_reno_joint_v6/reno-joint-run.zip` | 0.2 MB | `6b1abbe186ad12c9` | weights/archive |
| `artifacts/kaggle_reno_joint_v6/reno-joint-run/code.zip` | 0.0 MB | `38916a77c2a82a0a` | weights/archive |
| `artifacts/kaggle_reno_joint_v7/reno-joint-run.zip` | 0.2 MB | `7199878301387d68` | weights/archive |
| `artifacts/kaggle_reno_joint_v7/reno-joint-run/code.zip` | 0.0 MB | `21338fd2d139f1b6` | weights/archive |
| `artifacts/kaggle_reno_joint_v8/reno-joint-run.zip` | 0.2 MB | `0037c31adb7da314` | weights/archive |
| `artifacts/kaggle_reno_joint_v8/reno-joint-run/code.zip` | 0.0 MB | `1053b1991c3dad08` | weights/archive |
| `artifacts/kaggle_reno_joint_v9/reno-joint-run.zip` | 1.5 MB | `f0f3dbaa8155b95c` | weights/archive |
| `artifacts/kaggle_reno_joint_v9/reno-joint-run/code.zip` | 0.0 MB | `e7c4e7ad3b6d7216` | weights/archive |
| `artifacts/kaggle_reno_sequential_v1/reno-joint-run.zip` | 0.2 MB | `7e5fe766c28a7b35` | weights/archive |
| `artifacts/kaggle_reno_sequential_v1/reno-joint-run/code.zip` | 0.0 MB | `67ff1e5ea9bcb0e6` | weights/archive |
| `artifacts/kaggle_reno_sequential_v2/reno-joint-run.zip` | 0.2 MB | `c0d4fd25d78babda` | weights/archive |
| `artifacts/kaggle_reno_sequential_v2/reno-joint-run/code.zip` | 0.0 MB | `21338fd2d139f1b6` | weights/archive |
| `artifacts/kaggle_reno_sequential_v3/reno-joint-run.zip` | 0.2 MB | `40e53b0f1105fc12` | weights/archive |
| `artifacts/kaggle_reno_sequential_v3/reno-joint-run/code.zip` | 0.0 MB | `1053b1991c3dad08` | weights/archive |
| `artifacts/kaggle_reno_sequential_v4/reno-joint-run.zip` | 1.5 MB | `24cea120d4f2707f` | weights/archive |
| `artifacts/kaggle_reno_sequential_v4/reno-joint-run/code.zip` | 0.0 MB | `e7c4e7ad3b6d7216` | weights/archive |
| `artifacts/kaggle_selection_bundle_v1/runs/m1/best.pt` | 2.6 MB | `567fe5e63c3c3048` | weights/archive |
| `artifacts/kaggle_selection_bundle_v1/runs/m1/last.pt` | 6.4 MB | `f27b1131ebf8c0b5` | weights/archive |
| `artifacts/kaggle_selection_bundle_v1/runs/m2/best.pt` | 2.3 MB | `c8e6abde1250db3b` | weights/archive |
| `artifacts/kaggle_selection_bundle_v1/runs/m2/last.pt` | 5.6 MB | `9ad9ac1ffefd61d4` | weights/archive |
| `artifacts/kaggle_selection_bundle_v1/runs/m3/best.pt` | 2.6 MB | `9d44a3a18c3e3945` | weights/archive |
| `artifacts/kaggle_selection_bundle_v1/runs/m3/last.pt` | 6.4 MB | `f7c402c9ba538668` | weights/archive |
| `artifacts/kaggle_teacher_bounded2_shard1/teacher-bounded2-shard-1-of-2.zip` | 4.8 MB | `591f5cc1f3498e23` | weights/archive |
| `artifacts/kaggle_teacher_downloads/alinikkhah2001__reno-teacher-expscale-0-of-2/teacher-expscale-shard-0-of-2.zip` | 306.9 MB | `44cd88f7e6e2c1ef` | gitignored |
| `artifacts/kaggle_teacher_downloads/alinikkhah2001__reno-teacher-expscale-1-of-2_authed/results.zip` | 726.9 MB | `8e42ca4428516a44` | gitignored |
| `artifacts/kaggle_teacher_downloads/alinikkhah2001__reno-teacher-expscale-1-of-2_authed/teacher-expscale-shard-1-of-2.zip` | 319.1 MB | `9c7b24024b3d80f3` | gitignored |
| `artifacts/kaggle_teacher_downloads/alinikkhahiyan__reno-teacher-expscale-1-of-2_authed/results.zip` | 711.4 MB | `beb27dd271ead82d` | gitignored |
| `artifacts/kaggle_teacher_downloads/alinikkhahiyan__reno-teacher-expscale-1-of-2_authed/teacher-expscale-shard-1-of-2.zip` | 312.4 MB | `a4653101e8beca1c` | gitignored |
| `artifacts/kaggle_teacher_downloads/alinikkhahiyan__reno-teacher-expscalev2-2-of-4/teacher-expscalev2-shard-2-of-4.zip` | 263.2 MB | `46f2ce959876af23` | gitignored |
| `artifacts/kaggle_teacher_expscale1_primary_dl/teacher-expscale-shard-1-of-2.zip` | 319.1 MB | `9c7b24024b3d80f3` | gitignored |
| `artifacts/m3_retrain_fixed_20261203T090854Z/best.pt` | 11.3 MB | `076d6527e773ff47` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T090854Z/last.pt` | 11.3 MB | `df12b6a110ce6cdb` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T092250Z_cont/best.pt` | 11.3 MB | `e3327f352f1a0ad0` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T092250Z_cont/last.pt` | 11.3 MB | `861359d3217288a6` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T120349Z/best.pt` | 32.3 MB | `530d515b3a80fb6e` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T120349Z/last.pt` | 32.3 MB | `530d515b3a80fb6e` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T120938Z/best.pt` | 11.3 MB | `48118b1d1625e0b8` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T120938Z/last.pt` | 11.3 MB | `a4d0795fc3992d54` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T122949Z/best.pt` | 11.3 MB | `35e251e6e900feea` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T122949Z/last.pt` | 11.3 MB | `b81355626113a6ed` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T123208Z/best.pt` | 11.3 MB | `3d48ee22e23575fe` | weights/archive |
| `artifacts/m3_retrain_fixed_20261203T123208Z/last.pt` | 11.3 MB | `8cec495107cdcc53` | weights/archive |
| `artifacts/mapper_export_expscale0_primary/train.safetensors` | 47.4 MB | `1c2bcc4b994a0244` | weights/archive |
| `artifacts/mapper_export_expscale0_primary/validation.safetensors` | 10.1 MB | `3df97984beba8e8d` | weights/archive |
| `artifacts/mapper_export_expscale1_primary/train.safetensors` | 49.1 MB | `5247ee47f8406ca1` | weights/archive |
| `artifacts/mapper_export_expscale1_primary/validation.safetensors` | 11.1 MB | `25e781c8381ea971` | weights/archive |
| `artifacts/mapper_export_expscale1_secondary/train.safetensors` | 46.1 MB | `5c408ec1b9f30396` | weights/archive |
| `artifacts/mapper_export_expscale1_secondary/validation.safetensors` | 12.6 MB | `1ecc236d6ca01bea` | weights/archive |
| `artifacts/mapper_export_expscale_partial_v1/train.safetensors` | 97.3 MB | `c303b6a858f61f7c` | weights/archive |
| `artifacts/mapper_export_expscale_partial_v1/validation.safetensors` | 20.4 MB | `761619d1a999be35` | weights/archive |
| `artifacts/mapper_export_expscalev2_shard2/train.safetensors` | 39.5 MB | `548da9adf89927a5` | weights/archive |
| `artifacts/mapper_export_expscalev2_shard2/validation.safetensors` | 9.5 MB | `1d80831131dee6d0` | weights/archive |
| `artifacts/mapper_export_merged_v1/train.safetensors` | 182.7 MB | `de0be5a8c916186e` | gitignored |
| `artifacts/mapper_export_merged_v1/validation.safetensors` | 36.5 MB | `09fad8eda7e552f2` | weights/archive |
| `artifacts/mapper_export_merged_v2/train.safetensors` | 277.9 MB | `a9f71da6f2cbc215` | gitignored |
| `artifacts/mapper_export_merged_v2/validation.safetensors` | 60.2 MB | `33554c4f706db0fb` | weights/archive |
| `artifacts/mapper_export_merged_v2_dedup/train.safetensors` | 231.7 MB | `ee74e51a9dc16dc7` | gitignored |
| `artifacts/mapper_export_merged_v2_dedup/validation.safetensors` | 47.7 MB | `75e20a07bea8314a` | weights/archive |
| `artifacts/mapper_export_merged_v3/train.safetensors` | 325.3 MB | `969e4f7a18753413` | gitignored |
| `artifacts/mapper_export_merged_v3/validation.safetensors` | 70.3 MB | `076f0c7fa08cd40a` | weights/archive |
| `artifacts/mapper_real_export_v1/train.safetensors` | 146.0 MB | `405782a665d30e1a` | gitignored |
| `artifacts/mapper_real_export_v1/validation.safetensors` | 24.3 MB | `05a27253b0e21a14` | weights/archive |
| `artifacts/monitor_fresh7_src/teacher-fresh7-shard-1-of-2.zip` | 0.0 MB | `e3b0c44298fc1c14` | weights/archive |
| `artifacts/monitor_secfresh1_error/teacher-secfresh1-shard-1-of-2.zip` | 0.2 MB | `9affb4550a7f0633` | weights/archive |
| `artifacts/reno_upstream_control_v1_complete/reno-upstream-control.zip` | 7.8 MB | `538f95ae3e3a8417` | weights/archive |
| `artifacts/reno_upstream_control_v1_complete/reno-upstream-control/bundle.zip` | 0.0 MB | `0e478e517d15e029` | weights/archive |
| `artifacts/reno_upstream_control_v1_complete/reno-upstream-control/diagnostic/adapter-step.safetensors` | 1.7 MB | `077b5aa7b2cf3ec5` | weights/archive |
| `artifacts/reno_upstream_control_v1_complete/reno-upstream-control/diagnostic/input.safetensors` | 0.0 MB | `297de6c42f54fc3d` | weights/archive |
| `artifacts/reno_upstream_control_v1_complete/reno-upstream-control/diagnostic/paired.safetensors` | 6.1 MB | `e47d15cb03400496` | weights/archive |
| `artifacts/reno_upstream_control_v1_complete/reno-upstream-control/diagnostic/preparation.safetensors` | 0.1 MB | `71e2a01b587bd24f` | weights/archive |
| `artifacts/reno_upstream_control_v1_complete/reno-upstream-control/diagnostic/upstream-step.safetensors` | 1.7 MB | `094f459fb5f72ba8` | weights/archive |
| `artifacts/reports/bottleneck_mlp_train_val_2026-12-01/best.pt` | 70.3 MB | `e7cd28b2b13a2967` | weights/archive |
| `artifacts/reports/bottleneck_mlp_train_val_2026-12-01/last.pt` | 70.3 MB | `fbbd5904f221e0cb` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path1/synthetic-export/train.safetensors` | 0.0 MB | `a1c1d47b9389ea03` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path1/synthetic-export/validation.safetensors` | 0.0 MB | `b79a79bab9fa9a40` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path1/synthetic-sidecar/train.safetensors` | 0.0 MB | `7453b9d4accf15df` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path1/synthetic-sidecar/validation.safetensors` | 0.0 MB | `002e54c46e4c814b` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path2/path2-trial-0/best.pt` | 0.0 MB | `995cfb79cece57fa` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path2/path2-trial-0/last.pt` | 0.1 MB | `3bb920a9467983a0` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path2/path2-trial-1/last.pt` | 0.1 MB | `f4be286b3ad74155` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path3/path3-smoke/best.pt` | 0.0 MB | `407273e999fe543b` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path3/path3-smoke/last.pt` | 0.1 MB | `b7f264a9b1e47298` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path4/path4-baseline/best.pt` | 0.1 MB | `ee607561246c0b4e` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path4/path4-baseline/last.pt` | 0.1 MB | `25b66917018b7f47` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path4/path4-radial/best.pt` | 0.1 MB | `0a29dc5b978c6895` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path4/path4-radial/last.pt` | 0.1 MB | `4f7084701fd931bd` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-0/last.pt` | 0.1 MB | `9400865b0c9bd72c` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-0/path5_model.pt` | 0.1 MB | `e2a02bda164053f7` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-1/last.pt` | 0.1 MB | `b6f708e2ea5b68fd` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-1/path5_model.pt` | 0.1 MB | `b62803dc3a0e4f6e` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-2/last.pt` | 0.1 MB | `53311b707b68d327` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-2/path5_model.pt` | 0.1 MB | `f037ab5c2fab947e` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-3/last.pt` | 0.1 MB | `a0073013a4899d49` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-3/path5_model.pt` | 0.0 MB | `aa88f955dd7d1cc7` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-3/path5_trainer.pt` | 0.1 MB | `bcb3f95fdaaa0c16` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-4/last.pt` | 0.1 MB | `582483893cac58de` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-4/path5_model.pt` | 0.0 MB | `bc5e9b96963cbaf4` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/path5/path5-trial-4/path5_trainer.pt` | 0.1 MB | `27ec2a17d804ccd6` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/synthetic-export/train.safetensors` | 0.0 MB | `a1c1d47b9389ea03` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/synthetic-export/validation.safetensors` | 0.0 MB | `b79a79bab9fa9a40` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/synthetic-sidecar/train.safetensors` | 0.0 MB | `7453b9d4accf15df` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075729Z/synthetic-sidecar/validation.safetensors` | 0.0 MB | `002e54c46e4c814b` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path1/synthetic-export/train.safetensors` | 0.0 MB | `a1c1d47b9389ea03` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path1/synthetic-export/validation.safetensors` | 0.0 MB | `b79a79bab9fa9a40` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path1/synthetic-sidecar/train.safetensors` | 0.0 MB | `7453b9d4accf15df` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path1/synthetic-sidecar/validation.safetensors` | 0.0 MB | `002e54c46e4c814b` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path2/fixture/train.safetensors` | 0.0 MB | `cda45c85c378a306` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path2/fixture/validation.safetensors` | 0.0 MB | `77d6ddefa74ef653` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path2/path2-trial-0/best.pt` | 0.0 MB | `37fe988dbca5b4e5` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path2/path2-trial-0/last.pt` | 0.1 MB | `c7972e5cfc6226cb` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path2/path2-trial-1/best.pt` | 0.0 MB | `e80ece35a2dda8ce` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path2/path2-trial-1/last.pt` | 0.1 MB | `b18b7af73319722c` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path2/path2-trial-2/best.pt` | 0.0 MB | `91ac1214504d184c` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path2/path2-trial-2/last.pt` | 0.1 MB | `8268c2e5b8e0c450` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path3/path3-smoke/best.pt` | 0.0 MB | `407273e999fe543b` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path3/path3-smoke/last.pt` | 0.1 MB | `694051952b79fe1f` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path4/path4-baseline/best.pt` | 0.1 MB | `ee607561246c0b4e` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path4/path4-baseline/last.pt` | 0.1 MB | `30d8d7d272dbe3ad` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path4/path4-radial/best.pt` | 0.1 MB | `0a29dc5b978c6895` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path4/path4-radial/last.pt` | 0.1 MB | `42d88706d21379b4` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-0/last.pt` | 0.1 MB | `ea6d43551f7b5387` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-0/path5_model.pt` | 0.1 MB | `e2a02bda164053f7` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-1/last.pt` | 0.1 MB | `7a57e6cbc0f475c0` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-1/path5_model.pt` | 0.1 MB | `b62803dc3a0e4f6e` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-2/last.pt` | 0.1 MB | `86a9e12461537c33` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-2/path5_model.pt` | 0.1 MB | `f037ab5c2fab947e` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-3/last.pt` | 0.1 MB | `1655ad53b6711d44` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-3/path5_model.pt` | 0.0 MB | `aa88f955dd7d1cc7` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-3/path5_trainer.pt` | 0.1 MB | `bcb3f95fdaaa0c16` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-4/last.pt` | 0.1 MB | `511e132d2f81caa9` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-4/path5_model.pt` | 0.0 MB | `bc5e9b96963cbaf4` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/path5/path5-trial-4/path5_trainer.pt` | 0.1 MB | `27ec2a17d804ccd6` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/synthetic-export/train.safetensors` | 0.0 MB | `a1c1d47b9389ea03` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/synthetic-export/validation.safetensors` | 0.0 MB | `b79a79bab9fa9a40` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/synthetic-sidecar/train.safetensors` | 0.0 MB | `7453b9d4accf15df` | weights/archive |
| `artifacts/research_paths/parallel_cpu/runs/20261122T075935Z/synthetic-sidecar/validation.safetensors` | 0.0 MB | `002e54c46e4c814b` | weights/archive |
| `artifacts/reward_tilt_partial_v1/high_lift_film/best.pt` | 0.7 MB | `14996e834483b8e9` | weights/archive |
| `artifacts/reward_tilt_partial_v1/high_lift_film/last.pt` | 0.7 MB | `64e432c49546faf0` | weights/archive |
| `artifacts/reward_tilt_partial_v1/reward_weighted_film/best.pt` | 0.7 MB | `f9d0e60ff075134e` | weights/archive |
| `artifacts/reward_tilt_partial_v1/reward_weighted_film/last.pt` | 0.7 MB | `ddbed737fcf1a59d` | weights/archive |
| `artifacts/reward_tilt_partial_v1/reward_weighted_kernel/best.pt` | 0.2 MB | `9e246521730fec2e` | weights/archive |
| `artifacts/reward_tilt_partial_v1/reward_weighted_kernel/last.pt` | 0.2 MB | `1b55306e50236c82` | weights/archive |
| `artifacts/reward_tilt_partial_v1/uniform_film/best.pt` | 0.7 MB | `b95bf67e7fadda8c` | weights/archive |
| `artifacts/reward_tilt_partial_v1/uniform_film/last.pt` | 0.7 MB | `781365fe4941f22c` | weights/archive |
| `artifacts/short_tto_mps_10step_v1/images/00_latents.partial.pt` | 0.1 MB | `2fb991c4a9a8eb57` | weights/archive |
| `artifacts/short_tto_mps_5step_v1/images/00_latents.pt` | 0.1 MB | `35e974b7b8487be2` | weights/archive |
| `artifacts/short_tto_mps_5step_v1/images/01_latents.partial.pt` | 0.1 MB | `34afe8bd99124779` | weights/archive |
| `artifacts/short_tto_mps_smoke/images/00_latents.pt` | 0.1 MB | `a9fb0c495df17fe3` | weights/archive |
| `artifacts/short_tto_mps_v1/images/00_latents.pt` | 0.1 MB | `cab12d23ee6faeb2` | weights/archive |
| `artifacts/short_tto_mps_v1/prompt1_archive/00_latents.pt` | 0.1 MB | `cab12d23ee6faeb2` | weights/archive |
| `artifacts/short_tto_mps_v2/images/00_latents.pt` | 0.1 MB | `92024b468afcfbaf` | weights/archive |
| `artifacts/short_tto_mps_v2/images/01_latents.pt` | 0.1 MB | `3e4af8a68566f1f1` | weights/archive |
| `artifacts/short_tto_mps_v2/images/02_latents.pt` | 0.1 MB | `ccf61eb1be412aeb` | weights/archive |
| `artifacts/short_tto_mps_v2/images/03_latents.pt` | 0.1 MB | `86cabe592ff9a4d8` | weights/archive |
| `artifacts/short_tto_mps_v2/images/04_latents.pt` | 0.1 MB | `3d8fdae27576e37f` | weights/archive |
| `artifacts/short_tto_mps_v2/images/05_latents.pt` | 0.1 MB | `55b50a31b88404d6` | weights/archive |
| `artifacts/short_tto_mps_v2/images/06_latents.pt` | 0.1 MB | `ea2a35cdfec1d304` | weights/archive |
| `artifacts/short_tto_mps_v2/images/07_latents.pt` | 0.1 MB | `5ad19624151bae62` | weights/archive |
| `artifacts/short_tto_mps_v3/images/00_latents.pt` | 0.1 MB | `0b7a9584414423bf` | weights/archive |
| `artifacts/short_tto_mps_v3/images/01_latents.pt` | 0.1 MB | `5368422469e7d068` | weights/archive |
| `artifacts/short_tto_mps_v3/images/02_latents.pt` | 0.1 MB | `877930e81fa4e499` | weights/archive |
| `artifacts/short_tto_mps_v3/images/03_latents.pt` | 0.1 MB | `c33d2f01ca7324a3` | weights/archive |
| `artifacts/short_tto_mps_v3/images/04_latents.pt` | 0.1 MB | `7d2548df6dd98d98` | weights/archive |
| `artifacts/short_tto_mps_v3/images/05_latents.pt` | 0.1 MB | `25e89c3c699cf0d6` | weights/archive |
| `artifacts/short_tto_mps_v3/images/06_latents.pt` | 0.1 MB | `88ab6cf13f85f934` | weights/archive |
| `artifacts/short_tto_mps_v3/images/07_latents.pt` | 0.1 MB | `da211bf3fc63b61d` | weights/archive |
| `artifacts/short_tto_mps_v3/images/08_latents.pt` | 0.1 MB | `87db236eb71e4eef` | weights/archive |
| `artifacts/short_tto_mps_v3/images/09_latents.pt` | 0.1 MB | `5700c1dc5dc08892` | weights/archive |
| `artifacts/short_tto_mps_v3/images/10_latents.pt` | 0.1 MB | `b4fb37a6b36ef6d1` | weights/archive |
| `artifacts/short_tto_mps_v3/images/11_latents.pt` | 0.1 MB | `fa381be0f57e1385` | weights/archive |
| `artifacts/teacher_joint_bottleneck_mlp_2026-12-01/best.pt` | 70.3 MB | `99fd7e8247891c93` | weights/archive |
| `artifacts/teacher_joint_m1_delta_weight_2026-12-01/m1_delta_weight_w64_d2_last.pt` | 3.8 MB | `eee201355fcc70b6` | weights/archive |
| `artifacts/teacher_joint_m1_partial_2026-12-01/m1_d2_w64_zinit_last.pt` | 11.3 MB | `7b52daa804d3fd6a` | weights/archive |
| `artifacts/teacher_joint_m1_partial_2026-12-01/m1_d3_w64_zinit_last.pt` | 16.3 MB | `a75880950d9fdeae` | weights/archive |
| `artifacts/teacher_joint_m1_partial_2026-12-01/m1_w16_last.pt` | 1.0 MB | `da09ca63843815b8` | weights/archive |
| `artifacts/teacher_joint_m1_partial_2026-12-01/m1_w32_last.pt` | 2.4 MB | `5bb80fc1d66beab1` | weights/archive |
| `artifacts/teacher_joint_m2_full_2026-12-02/m2_w128_ld16_zinit_best.pt` | 66.6 MB | `aec3b136a158b410` | weights/archive |
| `artifacts/teacher_joint_m2_full_2026-12-02/m2_w128_ld16_zinit_last.pt` | 66.6 MB | `c6a1285109cdd3df` | weights/archive |
| `artifacts/teacher_joint_m2_full_2026-12-02/m2_w128_ld32_zinit_best.pt` | 66.8 MB | `7ec66b2870ac6f84` | weights/archive |
| `artifacts/teacher_joint_m2_full_2026-12-02/m2_w128_ld32_zinit_last.pt` | 66.8 MB | `b052134aded8cc25` | weights/archive |
| `artifacts/teacher_joint_m2_full_2026-12-02/m2_w32_ld16_beta01_best.pt` | 66.6 MB | `4e6cf8af53123d1a` | weights/archive |
| `artifacts/teacher_joint_m2_full_2026-12-02/m2_w32_ld16_beta01_last.pt` | 66.6 MB | `9b4d2148e5f0b0c6` | weights/archive |
| `artifacts/teacher_joint_m2_mps_smoke_2026-12-02/m2_w128_ld16_zinit_best.pt` | 66.6 MB | `bd6274cd9fd0adf8` | weights/archive |
| `artifacts/teacher_joint_m2_mps_smoke_2026-12-02/m2_w128_ld16_zinit_last.pt` | 66.6 MB | `d6ba1f28fe5d53e4` | weights/archive |
| `artifacts/teacher_joint_m2_mps_smoke_2026-12-02/m2_w128_ld32_zinit_best.pt` | 66.8 MB | `1d13be209512fae5` | weights/archive |
| `artifacts/teacher_joint_m2_mps_smoke_2026-12-02/m2_w128_ld32_zinit_last.pt` | 66.8 MB | `cf87608212b3bdee` | weights/archive |
| `artifacts/teacher_joint_m2_mps_smoke_2026-12-02/m2_w32_ld16_beta01_best.pt` | 66.6 MB | `b7477eadedc10a71` | weights/archive |
| `artifacts/teacher_joint_m2_mps_smoke_2026-12-02/m2_w32_ld16_beta01_last.pt` | 66.6 MB | `35d865d17dfb7396` | weights/archive |
| `artifacts/teacher_joint_m2_partial_2026-12-01/m2_w128_ld16_zinit_last.pt` | 66.6 MB | `b344828bd2ed8041` | weights/archive |
| `artifacts/teacher_joint_m2_partial_2026-12-01/m2_w128_ld32_zinit_last.pt` | 66.8 MB | `dc51e9f4318c2948` | weights/archive |
| `artifacts/teacher_joint_m2_partial_2026-12-01/m2_w32_ld16_beta01_last.pt` | 66.6 MB | `3f415954019cedde` | weights/archive |
| `artifacts/teacher_joint_m2_partial_2026-12-01/m2_w32_ld16_zinit_last.pt` | 9.1 MB | `7b64f6d1c64b1173` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/initial.npy` | 0.1 MB | `93378886f4475924` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/output.npy` | 0.1 MB | `4a6e06a39e43a0f0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0132e973f678226dbe0bf211e4175182facfb672addba73ac09c49feead1faff/teacher.npy` | 0.1 MB | `4a6e06a39e43a0f0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/initial.npy` | 0.1 MB | `ab8f03b0964190dd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/output.npy` | 0.1 MB | `5fdc70c07feed1b2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/04963b61f09bf4483119ba749f28364a2b266a212c09e3826249d421bb2fe410/teacher.npy` | 0.1 MB | `5fdc70c07feed1b2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/initial.npy` | 0.1 MB | `51942a5faa893e04` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/output.npy` | 0.1 MB | `1c11654b207ea35f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0648defcdd786e7a504d0c60fbdbec1eee9752d8dd51e4c0718851bd041ce820/teacher.npy` | 0.1 MB | `1c11654b207ea35f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/initial.npy` | 0.1 MB | `02c73f6d98864890` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/output.npy` | 0.1 MB | `e10492f87c4e2265` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0761c4d1549f0e094586f2ccd2ecb0b9c81ccd16d27563c53e9ba10c0201fc9d/teacher.npy` | 0.1 MB | `e10492f87c4e2265` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/initial.npy` | 0.1 MB | `7f37f7695423a102` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/output.npy` | 0.1 MB | `94ee33c520e57ea9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/0c8f277550912b2a09d750988a541085d10e93e79d3ad9b5b10658480a7eeb2e/teacher.npy` | 0.1 MB | `94ee33c520e57ea9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/initial.npy` | 0.1 MB | `058c3158afd4fe08` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/output.npy` | 0.1 MB | `b8413d975296d93f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1144d21242bce30d7c6a8df158b2c70dbe0caa8cd7c67a0dccd22ca65fa51f00/teacher.npy` | 0.1 MB | `b8413d975296d93f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/initial.npy` | 0.1 MB | `b2a65dfef6c89277` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/output.npy` | 0.1 MB | `b366077cc00c8be3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/127785ad102f6de10fb7c15e83eb8c9dc94999edeea13d71318ad051ddf52dcd/teacher.npy` | 0.1 MB | `b366077cc00c8be3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/initial.npy` | 0.1 MB | `1cddef2a70ffaa2a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/output.npy` | 0.1 MB | `ec40c3479a45b1a8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/14ce2c5d45d02d45ac976a797390839c0b0b2c0697fb44b0d3d9f72f070236b0/teacher.npy` | 0.1 MB | `ec40c3479a45b1a8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1554a0a9c4a0a12b13e35470fe4aaa57dd55a33200069ba8e7174b20335fb8f4/initial.npy` | 0.1 MB | `493aa1fabf5dfc09` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1554a0a9c4a0a12b13e35470fe4aaa57dd55a33200069ba8e7174b20335fb8f4/output.npy` | 0.1 MB | `6527ec7fefb662f4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1554a0a9c4a0a12b13e35470fe4aaa57dd55a33200069ba8e7174b20335fb8f4/teacher.npy` | 0.1 MB | `6527ec7fefb662f4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/15fd26fab917050f8c0a3915e5869cad3ee51c6c8cbbe51b4fa18460a5f37db6/initial.npy` | 0.1 MB | `69f5a7918bb7402e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/15fd26fab917050f8c0a3915e5869cad3ee51c6c8cbbe51b4fa18460a5f37db6/output.npy` | 0.1 MB | `90d4120a24ab4dd3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/15fd26fab917050f8c0a3915e5869cad3ee51c6c8cbbe51b4fa18460a5f37db6/teacher.npy` | 0.1 MB | `90d4120a24ab4dd3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/16dd23d8c25840060089d42468b2217c9fd6ea92905555b452ddec90ce98dd5a/initial.npy` | 0.1 MB | `f8a0e2379b80c34c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/16dd23d8c25840060089d42468b2217c9fd6ea92905555b452ddec90ce98dd5a/output.npy` | 0.1 MB | `3a73e6973ea254be` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/16dd23d8c25840060089d42468b2217c9fd6ea92905555b452ddec90ce98dd5a/teacher.npy` | 0.1 MB | `3a73e6973ea254be` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1701c0deba34606fcaf195aa3c6adee1b41d913fef34b7d0e9925f8e6c4e94ba/initial.npy` | 0.1 MB | `cccc4604ccdb0568` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1701c0deba34606fcaf195aa3c6adee1b41d913fef34b7d0e9925f8e6c4e94ba/output.npy` | 0.1 MB | `73460a967afacbc7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1701c0deba34606fcaf195aa3c6adee1b41d913fef34b7d0e9925f8e6c4e94ba/teacher.npy` | 0.1 MB | `73460a967afacbc7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1aaf1a0e691dddbef6ce70f07b10ff313dff437e553a95b1fd06bfe33290da0e/initial.npy` | 0.1 MB | `6b90a60c50121f27` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1aaf1a0e691dddbef6ce70f07b10ff313dff437e553a95b1fd06bfe33290da0e/output.npy` | 0.1 MB | `ce2deb4b4e80a22e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1aaf1a0e691dddbef6ce70f07b10ff313dff437e553a95b1fd06bfe33290da0e/teacher.npy` | 0.1 MB | `ce2deb4b4e80a22e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1b16788934fdeaf4b293c72898d57b927f2169095b641967a3192e09c2ac8ebf/initial.npy` | 0.1 MB | `fe37b3ac77db79a5` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1b16788934fdeaf4b293c72898d57b927f2169095b641967a3192e09c2ac8ebf/output.npy` | 0.1 MB | `cd1fdbf56e5ec9c9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1b16788934fdeaf4b293c72898d57b927f2169095b641967a3192e09c2ac8ebf/teacher.npy` | 0.1 MB | `cd1fdbf56e5ec9c9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1b3038747f12a0b73aef99a05d73b4158f9c6cf00e25e5d91b8be59ca7c71223/initial.npy` | 0.1 MB | `946f4994baa6520f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1b3038747f12a0b73aef99a05d73b4158f9c6cf00e25e5d91b8be59ca7c71223/output.npy` | 0.1 MB | `9582b41e40efb63a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1b3038747f12a0b73aef99a05d73b4158f9c6cf00e25e5d91b8be59ca7c71223/teacher.npy` | 0.1 MB | `9582b41e40efb63a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1bb89717ef3874a65d7097d762fe1c441d4e3511429c18c701a740296554d1cc/initial.npy` | 0.1 MB | `a414083c111bd3d1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1bb89717ef3874a65d7097d762fe1c441d4e3511429c18c701a740296554d1cc/output.npy` | 0.1 MB | `68d4ee4a45f55695` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1bb89717ef3874a65d7097d762fe1c441d4e3511429c18c701a740296554d1cc/teacher.npy` | 0.1 MB | `68d4ee4a45f55695` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1eec94dcf793978a6b4232509654a63509bc1b2a13db76b0d4ea245aa5610055/initial.npy` | 0.1 MB | `75c99330a760f244` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1eec94dcf793978a6b4232509654a63509bc1b2a13db76b0d4ea245aa5610055/output.npy` | 0.1 MB | `3b2bb59cff1a1597` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/1eec94dcf793978a6b4232509654a63509bc1b2a13db76b0d4ea245aa5610055/teacher.npy` | 0.1 MB | `3b2bb59cff1a1597` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/20ac917ed78d2414808351b1728ca382e4c0c3e8edfcc34904b59162f6c48972/initial.npy` | 0.1 MB | `31078d81ba718a28` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/20ac917ed78d2414808351b1728ca382e4c0c3e8edfcc34904b59162f6c48972/output.npy` | 0.1 MB | `3448862d66d5cf5a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/20ac917ed78d2414808351b1728ca382e4c0c3e8edfcc34904b59162f6c48972/teacher.npy` | 0.1 MB | `3448862d66d5cf5a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/20beb68f8fad455c1e30bbb279bf374e68c12483e8afa505f2a251a19daa990c/initial.npy` | 0.1 MB | `15ec3795ffcb0197` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/20beb68f8fad455c1e30bbb279bf374e68c12483e8afa505f2a251a19daa990c/output.npy` | 0.1 MB | `c5b050ff60b0dbcd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/20beb68f8fad455c1e30bbb279bf374e68c12483e8afa505f2a251a19daa990c/teacher.npy` | 0.1 MB | `c5b050ff60b0dbcd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2123f685c230626acfc519fc47ec9c6fefbed208234ffb8d0de2cef4728cbe1e/initial.npy` | 0.1 MB | `b19a9f83755db6dc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2123f685c230626acfc519fc47ec9c6fefbed208234ffb8d0de2cef4728cbe1e/output.npy` | 0.1 MB | `773acc8bcf8fee93` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2123f685c230626acfc519fc47ec9c6fefbed208234ffb8d0de2cef4728cbe1e/teacher.npy` | 0.1 MB | `773acc8bcf8fee93` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/21f1f24c73a419299698c31485002bdb3f076c9465f5c8259a5c9cf79985a1d0/initial.npy` | 0.1 MB | `d1308eaf9d497e4f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/21f1f24c73a419299698c31485002bdb3f076c9465f5c8259a5c9cf79985a1d0/output.npy` | 0.1 MB | `6e4da56862c4c2fd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/21f1f24c73a419299698c31485002bdb3f076c9465f5c8259a5c9cf79985a1d0/teacher.npy` | 0.1 MB | `6e4da56862c4c2fd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2326d2577f3598fb74c19dd88bec81a083c1c9a1356ba968c35cbb652e869ddd/initial.npy` | 0.1 MB | `00124ffd9a6bcf54` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2326d2577f3598fb74c19dd88bec81a083c1c9a1356ba968c35cbb652e869ddd/output.npy` | 0.1 MB | `99bc00fbdc564f62` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2326d2577f3598fb74c19dd88bec81a083c1c9a1356ba968c35cbb652e869ddd/teacher.npy` | 0.1 MB | `99bc00fbdc564f62` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/24670b4fc47117073056be9acaaaa4b47efb87129061ace6144836b5df572cce/initial.npy` | 0.1 MB | `f8202cb0784b31a8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/24670b4fc47117073056be9acaaaa4b47efb87129061ace6144836b5df572cce/output.npy` | 0.1 MB | `7099fec1f6d6a730` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/24670b4fc47117073056be9acaaaa4b47efb87129061ace6144836b5df572cce/teacher.npy` | 0.1 MB | `7099fec1f6d6a730` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2706ab340c329a5d011cd8fd894f9a68393ce96f8e4009916755b9be81bd1f5e/initial.npy` | 0.1 MB | `d34b9d3133a98fc6` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2706ab340c329a5d011cd8fd894f9a68393ce96f8e4009916755b9be81bd1f5e/output.npy` | 0.1 MB | `b1115d24d6155218` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2706ab340c329a5d011cd8fd894f9a68393ce96f8e4009916755b9be81bd1f5e/teacher.npy` | 0.1 MB | `b1115d24d6155218` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2763367b3120b60c4dffd7ee0037f6d47d4da0b495b3ad08c6048276a4819ea3/initial.npy` | 0.1 MB | `a0c5534ab8beb699` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2763367b3120b60c4dffd7ee0037f6d47d4da0b495b3ad08c6048276a4819ea3/output.npy` | 0.1 MB | `43d28735cecfc9b8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2763367b3120b60c4dffd7ee0037f6d47d4da0b495b3ad08c6048276a4819ea3/teacher.npy` | 0.1 MB | `43d28735cecfc9b8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/27e723c4f90012048b5ffaad0bbf933f379443eeaf60cc6335b672f22433e3a8/initial.npy` | 0.1 MB | `3fdb3bdd9b64ebc9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/27e723c4f90012048b5ffaad0bbf933f379443eeaf60cc6335b672f22433e3a8/output.npy` | 0.1 MB | `aed76f5bc22e3a98` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/27e723c4f90012048b5ffaad0bbf933f379443eeaf60cc6335b672f22433e3a8/teacher.npy` | 0.1 MB | `aed76f5bc22e3a98` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/281ec7a684c8d101e7426bae571afa52f2e5fa0006cc1eda4d19e422f61970cf/initial.npy` | 0.1 MB | `b9882539edd4fca4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/281ec7a684c8d101e7426bae571afa52f2e5fa0006cc1eda4d19e422f61970cf/output.npy` | 0.1 MB | `ac5d793aaea44d89` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/281ec7a684c8d101e7426bae571afa52f2e5fa0006cc1eda4d19e422f61970cf/teacher.npy` | 0.1 MB | `ac5d793aaea44d89` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2827dd3c24c108438b55aa92534419e42209296b9d8b77ce63db5e77d3cfbc51/initial.npy` | 0.1 MB | `9a93582261b4a629` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2827dd3c24c108438b55aa92534419e42209296b9d8b77ce63db5e77d3cfbc51/output.npy` | 0.1 MB | `e901ae6710dead6e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2827dd3c24c108438b55aa92534419e42209296b9d8b77ce63db5e77d3cfbc51/teacher.npy` | 0.1 MB | `e901ae6710dead6e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2b6d3a18745491296868a3ddfc215eb6d25a65f6477bb6f9408b67649ba15758/initial.npy` | 0.1 MB | `01b08883f784497e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2b6d3a18745491296868a3ddfc215eb6d25a65f6477bb6f9408b67649ba15758/output.npy` | 0.1 MB | `9c341ac7a9840750` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/2b6d3a18745491296868a3ddfc215eb6d25a65f6477bb6f9408b67649ba15758/teacher.npy` | 0.1 MB | `9c341ac7a9840750` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/32e08f6613a9393dcb75698afc36e5184f6705008386a006cb994da124e88d61/initial.npy` | 0.1 MB | `5da25effe1db3ab2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/32e08f6613a9393dcb75698afc36e5184f6705008386a006cb994da124e88d61/output.npy` | 0.1 MB | `2a5c5d9444092254` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/32e08f6613a9393dcb75698afc36e5184f6705008386a006cb994da124e88d61/teacher.npy` | 0.1 MB | `2a5c5d9444092254` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/33ba910f7ab8990a4880e662965ef771877c88bfd681e3d3b136f3099271f57c/initial.npy` | 0.1 MB | `bce0ed16f6de77e4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/33ba910f7ab8990a4880e662965ef771877c88bfd681e3d3b136f3099271f57c/output.npy` | 0.1 MB | `79c81c8a16c58011` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/33ba910f7ab8990a4880e662965ef771877c88bfd681e3d3b136f3099271f57c/teacher.npy` | 0.1 MB | `79c81c8a16c58011` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/34012ab5b4655032a5eb419171882678d3b7e32d44deb35dc68ae1d8eb4c05d5/initial.npy` | 0.1 MB | `1392c1f8bc56e8ed` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/34012ab5b4655032a5eb419171882678d3b7e32d44deb35dc68ae1d8eb4c05d5/output.npy` | 0.1 MB | `d82ef13547cf44de` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/34012ab5b4655032a5eb419171882678d3b7e32d44deb35dc68ae1d8eb4c05d5/teacher.npy` | 0.1 MB | `d82ef13547cf44de` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3486fbd6b6879a8f2186e37c072fa91ac896c7afc7d944376edd758ec7774d7d/initial.npy` | 0.1 MB | `efae0d1a92fca16a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3486fbd6b6879a8f2186e37c072fa91ac896c7afc7d944376edd758ec7774d7d/output.npy` | 0.1 MB | `9e6b027a10b1c7af` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3486fbd6b6879a8f2186e37c072fa91ac896c7afc7d944376edd758ec7774d7d/teacher.npy` | 0.1 MB | `9e6b027a10b1c7af` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3520fd37f7e51741ad5375e57d2c4a6ede6db980d6827d09fbac7ce6737a78db/initial.npy` | 0.1 MB | `50c4271bd34c9d41` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3520fd37f7e51741ad5375e57d2c4a6ede6db980d6827d09fbac7ce6737a78db/output.npy` | 0.1 MB | `cd987ee715e4d063` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3520fd37f7e51741ad5375e57d2c4a6ede6db980d6827d09fbac7ce6737a78db/teacher.npy` | 0.1 MB | `cd987ee715e4d063` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/37de111d7005941d350ea3b421eb12467e262c41bce1a25b2c21714230ef4577/initial.npy` | 0.1 MB | `67ec2992ffb0ea71` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/37de111d7005941d350ea3b421eb12467e262c41bce1a25b2c21714230ef4577/output.npy` | 0.1 MB | `e1537507084f0ee6` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/37de111d7005941d350ea3b421eb12467e262c41bce1a25b2c21714230ef4577/teacher.npy` | 0.1 MB | `e1537507084f0ee6` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/38a5e4fef0b336485e263db43849f10c3f4e7b46969ea6e35c303a23532e0a8c/initial.npy` | 0.1 MB | `9eef733ec61ec590` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/38a5e4fef0b336485e263db43849f10c3f4e7b46969ea6e35c303a23532e0a8c/output.npy` | 0.1 MB | `66a4474ad1d8c74e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/38a5e4fef0b336485e263db43849f10c3f4e7b46969ea6e35c303a23532e0a8c/teacher.npy` | 0.1 MB | `66a4474ad1d8c74e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3c1aa1cfcab5591e8e4d5141c4829d2baa242cee1169b6cf2c7d5a8ee66d5db6/initial.npy` | 0.1 MB | `e8a962e3cb41589a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3c1aa1cfcab5591e8e4d5141c4829d2baa242cee1169b6cf2c7d5a8ee66d5db6/output.npy` | 0.1 MB | `5c5f6781f819e03f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3c1aa1cfcab5591e8e4d5141c4829d2baa242cee1169b6cf2c7d5a8ee66d5db6/teacher.npy` | 0.1 MB | `5c5f6781f819e03f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3c91272a2352c31fff17b11b030d54cfc9969a7baa1eab75c49e9b52a3a108af/initial.npy` | 0.1 MB | `a75c4273aa5ad0e6` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3c91272a2352c31fff17b11b030d54cfc9969a7baa1eab75c49e9b52a3a108af/output.npy` | 0.1 MB | `eaa81b581a9ebc2d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3c91272a2352c31fff17b11b030d54cfc9969a7baa1eab75c49e9b52a3a108af/teacher.npy` | 0.1 MB | `eaa81b581a9ebc2d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3e9cc8fcd41cc13b4a6f4117fc9843ef71704437cccb4d92f83f61666247c9bc/initial.npy` | 0.1 MB | `6bb1e582d49bf15b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3e9cc8fcd41cc13b4a6f4117fc9843ef71704437cccb4d92f83f61666247c9bc/output.npy` | 0.1 MB | `c181f010f4a9d697` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3e9cc8fcd41cc13b4a6f4117fc9843ef71704437cccb4d92f83f61666247c9bc/teacher.npy` | 0.1 MB | `c181f010f4a9d697` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3f704be27fd42a2b2fff0df5908e09003754894e9d88f7c544976727a2c04431/initial.npy` | 0.1 MB | `f96fff6e9ff9708d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3f704be27fd42a2b2fff0df5908e09003754894e9d88f7c544976727a2c04431/output.npy` | 0.1 MB | `972507826aae736b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/3f704be27fd42a2b2fff0df5908e09003754894e9d88f7c544976727a2c04431/teacher.npy` | 0.1 MB | `972507826aae736b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/419308aff57b5be2aa11ae89e9a44497f77bef0f5c908d77dba5c07e9a70434b/initial.npy` | 0.1 MB | `e0ea58981f7dc1e2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/419308aff57b5be2aa11ae89e9a44497f77bef0f5c908d77dba5c07e9a70434b/output.npy` | 0.1 MB | `95bee01f33595b7b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/419308aff57b5be2aa11ae89e9a44497f77bef0f5c908d77dba5c07e9a70434b/teacher.npy` | 0.1 MB | `95bee01f33595b7b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/41f5af5b0c0cf69c3930acda4c2e576ebf0810ecf81f6df06babffe8522a4fbd/initial.npy` | 0.1 MB | `d10f18a8eaef9558` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/41f5af5b0c0cf69c3930acda4c2e576ebf0810ecf81f6df06babffe8522a4fbd/output.npy` | 0.1 MB | `a20a4cf72055b01e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/41f5af5b0c0cf69c3930acda4c2e576ebf0810ecf81f6df06babffe8522a4fbd/teacher.npy` | 0.1 MB | `a20a4cf72055b01e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/42b6a91f186a229cae89c45091f5d47250d233f5451d7e5dfbbbcc02a9979de5/initial.npy` | 0.1 MB | `c991bcbf21fc4cc3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/42b6a91f186a229cae89c45091f5d47250d233f5451d7e5dfbbbcc02a9979de5/output.npy` | 0.1 MB | `98669d5880161575` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/42b6a91f186a229cae89c45091f5d47250d233f5451d7e5dfbbbcc02a9979de5/teacher.npy` | 0.1 MB | `98669d5880161575` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/446eb1d48e99e8250540522c64fb257832f99140e0095347b9d1d80b630da955/initial.npy` | 0.1 MB | `0f9a773622dc39e9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/446eb1d48e99e8250540522c64fb257832f99140e0095347b9d1d80b630da955/output.npy` | 0.1 MB | `012cc206fc118e93` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/446eb1d48e99e8250540522c64fb257832f99140e0095347b9d1d80b630da955/teacher.npy` | 0.1 MB | `012cc206fc118e93` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/45ab605b3c5c05cc66a928012fc661cf0a40f500a316ef5a6a4be548a01c4174/initial.npy` | 0.1 MB | `51ed212781290689` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/45ab605b3c5c05cc66a928012fc661cf0a40f500a316ef5a6a4be548a01c4174/output.npy` | 0.1 MB | `c006a5c8a30877e2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/45ab605b3c5c05cc66a928012fc661cf0a40f500a316ef5a6a4be548a01c4174/teacher.npy` | 0.1 MB | `c006a5c8a30877e2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4ae71ee3d0bc061e710e3297891b026a29b041b54dbe04c63aea81ba7c167a7e/initial.npy` | 0.1 MB | `acf27e85a470cae7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4ae71ee3d0bc061e710e3297891b026a29b041b54dbe04c63aea81ba7c167a7e/output.npy` | 0.1 MB | `f7b465e12bb393d4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4ae71ee3d0bc061e710e3297891b026a29b041b54dbe04c63aea81ba7c167a7e/teacher.npy` | 0.1 MB | `f7b465e12bb393d4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4eb3ed0f981acc96d0cbd552db30720e59682aa44d6c9b1649a8c467ff5a01cc/initial.npy` | 0.1 MB | `ca3aa20543deef38` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4eb3ed0f981acc96d0cbd552db30720e59682aa44d6c9b1649a8c467ff5a01cc/output.npy` | 0.1 MB | `7341ea48cf16ffc7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4eb3ed0f981acc96d0cbd552db30720e59682aa44d6c9b1649a8c467ff5a01cc/teacher.npy` | 0.1 MB | `7341ea48cf16ffc7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4f3599caab134cb728b9701b89ae82b1a958e86e01a584334d34281dac313d7c/initial.npy` | 0.1 MB | `5ec5db558bd9aaf9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4f3599caab134cb728b9701b89ae82b1a958e86e01a584334d34281dac313d7c/output.npy` | 0.1 MB | `87257cf9f229b420` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4f3599caab134cb728b9701b89ae82b1a958e86e01a584334d34281dac313d7c/teacher.npy` | 0.1 MB | `87257cf9f229b420` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4f52c8aeb080091880c671fc1e17b197bc17730f6c10f88118149ee962ab3540/initial.npy` | 0.1 MB | `0756d939f4ab01bb` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4f52c8aeb080091880c671fc1e17b197bc17730f6c10f88118149ee962ab3540/output.npy` | 0.1 MB | `cb11cf6a07495f54` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4f52c8aeb080091880c671fc1e17b197bc17730f6c10f88118149ee962ab3540/teacher.npy` | 0.1 MB | `cb11cf6a07495f54` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4fbbb3a78c588814061e9b64353f9503f2fb82cf2abdee3cb09cc1654f95c7ac/initial.npy` | 0.1 MB | `0eb17d9ace1c9330` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4fbbb3a78c588814061e9b64353f9503f2fb82cf2abdee3cb09cc1654f95c7ac/output.npy` | 0.1 MB | `768d24583d3fad11` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4fbbb3a78c588814061e9b64353f9503f2fb82cf2abdee3cb09cc1654f95c7ac/teacher.npy` | 0.1 MB | `768d24583d3fad11` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4fcf1747e6e11541935ac460c2f91ecdda9713babb954109784b500118bce452/initial.npy` | 0.1 MB | `b88b26431247ddeb` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4fcf1747e6e11541935ac460c2f91ecdda9713babb954109784b500118bce452/output.npy` | 0.1 MB | `622eeec08e618884` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/4fcf1747e6e11541935ac460c2f91ecdda9713babb954109784b500118bce452/teacher.npy` | 0.1 MB | `622eeec08e618884` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5129b0b6865bc48fc4c12293c92d910ce2bb7ca6668d7becdd2a8c3044ec71ff/initial.npy` | 0.1 MB | `1bb283adf9d338a0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5129b0b6865bc48fc4c12293c92d910ce2bb7ca6668d7becdd2a8c3044ec71ff/output.npy` | 0.1 MB | `ab73edb33de0e750` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5129b0b6865bc48fc4c12293c92d910ce2bb7ca6668d7becdd2a8c3044ec71ff/teacher.npy` | 0.1 MB | `ab73edb33de0e750` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/529f7e0a6bd55f6b7dbd11624bcd6937911283fdbe4f8e7f1a92ac61511b6d03/initial.npy` | 0.1 MB | `11b2017c1af9f2a2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/529f7e0a6bd55f6b7dbd11624bcd6937911283fdbe4f8e7f1a92ac61511b6d03/output.npy` | 0.1 MB | `aef641918b2dfa17` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/529f7e0a6bd55f6b7dbd11624bcd6937911283fdbe4f8e7f1a92ac61511b6d03/teacher.npy` | 0.1 MB | `aef641918b2dfa17` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5484b17cd5e8d7a871dfdab9cffecbc3569067a788f564714ffa486b762776f4/initial.npy` | 0.1 MB | `b67dbfd320bf87d1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5484b17cd5e8d7a871dfdab9cffecbc3569067a788f564714ffa486b762776f4/output.npy` | 0.1 MB | `4644ed57dce989a5` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5484b17cd5e8d7a871dfdab9cffecbc3569067a788f564714ffa486b762776f4/teacher.npy` | 0.1 MB | `4644ed57dce989a5` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/551be9d12f857c83d6e2f211bec1874a3ddda0107e9c1c1ee3e3ce1f4de0312c/initial.npy` | 0.1 MB | `89ebd88699952db4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/551be9d12f857c83d6e2f211bec1874a3ddda0107e9c1c1ee3e3ce1f4de0312c/output.npy` | 0.1 MB | `b8e46d10fa3a583b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/551be9d12f857c83d6e2f211bec1874a3ddda0107e9c1c1ee3e3ce1f4de0312c/teacher.npy` | 0.1 MB | `b8e46d10fa3a583b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/56dd59f9c7bf2ce831066c5a2f5291564027eb5488f7490b9e98815c7bc262e7/initial.npy` | 0.1 MB | `33f63f3ab0a3d26c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/56dd59f9c7bf2ce831066c5a2f5291564027eb5488f7490b9e98815c7bc262e7/output.npy` | 0.1 MB | `d8080300a45f5e0e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/56dd59f9c7bf2ce831066c5a2f5291564027eb5488f7490b9e98815c7bc262e7/teacher.npy` | 0.1 MB | `d8080300a45f5e0e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/59d1f3040feacd1c507229de66ff900fab6f376f047981864a578b96b18f4bfd/initial.npy` | 0.1 MB | `dc92a781d19d4664` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/59d1f3040feacd1c507229de66ff900fab6f376f047981864a578b96b18f4bfd/output.npy` | 0.1 MB | `d28f0b3d1cd41f2e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/59d1f3040feacd1c507229de66ff900fab6f376f047981864a578b96b18f4bfd/teacher.npy` | 0.1 MB | `d28f0b3d1cd41f2e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/59e3334046c78397a6ae149b7aaf6bab746c2d92a4a587480c8a34c575155cb4/initial.npy` | 0.1 MB | `a41b779528287fbf` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/59e3334046c78397a6ae149b7aaf6bab746c2d92a4a587480c8a34c575155cb4/output.npy` | 0.1 MB | `1760027b3bf3b78d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/59e3334046c78397a6ae149b7aaf6bab746c2d92a4a587480c8a34c575155cb4/teacher.npy` | 0.1 MB | `1760027b3bf3b78d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5f4c7b00dbc69a57d4437616d8ae2e033c9d0000ffee22b7a34dc155902bb848/initial.npy` | 0.1 MB | `f878eed28c566399` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5f4c7b00dbc69a57d4437616d8ae2e033c9d0000ffee22b7a34dc155902bb848/output.npy` | 0.1 MB | `af9e1e162a6aee38` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/5f4c7b00dbc69a57d4437616d8ae2e033c9d0000ffee22b7a34dc155902bb848/teacher.npy` | 0.1 MB | `af9e1e162a6aee38` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/624bb81e666912140b69b76b9d2231aae11f92cd30a3a8d938ce887c99611695/initial.npy` | 0.1 MB | `1fffdd58c06f60ab` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/624bb81e666912140b69b76b9d2231aae11f92cd30a3a8d938ce887c99611695/output.npy` | 0.1 MB | `dbda66e5478242ea` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/624bb81e666912140b69b76b9d2231aae11f92cd30a3a8d938ce887c99611695/teacher.npy` | 0.1 MB | `dbda66e5478242ea` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/63ac5b3a36b32331b3806db71242e859472ecb4cfc2c1d0102624fdccb476168/initial.npy` | 0.1 MB | `928a62c3c28b1835` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/63ac5b3a36b32331b3806db71242e859472ecb4cfc2c1d0102624fdccb476168/output.npy` | 0.1 MB | `b32dd1d645e6456b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/63ac5b3a36b32331b3806db71242e859472ecb4cfc2c1d0102624fdccb476168/teacher.npy` | 0.1 MB | `b32dd1d645e6456b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/64b970b22607138c0220df0e0805cc425eae85b0610552490c8f5f31608ef19f/initial.npy` | 0.1 MB | `2ca9be53e9101722` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/64b970b22607138c0220df0e0805cc425eae85b0610552490c8f5f31608ef19f/output.npy` | 0.1 MB | `94eea69109f6f570` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/64b970b22607138c0220df0e0805cc425eae85b0610552490c8f5f31608ef19f/teacher.npy` | 0.1 MB | `94eea69109f6f570` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/66cbb8b2f2deed71650a8efa4a0a72694173c9275d90369ce118e71dbe48e3db/initial.npy` | 0.1 MB | `20fa7ec513af4616` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/66cbb8b2f2deed71650a8efa4a0a72694173c9275d90369ce118e71dbe48e3db/output.npy` | 0.1 MB | `150b8500f07fc99d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/66cbb8b2f2deed71650a8efa4a0a72694173c9275d90369ce118e71dbe48e3db/teacher.npy` | 0.1 MB | `150b8500f07fc99d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/67660317a71ada983d2a1866ff80ccf8f291b4fa93122d74fa0a77a2c2c8e993/initial.npy` | 0.1 MB | `68657936ebe71a93` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/67660317a71ada983d2a1866ff80ccf8f291b4fa93122d74fa0a77a2c2c8e993/output.npy` | 0.1 MB | `76799386e5a6e703` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/67660317a71ada983d2a1866ff80ccf8f291b4fa93122d74fa0a77a2c2c8e993/teacher.npy` | 0.1 MB | `76799386e5a6e703` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6769cef626640e84c7bb449110c90fa2864ea090f10e5a83d3a170f687eb7ca0/initial.npy` | 0.1 MB | `0a5e6f8d79f2b166` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6769cef626640e84c7bb449110c90fa2864ea090f10e5a83d3a170f687eb7ca0/output.npy` | 0.1 MB | `113c45b2d64fc4ac` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6769cef626640e84c7bb449110c90fa2864ea090f10e5a83d3a170f687eb7ca0/teacher.npy` | 0.1 MB | `113c45b2d64fc4ac` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/68047ce219eaaf5a278ab658bf399b4d7ffb378439272ff54e7f57491de72964/initial.npy` | 0.1 MB | `1e782dfe89dca902` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/68047ce219eaaf5a278ab658bf399b4d7ffb378439272ff54e7f57491de72964/output.npy` | 0.1 MB | `e6c2b68b2b8c847e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/68047ce219eaaf5a278ab658bf399b4d7ffb378439272ff54e7f57491de72964/teacher.npy` | 0.1 MB | `e6c2b68b2b8c847e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/68ed29fb5aeb5dc62483d970723885808b9056d70deece6527398fb98d4321c2/initial.npy` | 0.1 MB | `10f2771dba57b921` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/68ed29fb5aeb5dc62483d970723885808b9056d70deece6527398fb98d4321c2/output.npy` | 0.1 MB | `e11b158a34b8b654` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/68ed29fb5aeb5dc62483d970723885808b9056d70deece6527398fb98d4321c2/teacher.npy` | 0.1 MB | `e11b158a34b8b654` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/69048688ed91ce5a7a49762e3d2da138ad6e95469718860f7f52c32908ebdd6c/initial.npy` | 0.1 MB | `1d46b055ab9738cc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/69048688ed91ce5a7a49762e3d2da138ad6e95469718860f7f52c32908ebdd6c/output.npy` | 0.1 MB | `beb377f00ba85a44` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/69048688ed91ce5a7a49762e3d2da138ad6e95469718860f7f52c32908ebdd6c/teacher.npy` | 0.1 MB | `beb377f00ba85a44` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/699f2cb4e8d24c144650b542232ed42ab87bac05c9d1884d11ad1bd29eb226d5/initial.npy` | 0.1 MB | `93fa7f3ca4c4add2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/699f2cb4e8d24c144650b542232ed42ab87bac05c9d1884d11ad1bd29eb226d5/output.npy` | 0.1 MB | `b897700e9318befc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/699f2cb4e8d24c144650b542232ed42ab87bac05c9d1884d11ad1bd29eb226d5/teacher.npy` | 0.1 MB | `b897700e9318befc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6d958ce1d7d29b5e4720dd8251f6e167ca0464c06667601f733cc6f600f7469d/initial.npy` | 0.1 MB | `08db234ef1f3d13c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6d958ce1d7d29b5e4720dd8251f6e167ca0464c06667601f733cc6f600f7469d/output.npy` | 0.1 MB | `c0972ab8da6ef7da` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6d958ce1d7d29b5e4720dd8251f6e167ca0464c06667601f733cc6f600f7469d/teacher.npy` | 0.1 MB | `c0972ab8da6ef7da` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6f1dfca017a78c6271148ca86e634ed912c4ff5e546a8f4bc198efa726a0a7b6/initial.npy` | 0.1 MB | `3c0c2bb126075a57` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6f1dfca017a78c6271148ca86e634ed912c4ff5e546a8f4bc198efa726a0a7b6/output.npy` | 0.1 MB | `73e6fc114817a915` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6f1dfca017a78c6271148ca86e634ed912c4ff5e546a8f4bc198efa726a0a7b6/teacher.npy` | 0.1 MB | `73e6fc114817a915` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6f65f336a8ba8410749138076c91dcef2cc955dee3be73dab7dc00721d1f3aef/initial.npy` | 0.1 MB | `459e74a8fb9134d7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6f65f336a8ba8410749138076c91dcef2cc955dee3be73dab7dc00721d1f3aef/output.npy` | 0.1 MB | `0f58d12b3aebd4a9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/6f65f336a8ba8410749138076c91dcef2cc955dee3be73dab7dc00721d1f3aef/teacher.npy` | 0.1 MB | `0f58d12b3aebd4a9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/71ce218bf98004cf4b2e3eb1909c7dec71dfa3e1d5d6a4996df754243fd2904e/initial.npy` | 0.1 MB | `cbae6f1e9c91ec9c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/71ce218bf98004cf4b2e3eb1909c7dec71dfa3e1d5d6a4996df754243fd2904e/output.npy` | 0.1 MB | `1f23c356a7b34a23` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/71ce218bf98004cf4b2e3eb1909c7dec71dfa3e1d5d6a4996df754243fd2904e/teacher.npy` | 0.1 MB | `1f23c356a7b34a23` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/744e798d0e8cb7ece9695a6345a2da458054dd9f90dfd01c5aeb740d316ed84a/initial.npy` | 0.1 MB | `5cd791e4228f7725` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/744e798d0e8cb7ece9695a6345a2da458054dd9f90dfd01c5aeb740d316ed84a/output.npy` | 0.1 MB | `a301298e3b52490a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/744e798d0e8cb7ece9695a6345a2da458054dd9f90dfd01c5aeb740d316ed84a/teacher.npy` | 0.1 MB | `a301298e3b52490a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7687183b7904bcf395ff98b8d03872d2ea4e17893dc652e3b84303dbc299c3dc/initial.npy` | 0.1 MB | `1f6004875e67e716` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7687183b7904bcf395ff98b8d03872d2ea4e17893dc652e3b84303dbc299c3dc/output.npy` | 0.1 MB | `d631a990c7b3b844` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7687183b7904bcf395ff98b8d03872d2ea4e17893dc652e3b84303dbc299c3dc/teacher.npy` | 0.1 MB | `d631a990c7b3b844` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7769816c9ea82fbf59b8244e13b2b3641bb20bd01db891ee3f2f9b3e58ef1871/initial.npy` | 0.1 MB | `f15b3b16321a259d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7769816c9ea82fbf59b8244e13b2b3641bb20bd01db891ee3f2f9b3e58ef1871/output.npy` | 0.1 MB | `2e7fad2ec0cb37ec` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7769816c9ea82fbf59b8244e13b2b3641bb20bd01db891ee3f2f9b3e58ef1871/teacher.npy` | 0.1 MB | `2e7fad2ec0cb37ec` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/77c10054132b8a39e5b86ba7230713cc9af6a4466c664381cfbc3b195f2b7162/initial.npy` | 0.1 MB | `7486daffb8a0bc44` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/77c10054132b8a39e5b86ba7230713cc9af6a4466c664381cfbc3b195f2b7162/output.npy` | 0.1 MB | `b36f1243c1b1a5d0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/77c10054132b8a39e5b86ba7230713cc9af6a4466c664381cfbc3b195f2b7162/teacher.npy` | 0.1 MB | `b36f1243c1b1a5d0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7b7025adce312769ef99f95b92cb33b60b104cf196f7eb18e3dc2ffcd2caa107/initial.npy` | 0.1 MB | `384304b217e2fb74` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7b7025adce312769ef99f95b92cb33b60b104cf196f7eb18e3dc2ffcd2caa107/output.npy` | 0.1 MB | `55e5d8405a1e10fb` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7b7025adce312769ef99f95b92cb33b60b104cf196f7eb18e3dc2ffcd2caa107/teacher.npy` | 0.1 MB | `55e5d8405a1e10fb` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7f0c293c92deaa9bb93d727df77331534580533f3502296409a55cbefc463b0c/initial.npy` | 0.1 MB | `2c5e55a832e4b151` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7f0c293c92deaa9bb93d727df77331534580533f3502296409a55cbefc463b0c/output.npy` | 0.1 MB | `6218bce8e41f39be` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7f0c293c92deaa9bb93d727df77331534580533f3502296409a55cbefc463b0c/teacher.npy` | 0.1 MB | `6218bce8e41f39be` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7f37e225a4ac7eb6c1b34a158e2d6a1ce1e917f71be725c08ba91fbfd6e7923c/initial.npy` | 0.1 MB | `b64ecf6cc130a26e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7f37e225a4ac7eb6c1b34a158e2d6a1ce1e917f71be725c08ba91fbfd6e7923c/output.npy` | 0.1 MB | `5a43f5d596272cfa` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/7f37e225a4ac7eb6c1b34a158e2d6a1ce1e917f71be725c08ba91fbfd6e7923c/teacher.npy` | 0.1 MB | `5a43f5d596272cfa` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8325341ebe775895180d0c648c95c70a5d65c29db08bc4fc3b29380937c66a69/initial.npy` | 0.1 MB | `0376e992969822fc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8325341ebe775895180d0c648c95c70a5d65c29db08bc4fc3b29380937c66a69/output.npy` | 0.1 MB | `1f795076fd6b0d7f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8325341ebe775895180d0c648c95c70a5d65c29db08bc4fc3b29380937c66a69/teacher.npy` | 0.1 MB | `1f795076fd6b0d7f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/847cec123ccbcf069b217b2a80112ec3b6a92d69caa7257e889fd80342b7abfd/initial.npy` | 0.1 MB | `61fef430e1c839ea` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/847cec123ccbcf069b217b2a80112ec3b6a92d69caa7257e889fd80342b7abfd/output.npy` | 0.1 MB | `74fd5c5023133a01` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/847cec123ccbcf069b217b2a80112ec3b6a92d69caa7257e889fd80342b7abfd/teacher.npy` | 0.1 MB | `74fd5c5023133a01` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/849572f41716fb0f21d73700da4ed6593ab52f301c8d11ddca7fef65f5f82e02/initial.npy` | 0.1 MB | `52fed6c48408766b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/849572f41716fb0f21d73700da4ed6593ab52f301c8d11ddca7fef65f5f82e02/output.npy` | 0.1 MB | `8605a64212b05164` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/849572f41716fb0f21d73700da4ed6593ab52f301c8d11ddca7fef65f5f82e02/teacher.npy` | 0.1 MB | `8605a64212b05164` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/860ed59d49cdf004f7ae9a5f54f6a3504bd654563ef1fdd6486bf87b37440871/initial.npy` | 0.1 MB | `2335af527a306ab5` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/860ed59d49cdf004f7ae9a5f54f6a3504bd654563ef1fdd6486bf87b37440871/output.npy` | 0.1 MB | `962ed946c81c6c6e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/860ed59d49cdf004f7ae9a5f54f6a3504bd654563ef1fdd6486bf87b37440871/teacher.npy` | 0.1 MB | `962ed946c81c6c6e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/879945d49272fa5a8f9e4d98134423f711919ac2e7aaba2d3518069abf3bc50f/initial.npy` | 0.1 MB | `fa7c970ebf248d9e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/879945d49272fa5a8f9e4d98134423f711919ac2e7aaba2d3518069abf3bc50f/output.npy` | 0.1 MB | `0e1b16b1dc9b77ca` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/879945d49272fa5a8f9e4d98134423f711919ac2e7aaba2d3518069abf3bc50f/teacher.npy` | 0.1 MB | `0e1b16b1dc9b77ca` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/87e3a5315efa153a0a44127b959d3b18d044769e4bdf3c7e467c6fd5f9848da5/initial.npy` | 0.1 MB | `0eb307949af12b71` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/87e3a5315efa153a0a44127b959d3b18d044769e4bdf3c7e467c6fd5f9848da5/output.npy` | 0.1 MB | `9ceba1744325faec` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/87e3a5315efa153a0a44127b959d3b18d044769e4bdf3c7e467c6fd5f9848da5/teacher.npy` | 0.1 MB | `9ceba1744325faec` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8809d284a05515bc1224876547fca658467c56bad9e1e8a079ffb8a22171363d/initial.npy` | 0.1 MB | `a3348ed63e69557f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8809d284a05515bc1224876547fca658467c56bad9e1e8a079ffb8a22171363d/output.npy` | 0.1 MB | `fa726a7a58bb91b0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8809d284a05515bc1224876547fca658467c56bad9e1e8a079ffb8a22171363d/teacher.npy` | 0.1 MB | `fa726a7a58bb91b0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8a62b4138be587c1e9a689daca31db444f49d9e5425c6c4943ef69573c0abb70/initial.npy` | 0.1 MB | `9a862e434f9a0c98` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8a62b4138be587c1e9a689daca31db444f49d9e5425c6c4943ef69573c0abb70/output.npy` | 0.1 MB | `05914c65b8ecf21b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8a62b4138be587c1e9a689daca31db444f49d9e5425c6c4943ef69573c0abb70/teacher.npy` | 0.1 MB | `05914c65b8ecf21b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8c47c237418ab23e6faf0d7211d3773f2533bbe635d91072cfed88256c75d030/initial.npy` | 0.1 MB | `9aa156a802ddeb0e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8c47c237418ab23e6faf0d7211d3773f2533bbe635d91072cfed88256c75d030/output.npy` | 0.1 MB | `86ac389c5000ff32` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8c47c237418ab23e6faf0d7211d3773f2533bbe635d91072cfed88256c75d030/teacher.npy` | 0.1 MB | `86ac389c5000ff32` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8d0eb24192a28bfd5000f71473f5165e3e5bdf0fff4cea16858374c45b4a5c0b/initial.npy` | 0.1 MB | `536073c97efc447a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8d0eb24192a28bfd5000f71473f5165e3e5bdf0fff4cea16858374c45b4a5c0b/output.npy` | 0.1 MB | `a549d1635597f06f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8d0eb24192a28bfd5000f71473f5165e3e5bdf0fff4cea16858374c45b4a5c0b/teacher.npy` | 0.1 MB | `a549d1635597f06f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8ddb632488a2d7abdb2a37d76d68968552f2bd7d7c5101224b931f600cfd642f/initial.npy` | 0.1 MB | `3afdcc4367e6a58b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8ddb632488a2d7abdb2a37d76d68968552f2bd7d7c5101224b931f600cfd642f/output.npy` | 0.1 MB | `f534d2369fbf8593` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8ddb632488a2d7abdb2a37d76d68968552f2bd7d7c5101224b931f600cfd642f/teacher.npy` | 0.1 MB | `f534d2369fbf8593` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8e9d8b7c415f8affb2c30dc7090c9902e1f526ff932a82a40a9c568f7b807713/initial.npy` | 0.1 MB | `899fade2e5169a24` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8e9d8b7c415f8affb2c30dc7090c9902e1f526ff932a82a40a9c568f7b807713/output.npy` | 0.1 MB | `2cf1bd8da16fc20d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8e9d8b7c415f8affb2c30dc7090c9902e1f526ff932a82a40a9c568f7b807713/teacher.npy` | 0.1 MB | `2cf1bd8da16fc20d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8fa9918b8081f01a54295f527d5ac6fa8aab2893ddd9c6b25482fb5df526e5e6/initial.npy` | 0.1 MB | `f420cd20e50ef295` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8fa9918b8081f01a54295f527d5ac6fa8aab2893ddd9c6b25482fb5df526e5e6/output.npy` | 0.1 MB | `022a5a155aaf6b47` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/8fa9918b8081f01a54295f527d5ac6fa8aab2893ddd9c6b25482fb5df526e5e6/teacher.npy` | 0.1 MB | `022a5a155aaf6b47` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/91a466167ff01bd90725f78d288fae7f772b65f0a7e9f309e5bac78054e4ddb4/initial.npy` | 0.1 MB | `2c1754fb6b50a2c8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/91a466167ff01bd90725f78d288fae7f772b65f0a7e9f309e5bac78054e4ddb4/output.npy` | 0.1 MB | `58d3d10310f798ff` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/91a466167ff01bd90725f78d288fae7f772b65f0a7e9f309e5bac78054e4ddb4/teacher.npy` | 0.1 MB | `58d3d10310f798ff` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9545ed5aa30c382b3e0ebeb051f29f355813cbf4133b1ae5fb402f69955ca549/initial.npy` | 0.1 MB | `39500f8b0154ff5b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9545ed5aa30c382b3e0ebeb051f29f355813cbf4133b1ae5fb402f69955ca549/output.npy` | 0.1 MB | `fbd84955f3f3b5fc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9545ed5aa30c382b3e0ebeb051f29f355813cbf4133b1ae5fb402f69955ca549/teacher.npy` | 0.1 MB | `fbd84955f3f3b5fc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/973ad439401b6a429229d39d6937cb4a53c33bdb11f11d2b3d7895449a1eafad/initial.npy` | 0.1 MB | `0dbbb07d126e9482` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/973ad439401b6a429229d39d6937cb4a53c33bdb11f11d2b3d7895449a1eafad/output.npy` | 0.1 MB | `371efa8afca41699` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/973ad439401b6a429229d39d6937cb4a53c33bdb11f11d2b3d7895449a1eafad/teacher.npy` | 0.1 MB | `371efa8afca41699` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/98a5dff111134646e6d53d513309f5b2843bd832e5ac5812c468ce3a9162486c/initial.npy` | 0.1 MB | `f22f17fd194862c9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/98a5dff111134646e6d53d513309f5b2843bd832e5ac5812c468ce3a9162486c/output.npy` | 0.1 MB | `01283bf1606d9502` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/98a5dff111134646e6d53d513309f5b2843bd832e5ac5812c468ce3a9162486c/teacher.npy` | 0.1 MB | `01283bf1606d9502` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/99fa03fbbcacf8277813a8c1cdafc519b569a1a23063b966972565598f8c84ec/initial.npy` | 0.1 MB | `1dd94e6b8d19b815` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/99fa03fbbcacf8277813a8c1cdafc519b569a1a23063b966972565598f8c84ec/output.npy` | 0.1 MB | `28558a00ddcc5402` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/99fa03fbbcacf8277813a8c1cdafc519b569a1a23063b966972565598f8c84ec/teacher.npy` | 0.1 MB | `28558a00ddcc5402` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9a2f33b6b88430ff25d738fe22a28b79d9e8570c220571c764102346516565eb/initial.npy` | 0.1 MB | `5158e8ab3a259b35` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9a2f33b6b88430ff25d738fe22a28b79d9e8570c220571c764102346516565eb/output.npy` | 0.1 MB | `592d21ac591f2ccc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9a2f33b6b88430ff25d738fe22a28b79d9e8570c220571c764102346516565eb/teacher.npy` | 0.1 MB | `592d21ac591f2ccc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9a8e427f7c52506aa01b93ffc1c3eb01c5d503f8a5c4392464acf51395251ece/initial.npy` | 0.1 MB | `a0eef7fc8df1498d` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9a8e427f7c52506aa01b93ffc1c3eb01c5d503f8a5c4392464acf51395251ece/output.npy` | 0.1 MB | `2ec6c7c8fc150a45` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9a8e427f7c52506aa01b93ffc1c3eb01c5d503f8a5c4392464acf51395251ece/teacher.npy` | 0.1 MB | `2ec6c7c8fc150a45` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9b31a340bce4dde245d1afff96ccfb00260fbad3489dc33552f97e3c4386fa17/initial.npy` | 0.1 MB | `7f97715ffaddf901` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9b31a340bce4dde245d1afff96ccfb00260fbad3489dc33552f97e3c4386fa17/output.npy` | 0.1 MB | `094f49f83d8972b5` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9b31a340bce4dde245d1afff96ccfb00260fbad3489dc33552f97e3c4386fa17/teacher.npy` | 0.1 MB | `094f49f83d8972b5` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9c2917abffde1050d6b0cd016ba186b52a94111c4cd194a576efb25459082057/initial.npy` | 0.1 MB | `8a3b46ac443451b2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9c2917abffde1050d6b0cd016ba186b52a94111c4cd194a576efb25459082057/output.npy` | 0.1 MB | `c530f8dc2e0668e1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9c2917abffde1050d6b0cd016ba186b52a94111c4cd194a576efb25459082057/teacher.npy` | 0.1 MB | `c530f8dc2e0668e1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9d28b1726aab7cd66e75de60a83093e28c55d5252bb7051f483a9d312b932860/initial.npy` | 0.1 MB | `c96c23981a7a3a35` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9d28b1726aab7cd66e75de60a83093e28c55d5252bb7051f483a9d312b932860/output.npy` | 0.1 MB | `ec8ac8a350807d6a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/9d28b1726aab7cd66e75de60a83093e28c55d5252bb7051f483a9d312b932860/teacher.npy` | 0.1 MB | `ec8ac8a350807d6a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a0234cd88c1645701e83173e2c0b126b4314c7e9756eefdf21097e2f5d1255ff/initial.npy` | 0.1 MB | `05488b5da3ccc067` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a0234cd88c1645701e83173e2c0b126b4314c7e9756eefdf21097e2f5d1255ff/output.npy` | 0.1 MB | `0e289056128d6ab7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a0234cd88c1645701e83173e2c0b126b4314c7e9756eefdf21097e2f5d1255ff/teacher.npy` | 0.1 MB | `0e289056128d6ab7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a08ca04118aa9cc20c8c1a24eeeef0c4f9d5a79a71aa678769b0e6d328700fc6/initial.npy` | 0.1 MB | `6e5e986a5f6f294c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a08ca04118aa9cc20c8c1a24eeeef0c4f9d5a79a71aa678769b0e6d328700fc6/output.npy` | 0.1 MB | `c673986603f36321` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a08ca04118aa9cc20c8c1a24eeeef0c4f9d5a79a71aa678769b0e6d328700fc6/teacher.npy` | 0.1 MB | `c673986603f36321` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a0ebeed3c0b9f4e8f1c576cb5fd7e06d619fe5e20c5daf0e9478a87e32644c8d/initial.npy` | 0.1 MB | `81aeeb344a38cbdc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a0ebeed3c0b9f4e8f1c576cb5fd7e06d619fe5e20c5daf0e9478a87e32644c8d/output.npy` | 0.1 MB | `4d659180ae51207b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a0ebeed3c0b9f4e8f1c576cb5fd7e06d619fe5e20c5daf0e9478a87e32644c8d/teacher.npy` | 0.1 MB | `4d659180ae51207b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2ab8542d4c577f1b64d81abbbe47f1f5cee412c32035664160b720f46621f9c/initial.npy` | 0.1 MB | `1dc95cab6e48503b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2ab8542d4c577f1b64d81abbbe47f1f5cee412c32035664160b720f46621f9c/output.npy` | 0.1 MB | `c0e35ffc6d3f29a2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2ab8542d4c577f1b64d81abbbe47f1f5cee412c32035664160b720f46621f9c/teacher.npy` | 0.1 MB | `c0e35ffc6d3f29a2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2cd37ebd5db6391e79159322537ae1cdeb319ad2d68a382e6d5839c25ed4c8b/initial.npy` | 0.1 MB | `d5c94cc9272f7bbb` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2cd37ebd5db6391e79159322537ae1cdeb319ad2d68a382e6d5839c25ed4c8b/output.npy` | 0.1 MB | `4244e8625c248dc7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2cd37ebd5db6391e79159322537ae1cdeb319ad2d68a382e6d5839c25ed4c8b/teacher.npy` | 0.1 MB | `4244e8625c248dc7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2ee51046b62e8a34a7dc92d2f47d5b13116c5b96127c6ee65d606959e407b56/initial.npy` | 0.1 MB | `a6b0f0815017b6f9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2ee51046b62e8a34a7dc92d2f47d5b13116c5b96127c6ee65d606959e407b56/output.npy` | 0.1 MB | `7132958fa88b41da` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a2ee51046b62e8a34a7dc92d2f47d5b13116c5b96127c6ee65d606959e407b56/teacher.npy` | 0.1 MB | `7132958fa88b41da` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a59e3e4c1397a8aa1d3fadf27f65c39d72899d0d23bb2f151f4082b08a50a4c1/initial.npy` | 0.1 MB | `3dc8d51c8efb1f5a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a59e3e4c1397a8aa1d3fadf27f65c39d72899d0d23bb2f151f4082b08a50a4c1/output.npy` | 0.1 MB | `e074e0344c82dd22` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a59e3e4c1397a8aa1d3fadf27f65c39d72899d0d23bb2f151f4082b08a50a4c1/teacher.npy` | 0.1 MB | `e074e0344c82dd22` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a5d74790c3889b5155ac09294c4fe369508814677040ac47e7f8bfe6c51d38ac/initial.npy` | 0.1 MB | `c7a8943cf44ed0f7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a5d74790c3889b5155ac09294c4fe369508814677040ac47e7f8bfe6c51d38ac/output.npy` | 0.1 MB | `7269769dc6c36fba` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a5d74790c3889b5155ac09294c4fe369508814677040ac47e7f8bfe6c51d38ac/teacher.npy` | 0.1 MB | `7269769dc6c36fba` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a718535b6e55cf51a8502d5a11b3b57002cb576a9a57308d983457cf16d70a4b/initial.npy` | 0.1 MB | `6aa3f76234951629` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a718535b6e55cf51a8502d5a11b3b57002cb576a9a57308d983457cf16d70a4b/output.npy` | 0.1 MB | `631ad80bd8f97c49` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a718535b6e55cf51a8502d5a11b3b57002cb576a9a57308d983457cf16d70a4b/teacher.npy` | 0.1 MB | `631ad80bd8f97c49` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a989a4e1e228a13962fb2c25a6a4b22fdf3cdac7a3838369b1d7c4bfc1bb0a27/initial.npy` | 0.1 MB | `491150de0e0b7df6` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a989a4e1e228a13962fb2c25a6a4b22fdf3cdac7a3838369b1d7c4bfc1bb0a27/output.npy` | 0.1 MB | `102a26bad64a34bd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/a989a4e1e228a13962fb2c25a6a4b22fdf3cdac7a3838369b1d7c4bfc1bb0a27/teacher.npy` | 0.1 MB | `102a26bad64a34bd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ab55d1f14527e66c598b28a929265f0a6802a3dabda6b23f4c96ce29ef2b521b/initial.npy` | 0.1 MB | `faa9eee6829bc1ef` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ab55d1f14527e66c598b28a929265f0a6802a3dabda6b23f4c96ce29ef2b521b/output.npy` | 0.1 MB | `a69d65fc41dffc68` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ab55d1f14527e66c598b28a929265f0a6802a3dabda6b23f4c96ce29ef2b521b/teacher.npy` | 0.1 MB | `a69d65fc41dffc68` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ac27128c98ec33a02f9f2d371397fc7550bfbfb96f90370a3eae10fb50f4f503/initial.npy` | 0.1 MB | `221d215fd5641a24` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ac27128c98ec33a02f9f2d371397fc7550bfbfb96f90370a3eae10fb50f4f503/output.npy` | 0.1 MB | `e464546555092781` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ac27128c98ec33a02f9f2d371397fc7550bfbfb96f90370a3eae10fb50f4f503/teacher.npy` | 0.1 MB | `e464546555092781` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ac2e1bfed22812be22f56756b65c799eb06d64c1b8275f6d36402e5a71e4804e/initial.npy` | 0.1 MB | `972e584200ef8a65` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ac2e1bfed22812be22f56756b65c799eb06d64c1b8275f6d36402e5a71e4804e/output.npy` | 0.1 MB | `0431d15a58995746` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ac2e1bfed22812be22f56756b65c799eb06d64c1b8275f6d36402e5a71e4804e/teacher.npy` | 0.1 MB | `0431d15a58995746` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ad2595325175e974ad573a26af821018780c4d1d3345c5aa0a406012e63124ff/initial.npy` | 0.1 MB | `572bd36ae6e7daeb` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ad2595325175e974ad573a26af821018780c4d1d3345c5aa0a406012e63124ff/output.npy` | 0.1 MB | `b3a701385081a787` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ad2595325175e974ad573a26af821018780c4d1d3345c5aa0a406012e63124ff/teacher.npy` | 0.1 MB | `b3a701385081a787` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/adea75743d62e977de571a2eaded77a64004ac0d30a54f64967053e44bce1c3c/initial.npy` | 0.1 MB | `e4553a62c2efbe18` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/adea75743d62e977de571a2eaded77a64004ac0d30a54f64967053e44bce1c3c/output.npy` | 0.1 MB | `5c28017944dfd616` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/adea75743d62e977de571a2eaded77a64004ac0d30a54f64967053e44bce1c3c/teacher.npy` | 0.1 MB | `5c28017944dfd616` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ae3c99daca02f4045fc3a359ecce7f4f7472945b93766fd1516a3600668dc98d/initial.npy` | 0.1 MB | `c374d7aceee87921` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ae3c99daca02f4045fc3a359ecce7f4f7472945b93766fd1516a3600668dc98d/output.npy` | 0.1 MB | `8445615c33574666` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ae3c99daca02f4045fc3a359ecce7f4f7472945b93766fd1516a3600668dc98d/teacher.npy` | 0.1 MB | `8445615c33574666` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/aef295cc64bad86188a50210beec48de5ecfb01d95a1d218b161412da8a848f7/initial.npy` | 0.1 MB | `356b8b61b5275029` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/aef295cc64bad86188a50210beec48de5ecfb01d95a1d218b161412da8a848f7/output.npy` | 0.1 MB | `e94fa12f0b4d4b57` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/aef295cc64bad86188a50210beec48de5ecfb01d95a1d218b161412da8a848f7/teacher.npy` | 0.1 MB | `e94fa12f0b4d4b57` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/aff22f1217098b7bbfc6434da29f8846c1a7e7ac0df8c883d738e43984a9c5cd/initial.npy` | 0.1 MB | `331f1dd4da480edb` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/aff22f1217098b7bbfc6434da29f8846c1a7e7ac0df8c883d738e43984a9c5cd/output.npy` | 0.1 MB | `b0c85aa5cd2458d0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/aff22f1217098b7bbfc6434da29f8846c1a7e7ac0df8c883d738e43984a9c5cd/teacher.npy` | 0.1 MB | `b0c85aa5cd2458d0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b01325b97683bb4b211f8b226962f6ed12c9663ab3ebadb2cb09cd5ece269718/initial.npy` | 0.1 MB | `0b9d2c20a10c5c93` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b01325b97683bb4b211f8b226962f6ed12c9663ab3ebadb2cb09cd5ece269718/output.npy` | 0.1 MB | `7686e4f1ae44fa84` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b01325b97683bb4b211f8b226962f6ed12c9663ab3ebadb2cb09cd5ece269718/teacher.npy` | 0.1 MB | `7686e4f1ae44fa84` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b0725ea0b66645990e05dd08856ea5504e8ab2154eb94ea05176622e0ac0fec0/initial.npy` | 0.1 MB | `33421ad8e29600d2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b0725ea0b66645990e05dd08856ea5504e8ab2154eb94ea05176622e0ac0fec0/output.npy` | 0.1 MB | `e3ba0a310beafaed` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b0725ea0b66645990e05dd08856ea5504e8ab2154eb94ea05176622e0ac0fec0/teacher.npy` | 0.1 MB | `e3ba0a310beafaed` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b10ef3831590b909e11ebd26401c1a990653c2ac9db5ffa9bafcb148739308ab/initial.npy` | 0.1 MB | `6e05adcaf9839bc1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b10ef3831590b909e11ebd26401c1a990653c2ac9db5ffa9bafcb148739308ab/output.npy` | 0.1 MB | `00dbf38730eaafc3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b10ef3831590b909e11ebd26401c1a990653c2ac9db5ffa9bafcb148739308ab/teacher.npy` | 0.1 MB | `00dbf38730eaafc3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b26b2db08a9c249836f5858268cf575328131074e86af9f1b9593e15ba4d4c0e/initial.npy` | 0.1 MB | `8d467d6cfcd446b5` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b26b2db08a9c249836f5858268cf575328131074e86af9f1b9593e15ba4d4c0e/output.npy` | 0.1 MB | `df526311df8431d9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b26b2db08a9c249836f5858268cf575328131074e86af9f1b9593e15ba4d4c0e/teacher.npy` | 0.1 MB | `df526311df8431d9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b3e1f6456b96d843b843f1e813df0e8bcc6fd3aba79611c8a376151cad1eec7a/initial.npy` | 0.1 MB | `b51d7dabe20c6448` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b3e1f6456b96d843b843f1e813df0e8bcc6fd3aba79611c8a376151cad1eec7a/output.npy` | 0.1 MB | `daa90464080a029e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b3e1f6456b96d843b843f1e813df0e8bcc6fd3aba79611c8a376151cad1eec7a/teacher.npy` | 0.1 MB | `daa90464080a029e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b5001d452bd0556c41f9621d4042ce69656b21f0bd09e53aa697e91485b368c4/initial.npy` | 0.1 MB | `94fe6903ac8c8246` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b5001d452bd0556c41f9621d4042ce69656b21f0bd09e53aa697e91485b368c4/output.npy` | 0.1 MB | `d4158abcbf259a3e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b5001d452bd0556c41f9621d4042ce69656b21f0bd09e53aa697e91485b368c4/teacher.npy` | 0.1 MB | `d4158abcbf259a3e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b53c6aac93cd6db805dd85c2c1601537a5b9cd02750a7155528bef3728bf0cda/initial.npy` | 0.1 MB | `9524c4a735b62446` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b53c6aac93cd6db805dd85c2c1601537a5b9cd02750a7155528bef3728bf0cda/output.npy` | 0.1 MB | `ff8f50acaffa3c22` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b53c6aac93cd6db805dd85c2c1601537a5b9cd02750a7155528bef3728bf0cda/teacher.npy` | 0.1 MB | `ff8f50acaffa3c22` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b5eb997487302d950182736992f282fc2f2e2c075cce3fd24cfa7626ed2e1fd6/initial.npy` | 0.1 MB | `80bbefddeaf34c9f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b5eb997487302d950182736992f282fc2f2e2c075cce3fd24cfa7626ed2e1fd6/output.npy` | 0.1 MB | `ad8b47fc2780c998` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b5eb997487302d950182736992f282fc2f2e2c075cce3fd24cfa7626ed2e1fd6/teacher.npy` | 0.1 MB | `ad8b47fc2780c998` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7401ebe7efc907984d1f0ed1597ca1236b2ea0f2fa377e3991960c1eda2b831/initial.npy` | 0.1 MB | `9f33f2400e91e1d8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7401ebe7efc907984d1f0ed1597ca1236b2ea0f2fa377e3991960c1eda2b831/output.npy` | 0.1 MB | `3269ee1b6378d20f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7401ebe7efc907984d1f0ed1597ca1236b2ea0f2fa377e3991960c1eda2b831/teacher.npy` | 0.1 MB | `3269ee1b6378d20f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b76d00894aba44e51eebe4abf792f6def7a96019e258d45a2bddb4ba3f4fa259/initial.npy` | 0.1 MB | `fc91711594cee7c0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b76d00894aba44e51eebe4abf792f6def7a96019e258d45a2bddb4ba3f4fa259/output.npy` | 0.1 MB | `d833c307f32c05c7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b76d00894aba44e51eebe4abf792f6def7a96019e258d45a2bddb4ba3f4fa259/teacher.npy` | 0.1 MB | `d833c307f32c05c7` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7d8a5d344c530b6b20631b5f5c832ee74cbb7cc06233d17c4512eba3b596f8c/initial.npy` | 0.1 MB | `d3a912ae6e0f8c80` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7d8a5d344c530b6b20631b5f5c832ee74cbb7cc06233d17c4512eba3b596f8c/output.npy` | 0.1 MB | `7e88698d4088c99a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7d8a5d344c530b6b20631b5f5c832ee74cbb7cc06233d17c4512eba3b596f8c/teacher.npy` | 0.1 MB | `7e88698d4088c99a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7f56784244353d3bfd274b118ed5cecf5b56f544c7e7787644e482bd3bdbfe4/initial.npy` | 0.1 MB | `210acd00fa847256` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7f56784244353d3bfd274b118ed5cecf5b56f544c7e7787644e482bd3bdbfe4/output.npy` | 0.1 MB | `2d8d74fbb30e7cb2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b7f56784244353d3bfd274b118ed5cecf5b56f544c7e7787644e482bd3bdbfe4/teacher.npy` | 0.1 MB | `2d8d74fbb30e7cb2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b915c1c4e9f53c1e2df3ee8dad30ade7cf6177a3240d4074e6df0c0a0104ab54/initial.npy` | 0.1 MB | `d911898a458935ed` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b915c1c4e9f53c1e2df3ee8dad30ade7cf6177a3240d4074e6df0c0a0104ab54/output.npy` | 0.1 MB | `dd20c20d1ddad72f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b915c1c4e9f53c1e2df3ee8dad30ade7cf6177a3240d4074e6df0c0a0104ab54/teacher.npy` | 0.1 MB | `dd20c20d1ddad72f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b98faeada4ca3e925e2cb6660dfa8a15aaf6e494e1735ad554187255a459ad1e/initial.npy` | 0.1 MB | `c811c3df4cde155e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b98faeada4ca3e925e2cb6660dfa8a15aaf6e494e1735ad554187255a459ad1e/output.npy` | 0.1 MB | `73236e3fcc69e0fd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b98faeada4ca3e925e2cb6660dfa8a15aaf6e494e1735ad554187255a459ad1e/teacher.npy` | 0.1 MB | `73236e3fcc69e0fd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b9bc5343ed79e640893051395ac6ac4312a5b3df4bf0ad8a9e270fae05a7d7a9/initial.npy` | 0.1 MB | `9c12a93f48802912` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b9bc5343ed79e640893051395ac6ac4312a5b3df4bf0ad8a9e270fae05a7d7a9/output.npy` | 0.1 MB | `3b80e5104129c203` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/b9bc5343ed79e640893051395ac6ac4312a5b3df4bf0ad8a9e270fae05a7d7a9/teacher.npy` | 0.1 MB | `3b80e5104129c203` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/bb5684a3b511c82488e13d7ad32cea2523e0af06bf435c9ae496c686d357aaae/initial.npy` | 0.1 MB | `e6649e446402d07b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/bb5684a3b511c82488e13d7ad32cea2523e0af06bf435c9ae496c686d357aaae/output.npy` | 0.1 MB | `b1316af31de4db7b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/bb5684a3b511c82488e13d7ad32cea2523e0af06bf435c9ae496c686d357aaae/teacher.npy` | 0.1 MB | `b1316af31de4db7b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/bd5185258144925aa91555d182c3e7aba9f4597f56b81393c0ca4eac43b53fd6/initial.npy` | 0.1 MB | `dd19961c096531f6` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/bd5185258144925aa91555d182c3e7aba9f4597f56b81393c0ca4eac43b53fd6/output.npy` | 0.1 MB | `e8967349d4688dc4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/bd5185258144925aa91555d182c3e7aba9f4597f56b81393c0ca4eac43b53fd6/teacher.npy` | 0.1 MB | `e8967349d4688dc4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/be393d1dcd544e26eaede030f65bd204c5cf5c59533c897eef8dc212382fe0a9/initial.npy` | 0.1 MB | `7f8024ac90126207` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/be393d1dcd544e26eaede030f65bd204c5cf5c59533c897eef8dc212382fe0a9/output.npy` | 0.1 MB | `f63233d4fbc2611b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/be393d1dcd544e26eaede030f65bd204c5cf5c59533c897eef8dc212382fe0a9/teacher.npy` | 0.1 MB | `f63233d4fbc2611b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c4afe7e06a5c1e2e8d7afb0dee485ebe4d0f17f8f5d18ca1f6b35d04002e7b37/initial.npy` | 0.1 MB | `a06c7529e50f0e72` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c4afe7e06a5c1e2e8d7afb0dee485ebe4d0f17f8f5d18ca1f6b35d04002e7b37/output.npy` | 0.1 MB | `387bc664e273e301` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c4afe7e06a5c1e2e8d7afb0dee485ebe4d0f17f8f5d18ca1f6b35d04002e7b37/teacher.npy` | 0.1 MB | `387bc664e273e301` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c85a3be0f6cc296c2298c2d284d7b9670971c0f258abc82cf94ebc8ed48f137d/initial.npy` | 0.1 MB | `8a7b2a74a27b7644` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c85a3be0f6cc296c2298c2d284d7b9670971c0f258abc82cf94ebc8ed48f137d/output.npy` | 0.1 MB | `811bea33fdc0f6d0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c85a3be0f6cc296c2298c2d284d7b9670971c0f258abc82cf94ebc8ed48f137d/teacher.npy` | 0.1 MB | `811bea33fdc0f6d0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c8a3fa27cb07ea0cf03d4fe33b7c9fcb85c571130335a7169aa13da769a6607d/initial.npy` | 0.1 MB | `3c84155ea6c1ddc6` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c8a3fa27cb07ea0cf03d4fe33b7c9fcb85c571130335a7169aa13da769a6607d/output.npy` | 0.1 MB | `c0b807df963a283a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c8a3fa27cb07ea0cf03d4fe33b7c9fcb85c571130335a7169aa13da769a6607d/teacher.npy` | 0.1 MB | `c0b807df963a283a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c9420321f6eeae56e4a182955f4a719032c34f4261d34ef40f6c42ed16545fcc/initial.npy` | 0.1 MB | `1e5cc79445b7fd1e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c9420321f6eeae56e4a182955f4a719032c34f4261d34ef40f6c42ed16545fcc/output.npy` | 0.1 MB | `34d7fa1ce401d451` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/c9420321f6eeae56e4a182955f4a719032c34f4261d34ef40f6c42ed16545fcc/teacher.npy` | 0.1 MB | `34d7fa1ce401d451` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ca5d9ef42f7273e580190ddd79fd9cf0d2890afda4da18732ee23137df3a1d2f/initial.npy` | 0.1 MB | `81777b4c380e65a2` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ca5d9ef42f7273e580190ddd79fd9cf0d2890afda4da18732ee23137df3a1d2f/output.npy` | 0.1 MB | `2fd19f612121d4a9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ca5d9ef42f7273e580190ddd79fd9cf0d2890afda4da18732ee23137df3a1d2f/teacher.npy` | 0.1 MB | `2fd19f612121d4a9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ca91e26fe5225e13e50d5fb682365e36a3af2fd8d1adb4a74d271d8cfe8a47ed/initial.npy` | 0.1 MB | `1cfb3635b0916f61` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ca91e26fe5225e13e50d5fb682365e36a3af2fd8d1adb4a74d271d8cfe8a47ed/output.npy` | 0.1 MB | `758553560be9aaac` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ca91e26fe5225e13e50d5fb682365e36a3af2fd8d1adb4a74d271d8cfe8a47ed/teacher.npy` | 0.1 MB | `758553560be9aaac` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/cb9f20694a5d09d9217a05560981d52fac3aad5aee08af75275108ac2fc8c2bc/initial.npy` | 0.1 MB | `e4b5a3c67ddc9ac8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/cb9f20694a5d09d9217a05560981d52fac3aad5aee08af75275108ac2fc8c2bc/output.npy` | 0.1 MB | `2653797995d48504` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/cb9f20694a5d09d9217a05560981d52fac3aad5aee08af75275108ac2fc8c2bc/teacher.npy` | 0.1 MB | `2653797995d48504` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/cf607749ab99da4ba79b5e1189498c593b6ec97b97ea876a665cd2b0b02aa557/initial.npy` | 0.1 MB | `bbc42366dd762fd3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/cf607749ab99da4ba79b5e1189498c593b6ec97b97ea876a665cd2b0b02aa557/output.npy` | 0.1 MB | `92b34bc7050c5bfe` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/cf607749ab99da4ba79b5e1189498c593b6ec97b97ea876a665cd2b0b02aa557/teacher.npy` | 0.1 MB | `92b34bc7050c5bfe` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d1b5b4f3ed928fc62d67075a6f6dcfd396547bd762ab4058f4e8e4b288597ef7/initial.npy` | 0.1 MB | `f9b8947eb07d9a9e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d1b5b4f3ed928fc62d67075a6f6dcfd396547bd762ab4058f4e8e4b288597ef7/output.npy` | 0.1 MB | `716b8e750e632ff0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d1b5b4f3ed928fc62d67075a6f6dcfd396547bd762ab4058f4e8e4b288597ef7/teacher.npy` | 0.1 MB | `716b8e750e632ff0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d3840e406c9a6f860be345230fe9fe2726dd42322baab4773fa88ec5e6e61ff1/initial.npy` | 0.1 MB | `4c5a286426b090a8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d3840e406c9a6f860be345230fe9fe2726dd42322baab4773fa88ec5e6e61ff1/output.npy` | 0.1 MB | `552572bc7bbbd499` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d3840e406c9a6f860be345230fe9fe2726dd42322baab4773fa88ec5e6e61ff1/teacher.npy` | 0.1 MB | `552572bc7bbbd499` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d50484909c071d9e583c52d7a349b62c79b6b491bd4ea6dae74b99a248e4ffdd/initial.npy` | 0.1 MB | `de790d2795a3121c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d50484909c071d9e583c52d7a349b62c79b6b491bd4ea6dae74b99a248e4ffdd/output.npy` | 0.1 MB | `482a360f6b3c80f1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d50484909c071d9e583c52d7a349b62c79b6b491bd4ea6dae74b99a248e4ffdd/teacher.npy` | 0.1 MB | `482a360f6b3c80f1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d646d3447ba7a4095ec1cac716715fb2b3ec5d1883284bb21c4ea2a091f8ed37/initial.npy` | 0.1 MB | `b37d92ba9802618c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d646d3447ba7a4095ec1cac716715fb2b3ec5d1883284bb21c4ea2a091f8ed37/output.npy` | 0.1 MB | `45624665951aa544` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d646d3447ba7a4095ec1cac716715fb2b3ec5d1883284bb21c4ea2a091f8ed37/teacher.npy` | 0.1 MB | `45624665951aa544` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d6cfdce50941100da1c9f88e4b626a6a4766f84e5df2036ab6ee450004b201cc/initial.npy` | 0.1 MB | `891d15e085a10c62` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d6cfdce50941100da1c9f88e4b626a6a4766f84e5df2036ab6ee450004b201cc/output.npy` | 0.1 MB | `dd22a1ff177ad533` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/d6cfdce50941100da1c9f88e4b626a6a4766f84e5df2036ab6ee450004b201cc/teacher.npy` | 0.1 MB | `dd22a1ff177ad533` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/dcd63ba31ebbe201e75a012e5cc5071ff0d915b5c0a2cd6b2ba03ddf990560ea/initial.npy` | 0.1 MB | `c4206d5b73e27cc4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/dcd63ba31ebbe201e75a012e5cc5071ff0d915b5c0a2cd6b2ba03ddf990560ea/output.npy` | 0.1 MB | `ce8d726ad856da17` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/dcd63ba31ebbe201e75a012e5cc5071ff0d915b5c0a2cd6b2ba03ddf990560ea/teacher.npy` | 0.1 MB | `ce8d726ad856da17` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/dd73250279a0ff5bd3b0dab7fcfbfd28c1914e7b74d8b81cfa5775016b587f94/initial.npy` | 0.1 MB | `3dda720043cc8b5e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/dd73250279a0ff5bd3b0dab7fcfbfd28c1914e7b74d8b81cfa5775016b587f94/output.npy` | 0.1 MB | `64647d3bcb7e718a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/dd73250279a0ff5bd3b0dab7fcfbfd28c1914e7b74d8b81cfa5775016b587f94/teacher.npy` | 0.1 MB | `64647d3bcb7e718a` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/df18cd95fb789fc1e7047c85c8dfe397a4aa195f77bc9208d5129f28bef5f2fb/initial.npy` | 0.1 MB | `0ac2cabd4f3566fc` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/df18cd95fb789fc1e7047c85c8dfe397a4aa195f77bc9208d5129f28bef5f2fb/output.npy` | 0.1 MB | `bdd7f9c23d871a6f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/df18cd95fb789fc1e7047c85c8dfe397a4aa195f77bc9208d5129f28bef5f2fb/teacher.npy` | 0.1 MB | `bdd7f9c23d871a6f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e05b36bce1f0f96e31f07fc90285e5aed927d77221add3b32c1b69dc6227326a/initial.npy` | 0.1 MB | `8fc89d65008e8cd5` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e05b36bce1f0f96e31f07fc90285e5aed927d77221add3b32c1b69dc6227326a/output.npy` | 0.1 MB | `74987169289b663b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e05b36bce1f0f96e31f07fc90285e5aed927d77221add3b32c1b69dc6227326a/teacher.npy` | 0.1 MB | `74987169289b663b` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e1ef4499c358b194d8cd4a0493157df55f831472dded8b8f069eb1b8cb55573b/initial.npy` | 0.1 MB | `2e0630c841b70835` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e1ef4499c358b194d8cd4a0493157df55f831472dded8b8f069eb1b8cb55573b/output.npy` | 0.1 MB | `c2e3d5b2347db6e4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e1ef4499c358b194d8cd4a0493157df55f831472dded8b8f069eb1b8cb55573b/teacher.npy` | 0.1 MB | `c2e3d5b2347db6e4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e3daecfb2b9540be20398f28b247b05f27e50e6164220e4f66f1fe4f9df84ca9/initial.npy` | 0.1 MB | `c991543e859d6e71` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e3daecfb2b9540be20398f28b247b05f27e50e6164220e4f66f1fe4f9df84ca9/output.npy` | 0.1 MB | `c5de269854560a29` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e3daecfb2b9540be20398f28b247b05f27e50e6164220e4f66f1fe4f9df84ca9/teacher.npy` | 0.1 MB | `c5de269854560a29` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e5e177f2dcdf62cbde163e826363a2991c34f7f7b7aa7c48018a576fa7a3f4a2/initial.npy` | 0.1 MB | `008778f98c34c940` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e5e177f2dcdf62cbde163e826363a2991c34f7f7b7aa7c48018a576fa7a3f4a2/output.npy` | 0.1 MB | `406b5bdcb7419b24` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e5e177f2dcdf62cbde163e826363a2991c34f7f7b7aa7c48018a576fa7a3f4a2/teacher.npy` | 0.1 MB | `406b5bdcb7419b24` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e6658e100231fde911f806cdeda52a2a9a1b2f4ee047abd4a42a719dc9dde71c/initial.npy` | 0.1 MB | `18e3544615bb3b1f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e6658e100231fde911f806cdeda52a2a9a1b2f4ee047abd4a42a719dc9dde71c/output.npy` | 0.1 MB | `6188dff10f0b6a91` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e6658e100231fde911f806cdeda52a2a9a1b2f4ee047abd4a42a719dc9dde71c/teacher.npy` | 0.1 MB | `6188dff10f0b6a91` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e6cfab4c5488631210745044d26da51c57cf44a626224fb75b22426dbaec6903/initial.npy` | 0.1 MB | `c43ddb8f0c7b9898` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e6cfab4c5488631210745044d26da51c57cf44a626224fb75b22426dbaec6903/output.npy` | 0.1 MB | `fd97a66c3393c844` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e6cfab4c5488631210745044d26da51c57cf44a626224fb75b22426dbaec6903/teacher.npy` | 0.1 MB | `fd97a66c3393c844` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e7e2425abe3c72671c30e42743ecef9384c343db804a8b3f6b3364e5fbeb050f/initial.npy` | 0.1 MB | `e9473c2ed7cc6c46` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e7e2425abe3c72671c30e42743ecef9384c343db804a8b3f6b3364e5fbeb050f/output.npy` | 0.1 MB | `f99dba9b006c6922` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e7e2425abe3c72671c30e42743ecef9384c343db804a8b3f6b3364e5fbeb050f/teacher.npy` | 0.1 MB | `f99dba9b006c6922` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e94c611767dbb420f971e956ed97cc62500cd16a1c45cf3dc82e40976a00d169/initial.npy` | 0.1 MB | `8771b60b053865b6` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e94c611767dbb420f971e956ed97cc62500cd16a1c45cf3dc82e40976a00d169/output.npy` | 0.1 MB | `5d18532e64da243c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e94c611767dbb420f971e956ed97cc62500cd16a1c45cf3dc82e40976a00d169/teacher.npy` | 0.1 MB | `5d18532e64da243c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e9f22d529fb1716c7b2a6cf32b7a7e25c287dc254982c8079600882285543757/initial.npy` | 0.1 MB | `019a6547a6eb0880` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e9f22d529fb1716c7b2a6cf32b7a7e25c287dc254982c8079600882285543757/output.npy` | 0.1 MB | `df056cd5b6c9ff12` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/e9f22d529fb1716c7b2a6cf32b7a7e25c287dc254982c8079600882285543757/teacher.npy` | 0.1 MB | `df056cd5b6c9ff12` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ebe2161a6b5e48205f11ea1aa16a3b30294f07d0b5c8fd762c5e12ad97327dae/initial.npy` | 0.1 MB | `25a1cdac4f526a49` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ebe2161a6b5e48205f11ea1aa16a3b30294f07d0b5c8fd762c5e12ad97327dae/output.npy` | 0.1 MB | `54e8baa0e009e430` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ebe2161a6b5e48205f11ea1aa16a3b30294f07d0b5c8fd762c5e12ad97327dae/teacher.npy` | 0.1 MB | `54e8baa0e009e430` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/eca7a040057972a8a5d417af674d9594504f6db12b172aabc61be38c40d48dab/initial.npy` | 0.1 MB | `428aa88a5bf7f3c0` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/eca7a040057972a8a5d417af674d9594504f6db12b172aabc61be38c40d48dab/output.npy` | 0.1 MB | `a1b90ded5b2a840c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/eca7a040057972a8a5d417af674d9594504f6db12b172aabc61be38c40d48dab/teacher.npy` | 0.1 MB | `a1b90ded5b2a840c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ecce1ba616e445f8f6878f7eef56fb0ae0c701df3e4275f96361e062c25a8ed5/initial.npy` | 0.1 MB | `bd7c61b3afe3dd50` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ecce1ba616e445f8f6878f7eef56fb0ae0c701df3e4275f96361e062c25a8ed5/output.npy` | 0.1 MB | `dec120b2bb87125f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ecce1ba616e445f8f6878f7eef56fb0ae0c701df3e4275f96361e062c25a8ed5/teacher.npy` | 0.1 MB | `dec120b2bb87125f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ed2aeac03c3a530d7ccc2fd3a37c416b828b60d65793f592b4f672aecd2c9781/initial.npy` | 0.1 MB | `c8596a8852530f02` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ed2aeac03c3a530d7ccc2fd3a37c416b828b60d65793f592b4f672aecd2c9781/output.npy` | 0.1 MB | `d63530646fa525bd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ed2aeac03c3a530d7ccc2fd3a37c416b828b60d65793f592b4f672aecd2c9781/teacher.npy` | 0.1 MB | `d63530646fa525bd` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/eec11b98ae0296c369ea3abe628f206350e6695466f55a4e2b9a5a9db63a86cb/initial.npy` | 0.1 MB | `611d8875392ba422` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/eec11b98ae0296c369ea3abe628f206350e6695466f55a4e2b9a5a9db63a86cb/output.npy` | 0.1 MB | `99ee7235cdac5ae8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/eec11b98ae0296c369ea3abe628f206350e6695466f55a4e2b9a5a9db63a86cb/teacher.npy` | 0.1 MB | `99ee7235cdac5ae8` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f0ed2f638a1ee9ba651c869a8926d6c6082348b0bc04be557db3d4b75409a2d5/initial.npy` | 0.1 MB | `17c95087da462cbb` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f0ed2f638a1ee9ba651c869a8926d6c6082348b0bc04be557db3d4b75409a2d5/output.npy` | 0.1 MB | `08f00b1f22b12a12` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f0ed2f638a1ee9ba651c869a8926d6c6082348b0bc04be557db3d4b75409a2d5/teacher.npy` | 0.1 MB | `08f00b1f22b12a12` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f16fa2efe6b29912c787516725b9ff37a8c1e295e06e90e49ffd1e5ba84b9b19/initial.npy` | 0.1 MB | `c05f9db8eefa234e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f16fa2efe6b29912c787516725b9ff37a8c1e295e06e90e49ffd1e5ba84b9b19/output.npy` | 0.1 MB | `7ee7f20d7bc32f9c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f16fa2efe6b29912c787516725b9ff37a8c1e295e06e90e49ffd1e5ba84b9b19/teacher.npy` | 0.1 MB | `7ee7f20d7bc32f9c` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f22e390e8c00581585cd338c779965f61e5794d1fc63cd1530257d9972b80b2e/initial.npy` | 0.1 MB | `c86ba972dc2636db` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f22e390e8c00581585cd338c779965f61e5794d1fc63cd1530257d9972b80b2e/output.npy` | 0.1 MB | `f26c1810945b99df` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f22e390e8c00581585cd338c779965f61e5794d1fc63cd1530257d9972b80b2e/teacher.npy` | 0.1 MB | `f26c1810945b99df` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f8710475c746164f38156d9405041ba9c29978d1793d5e8acccc9ee52100a8ee/initial.npy` | 0.1 MB | `47b10a10e7c9c215` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f8710475c746164f38156d9405041ba9c29978d1793d5e8acccc9ee52100a8ee/output.npy` | 0.1 MB | `117f2f46f2ef3500` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f8710475c746164f38156d9405041ba9c29978d1793d5e8acccc9ee52100a8ee/teacher.npy` | 0.1 MB | `117f2f46f2ef3500` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f8f52d567dacdb078faa292d00d64abaf1afcfc37a0c6e1d7e6872d165297aa4/initial.npy` | 0.1 MB | `0e390d8241be7595` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f8f52d567dacdb078faa292d00d64abaf1afcfc37a0c6e1d7e6872d165297aa4/output.npy` | 0.1 MB | `f478551ebc0de290` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/f8f52d567dacdb078faa292d00d64abaf1afcfc37a0c6e1d7e6872d165297aa4/teacher.npy` | 0.1 MB | `f478551ebc0de290` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fbd379449779e9c9020bbb6ddb3260070c0abdd47e89e14b880d3213fd776e58/initial.npy` | 0.1 MB | `8426630b9d5ef8ba` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fbd379449779e9c9020bbb6ddb3260070c0abdd47e89e14b880d3213fd776e58/output.npy` | 0.1 MB | `662e2534e2ac6c40` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fbd379449779e9c9020bbb6ddb3260070c0abdd47e89e14b880d3213fd776e58/teacher.npy` | 0.1 MB | `662e2534e2ac6c40` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fbe0c6759f7010b42d6078fff80c7f34a996f05d967f5b9fbd490b74977c3cb7/initial.npy` | 0.1 MB | `e2455c7a91a47946` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fbe0c6759f7010b42d6078fff80c7f34a996f05d967f5b9fbd490b74977c3cb7/output.npy` | 0.1 MB | `8c52734521fcd554` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fbe0c6759f7010b42d6078fff80c7f34a996f05d967f5b9fbd490b74977c3cb7/teacher.npy` | 0.1 MB | `8c52734521fcd554` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fdca85bfd2e50482dca2edf7c9d5551959e0c683830df3d9eb08ee926bb63f0d/initial.npy` | 0.1 MB | `92b69f9eba002c0e` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fdca85bfd2e50482dca2edf7c9d5551959e0c683830df3d9eb08ee926bb63f0d/output.npy` | 0.1 MB | `d20f6f9abab102a1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fdca85bfd2e50482dca2edf7c9d5551959e0c683830df3d9eb08ee926bb63f0d/teacher.npy` | 0.1 MB | `d20f6f9abab102a1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fe832c2d66587d9607017008f42b9498495372dc466d07b9079a2d93c5aaee6e/initial.npy` | 0.1 MB | `f62422cf5d429192` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fe832c2d66587d9607017008f42b9498495372dc466d07b9079a2d93c5aaee6e/output.npy` | 0.1 MB | `62f1864671047fb9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fe832c2d66587d9607017008f42b9498495372dc466d07b9079a2d93c5aaee6e/teacher.npy` | 0.1 MB | `62f1864671047fb9` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fe9b18851fb02fc121e90c27f0272ad36dd31971f1a915485c65ae7ba7edb3a6/initial.npy` | 0.1 MB | `b9c2880b728969e4` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fe9b18851fb02fc121e90c27f0272ad36dd31971f1a915485c65ae7ba7edb3a6/output.npy` | 0.1 MB | `f2a6e708adde592f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/fe9b18851fb02fc121e90c27f0272ad36dd31971f1a915485c65ae7ba7edb3a6/teacher.npy` | 0.1 MB | `f2a6e708adde592f` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ff27e0f3e9a21c78e871bdfe9fa5420e89518b2ab8243eb68ce81c0378533145/initial.npy` | 0.1 MB | `5da6e0c3530195e1` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ff27e0f3e9a21c78e871bdfe9fa5420e89518b2ab8243eb68ce81c0378533145/output.npy` | 0.1 MB | `c6b765f0ee3903e3` | weights/archive |
| `artifacts/teacher_test_180_v1/pairs/ff27e0f3e9a21c78e871bdfe9fa5420e89518b2ab8243eb68ce81c0378533145/teacher.npy` | 0.1 MB | `c6b765f0ee3903e3` | weights/archive |
| `data/external/T2I-CompBench/diffusers.zip` | 17.5 MB | `bbe42bef5e423fe4` | gitignored |
| `data/external/T2I-CompBench/paper/T2I-CompBench++.pdf` | 22.2 MB | `95a76528ae8b2aea` | gitignored |
| `data/external/blip/model_base_vqa_capfilt_large.pth` | 1,446.2 MB | `7a7d546209f1ccfa` | gitignored |
| `data/raw/reno-staging/environment/hpsv2-1.2.0-py3-none-any.whl` | 7.7 MB | `3ee638b06847bef2` | gitignored |
| `data/raw/reno-staging/hps/HPS_v2.1_compressed.pt` | 1,972.5 MB | `c57a38fb4a2f7e7c` | gitignored |
| `data/raw/reno-staging/image_reward/ImageReward.pt` | 1,786.9 MB | `d71dc8d4912bc633` | gitignored |
| `data/raw/reno-staging/laion_clip/model.safetensors` | 3,944.6 MB | `` | gitignored |
| `data/raw/reno-staging/laion_clip/open_clip_pytorch_model.bin` | 3,944.7 MB | `` | gitignored |
| `data/raw/reno-staging/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/blobs/9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4.incomplete` | 670.4 MB | `1dd2fdc51774903a` | gitignored |
| `data/raw/reno-staging/pickscore/model.safetensors` | 3,944.6 MB | `` | gitignored |
| `data/raw/reno-staging/reno/assets/examples.png` | 5.9 MB | `9fe36f287e49b2c7` | gitignored |
| `data/raw/reno-staging/sd_turbo/text_encoder/model.fp16.safetensors` | 680.8 MB | `bc1827c465450322` | gitignored |
| `data/raw/reno-staging/sd_turbo/unet/diffusion_pytorch_model.fp16.safetensors` | 1,731.9 MB | `40ec400881e27d13` | gitignored |
| `data/raw/reno-staging/sd_turbo/vae/diffusion_pytorch_model.fp16.safetensors` | 167.3 MB | `3e4c08995484ee61` | gitignored |
| `reports/templates/layout-variants/archive-pdfs/variant-1-balanced.pdf` | 86.4 MB | `ab7caa3121f8c6ea` | gitignored |
| `reports/templates/layout-variants/archive-pdfs/variant-3-spacious.pdf` | 86.2 MB | `b067e7ba993d8bce` | gitignored |
| `reports/templates/layout-variants/archive-pdfs/variant-4-editorial.pdf` | 86.2 MB | `f6abf98070e44c0a` | gitignored |
| `reports/templates/layout-variants/archive-pdfs/variant-5-annotated.pdf` | 86.5 MB | `9a0e32b76c7ae8a4` | gitignored |
| `research/literature/papers/2404.04650.pdf` | 8.0 MB | `6de8cbc3d8adb7de` | gitignored |
| `research/literature/papers/2406.04312.pdf` | 17.7 MB | `dfe2912dfaba37b7` | gitignored |
| `research/literature/papers/2508.09968.pdf` | 11.6 MB | `b14d6875a1511455` | gitignored |
| `research/literature/papers/a-star-arxiv-2306.14544.pdf` | 25.2 MB | `acba1c10649fc31c` | gitignored |
| `research/literature/papers/adaptive-computation-time-arxiv-1603.08983.pdf` | 6.6 MB | `34e793f2e1908c51` | gitignored |
| `research/literature/papers/adaptive-diffusion-arxiv-2410.09873v1.pdf` | 9.5 MB | `31a4d1f4c3aeebaa` | gitignored |
| `research/literature/papers/attend-and-excite-arxiv-2301.13826.pdf` | 38.6 MB | `c86e3c6d0878d39a` | gitignored |
| `research/literature/papers/attention-refocusing-arxiv-2306.05427.pdf` | 26.8 MB | `2f6842193032bd96` | gitignored |
| `research/literature/papers/bounded-attention-arxiv-2403.16990.pdf` | 37.0 MB | `a1af77054aabec1d` | gitignored |
| `research/literature/papers/carinox-arxiv-2509.17458v4.pdf` | 20.8 MB | `6da29d3881794c92` | gitignored |
| `research/literature/papers/cno-arxiv-2510.03813v3.pdf` | 34.8 MB | `59a4cbf4ff8c245a` | gitignored |
| `research/literature/papers/collapse-recovery-arxiv-2601.00090v2.pdf` | 35.4 MB | `c9ee1f2793d5963f` | gitignored |
| `research/literature/papers/confidence-aware-reward-arxiv-2404.01863.pdf` | 13.4 MB | `3150dd12cdfe6bc2` | gitignored |
| `research/literature/papers/conform-arxiv-2312.06059.pdf` | 45.8 MB | `45106709644b6a96` | gitignored |
| `research/literature/papers/consistency-models-icml-2023.pdf` | 9.8 MB | `8f65127c770a8e89` | gitignored |
| `research/literature/papers/ddim-arxiv-2010.02502.pdf` | 10.9 MB | `07cb8796d7c100bf` | gitignored |
| `research/literature/papers/ddpm-arxiv-2006.11239.pdf` | 10.3 MB | `aee5e07a802e8dfd` | gitignored |
| `research/literature/papers/dflow-arxiv-2402.14017v2.pdf` | 9.8 MB | `84dab15a11378266` | gitignored |
| `research/literature/papers/diffusehigh-arxiv-2406.18459.pdf` | 19.7 MB | `5b5978619a6f21ca` | gitignored |
| `research/literature/papers/divide-and-bind-arxiv-2307.10864.pdf` | 30.7 MB | `93b376335ec91797` | gitignored |
| `research/literature/papers/dno-arxiv-2405.18881.pdf` | 16.4 MB | `f2b44997117a1637` | gitignored |
| `research/literature/papers/dno-arxiv-2405.18881v3.pdf` | 16.4 MB | `f2b44997117a1637` | gitignored |
| `research/literature/papers/doodl-arxiv-2303.13703v2.pdf` | 8.3 MB | `119f28d191707586` | gitignored |
| `research/literature/papers/dreamsim-arxiv-2306.09344v3.pdf` | 41.7 MB | `9d609c8c3430421e` | gitignored |
| `research/literature/papers/early-exit-diffusion-arxiv-2408.05927v1.pdf` | 10.3 MB | `7c1eb36bd01bf042` | gitignored |
| `research/literature/papers/ediff-i-arxiv-2211.01324v5.pdf` | 20.0 MB | `748c54992b1265e6` | gitignored |
| `research/literature/papers/fdm-arxiv-2210.04955.pdf` | 31.9 MB | `14a7cd974ca903e4` | gitignored |
| `research/literature/papers/fid-arxiv-1706.08500.pdf` | 6.3 MB | `4abcb2e018d07ae5` | gitignored |
| `research/literature/papers/film-arxiv-1709.07871.pdf` | 6.4 MB | `765acea6f2a78b1d` | gitignored |
| `research/literature/papers/find-arxiv-2407.19453v1.pdf` | 16.1 MB | `9aa374f17b5ba193` | gitignored |
| `research/literature/papers/flexiedit-arxiv-2407.17850.pdf` | 14.1 MB | `00069efcdfc7917c` | gitignored |
| `research/literature/papers/fourier-space-diffusion-arxiv-2505.11278.pdf` | 35.1 MB | `5d4c54e69e214b46` | gitignored |
| `research/literature/papers/fouriscale-arxiv-2403.12963.pdf` | 34.5 MB | `05bc8b1ff8eada33` | gitignored |
| `research/literature/papers/freediff-arxiv-2404.11895v2.pdf` | 38.7 MB | `0b82ff2633024300` | gitignored |
| `research/literature/papers/freeinit-arxiv-2312.07537.pdf` | 23.2 MB | `50d192a8bb2c4bc7` | gitignored |
| `research/literature/papers/freeinit-arxiv-2312.07537v2.pdf` | 23.2 MB | `50d192a8bb2c4bc7` | gitignored |
| `research/literature/papers/freeu-arxiv-2309.11497v2.pdf` | 14.0 MB | `4a6362303b3d5249` | gitignored |
| `research/literature/papers/freq-noise-control-arxiv-2502.10236v2.pdf` | 7.3 MB | `f3d66064a319bd90` | gitignored |
| `research/literature/papers/fresca-arxiv-2504.02154.pdf` | 37.4 MB | `300f54d9c411b7a4` | gitignored |
| `research/literature/papers/fresca-arxiv-2504.02154v3.pdf` | 37.4 MB | `300f54d9c411b7a4` | gitignored |
| `research/literature/papers/gaussianized-stylegan-arxiv-2009.06529.pdf` | 15.6 MB | `b4c2ac7ba2806abc` | gitignored |
| `research/literature/papers/golden-noise-arxiv-2411.09502.pdf` | 52.4 MB | `e005f2648779531f` | gitignored |
| `research/literature/papers/golden-noise-arxiv-2411.09502v5.pdf` | 52.4 MB | `e005f2648779531f` | gitignored |
| `research/literature/papers/improved-ddpm-arxiv-2102.09672.pdf` | 12.4 MB | `1f041c12d72020bb` | gitignored |
| `research/literature/papers/initno-arxiv-2404.04650.pdf` | 8.0 MB | `6de8cbc3d8adb7de` | gitignored |
| `research/literature/papers/initno-arxiv-2404.04650v1.pdf` | 8.0 MB | `6de8cbc3d8adb7de` | gitignored |
| `research/literature/papers/leno-arxiv-2611.06255v1.pdf` | 7.7 MB | `68024bb41b027ee9` | gitignored |
| `research/literature/papers/lens-arxiv-2605.07253.pdf` | 11.8 MB | `1475c890ed068203` | gitignored |
| `research/literature/papers/lpips-arxiv-1801.03924v2.pdf` | 5.5 MB | `c43575003d837577` | gitignored |
| `research/literature/papers/matryoshka-diffusion-arxiv-2310.15111.pdf` | 35.1 MB | `aa10c15ada656cbb` | gitignored |
| `research/literature/papers/noise-diffusion-arxiv-2411.16503v2.pdf` | 11.2 MB | `137648c79d0a6279` | gitignored |
| `research/literature/papers/noise-hypernetworks-arxiv-2508.09968.pdf` | 11.6 MB | `b14d6875a1511455` | gitignored |
| `research/literature/papers/noise-projection-arxiv-2510.14526.pdf` | 7.3 MB | `75fa28ba8305243d` | gitignored |
| `research/literature/papers/noise-projection-arxiv-2510.14526v1.pdf` | 7.3 MB | `75fa28ba8305243d` | gitignored |
| `research/literature/papers/noise-refine-arxiv-2412.03895v1.pdf` | 41.9 MB | `5a189ee1e19b51fe` | gitignored |
| `research/literature/papers/noisear-arxiv-2506.01337v1.pdf` | 10.4 MB | `13b1bcbb9df4afb2` | gitignored |
| `research/literature/papers/noisediffusion-arxiv-2411.16503v2.pdf` | 11.2 MB | `137648c79d0a6279` | gitignored |
| `research/literature/papers/norm-guided-arxiv-2306.08687v3.pdf` | 21.5 MB | `f7e004af09072964` | gitignored |
| `research/literature/papers/object-attribute-binding-arxiv-2404.13766.pdf` | 14.7 MB | `18959d9aaaee6ba1` | gitignored |
| `research/literature/papers/perceptual-loss-arxiv-1603.08155.pdf` | 10.3 MB | `6211443c2f4c9288` | gitignored |
| `research/literature/papers/pick-a-pic-arxiv-2305.01569.pdf` | 6.8 MB | `d3b94d9e48a7a02e` | gitignored |
| `research/literature/papers/ppr-arxiv-2601.21033v2.pdf` | 9.2 MB | `7f3cce9b05b5c184` | gitignored |
| `research/literature/papers/predicated-diffusion-arxiv-2311.16117.pdf` | 27.4 MB | `02a519443f4fcfc1` | gitignored |
| `research/literature/papers/rare-concepts-arxiv-2304.14530v3.pdf` | 24.5 MB | `9cf0a6c8fef6f10b` | gitignored |
| `research/literature/papers/reno-arxiv-2406.04312v2.pdf` | 17.7 MB | `dfe2912dfaba37b7` | gitignored |
| `research/literature/papers/reward-diversity-aig-arxiv-2409.06493v1.pdf` | 26.4 MB | `95fdb24fcadaa0ae` | gitignored |
| `research/literature/papers/scalecrafter-arxiv-2310.07702.pdf` | 49.4 MB | `18c9ca62e34b8a85` | gitignored |
| `research/literature/papers/seed-shaping-arxiv-2511.07756v6.pdf` | 35.1 MB | `a410f6d0fefb3bb9` | gitignored |
| `research/literature/papers/silent-assistant-arxiv-2412.05101v3.pdf` | 18.1 MB | `a5f36331b6650258` | gitignored |
| `research/literature/papers/structured-diffusion-arxiv-2212.05032.pdf` | 8.5 MB | `2204a93d53fc62a9` | gitignored |
| `research/literature/papers/syngen-arxiv-2306.08877.pdf` | 14.9 MB | `82295c391085e78a` | gitignored |
| `research/literature/papers/t2i-compbench-arxiv-2307.06350v1.pdf` | 9.7 MB | `a62591647bbbf262` | gitignored |
| `research/literature/papers/t2i-compbench-plus-plus-arxiv-2307.06350v3.pdf` | 18.5 MB | `07f67f7875125429` | gitignored |
| `research/literature/papers/tokencompose-arxiv-2312.03626.pdf` | 29.1 MB | `5bfff2a177ee9fee` | gitignored |
| `research/literature/papers/trust-sampling-arxiv-2411.10932v1.pdf` | 45.2 MB | `59b82a4fb372a655` | gitignored |
| `research/literature/papers/tsam-arxiv-2411.15236.pdf` | 9.1 MB | `34eb7771cc6dcb47` | gitignored |
| `research/literature/papers/vendi-arxiv-2210.02410v2.pdf` | 8.8 MB | `6882e9fd9c43326b` | gitignored |
| `research/literature/papers/wavediff-arxiv-2211.16152.pdf` | 15.6 MB | `2e34b9995a56cac0` | gitignored |
| `research/literature/papers/zeno-arxiv-2605.11347v3.pdf` | 11.9 MB | `9daf41503edc411c` | gitignored |
| `teacher-expscale-shard-0-of-2.zip` | 306.9 MB | `44cd88f7e6e2c1ef` | gitignored |
| `teacher-fresh5-shard-1-of-2.zip` | 7.6 MB | `5dad9b1a789ad214` | gitignored |

## Kaggle outputs not committed

| Path | Size | Location |
|---|---:|---|
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_02/images/00_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_02/images/00_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_01_c3_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_01_c3_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/01_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/01_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/04_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/04_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_02_c3_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_02_c3_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_01_c1_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_01_c1_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_00_c2_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_00_c2_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/03_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/03_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/06_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/06_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_02_c1_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_02_c1_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/05_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/05_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_02_c2_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_02_c2_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_01_c2_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_01_c2_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_00_c1_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_00_c1_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/00_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/00_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_00_c3_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/ms_00_c3_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/02_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/images/02_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_01_c3_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_01_c3_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/01_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/01_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/04_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/04_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_02_c3_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_02_c3_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_01_c1_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_01_c1_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_00_c2_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_00_c2_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/03_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/03_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/06_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/06_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_02_c1_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_02_c1_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/05_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/05_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_02_c2_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_02_c2_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_01_c2_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_01_c2_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_00_c1_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_00_c1_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/00_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/00_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_00_c3_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/ms_00_c3_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |
| `results/kaggle/cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/02_latents.pt` | 0.10 MB | Ali Mac: ~/Documents/RIML_kaggle_outputs/cyrusgreatpowerful__riml-clear-feat-longrun-10h-v2/clear_feat_longrun/round_01/images/02_latents.pt; Kaggle: cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2 (kernel output) |

## Sample PNGs dropped from the snapshot (kept on the Mac)

1065 files, 513.8 MB. Two smallest PNGs per `artifacts/reports/<campaign>/` were kept in git as examples.

| Path | Size |
|---|---:|
| `artifacts/reports/blip_decomp_rerank_bracelet_n32_2026-12-02/samples/compare_grid.png` | 1,382 KB |
| `artifacts/reports/blip_decomp_rerank_cricket_n32_2026-12-02/samples/compare_grid.png` | 1,377 KB |
| `artifacts/reports/blip_decomp_rerank_jar_n32_2026-12-02/samples/compare_grid.png` | 1,186 KB |
| `artifacts/reports/blip_decomp_rerank_volcano_n32_2026-12-02/samples/compare_grid.png` | 1,104 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/blip_rerank_best.png` | 474 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/clip_nounmin_best.png` | 442 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/clip_nounprod_best.png` | 442 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/compare_grid.png` | 1,375 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k01.png` | 442 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k02.png` | 437 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k03.png` | 420 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k04.png` | 448 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k05.png` | 457 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k06.png` | 456 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k07.png` | 480 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k08.png` | 405 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k09.png` | 451 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k10.png` | 433 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k11.png` | 447 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k12.png` | 474 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k13.png` | 421 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k14.png` | 434 KB |
| `artifacts/reports/blip_rerank_bear_book_2026-12-02/samples/k15.png` | 456 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/blip_rerank_best.png` | 474 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/clip_nounmin_best.png` | 417 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/clip_nounprod_best.png` | 442 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/compare_grid.png` | 1,776 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k00.png` | 397 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k01.png` | 442 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k02.png` | 437 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k03.png` | 420 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k04.png` | 448 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k05.png` | 457 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k06.png` | 456 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k07.png` | 480 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k08.png` | 405 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k09.png` | 451 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k10.png` | 433 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k11.png` | 447 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k12.png` | 474 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k13.png` | 421 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k14.png` | 434 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k15.png` | 456 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k16.png` | 444 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k17.png` | 448 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k18.png` | 443 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k19.png` | 401 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k20.png` | 452 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k21.png` | 436 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k22.png` | 443 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k23.png` | 425 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k24.png` | 445 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k25.png` | 407 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k26.png` | 422 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k27.png` | 475 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k28.png` | 435 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k29.png` | 436 KB |
| `artifacts/reports/blip_rerank_bear_book_n32_2026-12-02/samples/k31.png` | 417 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/blip_rerank_best.png` | 429 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/clip_nounprod_best.png` | 388 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/compare_grid.png` | 1,294 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/identity_best.png` | 424 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k00.png` | 424 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k01.png` | 488 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k02.png` | 442 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k03.png` | 453 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k04.png` | 454 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k05.png` | 444 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k06.png` | 442 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k07.png` | 470 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k08.png` | 445 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k09.png` | 435 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k10.png` | 413 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k11.png` | 490 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k12.png` | 474 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k13.png` | 501 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k14.png` | 481 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k15.png` | 448 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k16.png` | 481 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k17.png` | 388 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k18.png` | 469 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k19.png` | 462 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k20.png` | 456 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k21.png` | 458 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k22.png` | 423 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k23.png` | 447 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k24.png` | 429 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k25.png` | 432 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k26.png` | 424 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k27.png` | 453 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k28.png` | 499 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k29.png` | 472 KB |
| `artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/k31.png` | 471 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/blip_rerank_best.png` | 430 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/clip_nounmin_best.png` | 437 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/clip_nounprod_best.png` | 430 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/compare_grid.png` | 1,315 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/identity_best.png` | 403 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k00.png` | 403 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k01.png` | 430 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k02.png` | 438 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k03.png` | 412 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k04.png` | 423 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k05.png` | 386 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k06.png` | 403 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k07.png` | 417 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k08.png` | 400 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k09.png` | 416 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k10.png` | 429 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k11.png` | 437 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k12.png` | 429 KB |
| `artifacts/reports/blip_rerank_book_vase_2026-12-02/samples/k13.png` | 417 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/blip_rerank_best.png` | 425 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/clip_nounmin_best.png` | 437 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/clip_nounprod_best.png` | 430 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/compare_grid.png` | 1,714 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/identity_best.png` | 403 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k00.png` | 403 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k01.png` | 430 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k02.png` | 438 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k03.png` | 412 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k04.png` | 423 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k05.png` | 386 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k06.png` | 403 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k07.png` | 417 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k08.png` | 400 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k09.png` | 416 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k10.png` | 429 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k11.png` | 437 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k12.png` | 429 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k13.png` | 417 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k16.png` | 402 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k17.png` | 415 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k18.png` | 420 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k19.png` | 443 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k20.png` | 425 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k21.png` | 397 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k22.png` | 390 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k23.png` | 423 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k24.png` | 388 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k25.png` | 418 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k26.png` | 432 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k27.png` | 447 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k28.png` | 405 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k29.png` | 415 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k30.png` | 432 KB |
| `artifacts/reports/blip_rerank_book_vase_n32_2026-12-02/samples/k31.png` | 422 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/blip_rerank_best.png` | 476 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/clip_nounmin_best.png` | 418 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/clip_nounprod_best.png` | 418 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/compare_grid.png` | 1,348 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k01.png` | 491 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k02.png` | 467 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k03.png` | 441 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k04.png` | 418 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k05.png` | 440 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k06.png` | 403 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k07.png` | 455 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k08.png` | 409 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k09.png` | 487 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k10.png` | 470 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k11.png` | 456 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k12.png` | 476 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k13.png` | 418 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k14.png` | 444 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_2026-12-02/samples/k15.png` | 416 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/blip_rerank_best.png` | 493 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/clip_nounmin_best.png` | 446 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/clip_nounprod_best.png` | 418 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/compare_grid.png` | 1,791 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k01.png` | 491 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k02.png` | 467 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k03.png` | 441 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k04.png` | 418 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k05.png` | 440 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k06.png` | 403 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k07.png` | 455 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k08.png` | 409 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k09.png` | 487 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k10.png` | 470 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k11.png` | 456 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k12.png` | 476 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k13.png` | 418 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k14.png` | 444 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k15.png` | 416 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k16.png` | 493 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k17.png` | 494 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k18.png` | 436 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k19.png` | 438 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k20.png` | 405 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k21.png` | 450 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k22.png` | 479 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k23.png` | 409 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k24.png` | 489 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k25.png` | 417 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k26.png` | 433 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k27.png` | 446 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k28.png` | 426 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k29.png` | 454 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k30.png` | 401 KB |
| `artifacts/reports/blip_rerank_bracelet_jacket_n32_2026-12-02/samples/k31.png` | 449 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/blip_rerank_best.png` | 390 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/clip_nounmin_best.png` | 441 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/compare_grid.png` | 1,595 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/identity_best.png` | 378 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k00.png` | 378 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k01.png` | 390 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k02.png` | 406 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k03.png` | 388 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k04.png` | 387 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k05.png` | 441 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k06.png` | 367 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k07.png` | 377 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k08.png` | 402 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k09.png` | 426 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k10.png` | 377 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k11.png` | 382 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k12.png` | 383 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k13.png` | 443 KB |
| `artifacts/reports/blip_rerank_container_jar_2026-12-02/samples/k14.png` | 360 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/clarity_best.png` | 394 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/compare_grid.png` | 450 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/identity_best.png` | 406 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k00.png` | 406 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k01.png` | 394 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k02.png` | 392 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k03.png` | 434 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k04.png` | 398 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k05.png` | 432 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k06.png` | 426 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k07.png` | 428 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k08.png` | 428 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k09.png` | 406 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k10.png` | 373 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k12.png` | 420 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k13.png` | 417 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k14.png` | 371 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k15.png` | 420 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k16.png` | 382 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k17.png` | 442 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k18.png` | 414 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k19.png` | 366 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k21.png` | 373 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k22.png` | 424 KB |
| `artifacts/reports/blip_rerank_container_jar_augprompt_n24_2026-12-02/samples/k23.png` | 401 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/blip_rerank_best.png` | 403 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/clip_nounmin_best.png` | 441 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/clip_nounprod_best.png` | 360 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/compare_grid.png` | 1,612 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/identity_best.png` | 378 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k00.png` | 378 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k01.png` | 390 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k02.png` | 406 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k03.png` | 388 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k04.png` | 387 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k05.png` | 441 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k06.png` | 367 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k07.png` | 377 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k08.png` | 402 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k09.png` | 426 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k10.png` | 377 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k11.png` | 382 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k12.png` | 383 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k13.png` | 443 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k14.png` | 360 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k16.png` | 403 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k17.png` | 358 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k19.png` | 374 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k20.png` | 368 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k21.png` | 379 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k22.png` | 394 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k23.png` | 442 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k24.png` | 413 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k25.png` | 365 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k26.png` | 419 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k27.png` | 378 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k28.png` | 407 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k29.png` | 398 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k30.png` | 360 KB |
| `artifacts/reports/blip_rerank_container_jar_n32_2026-12-02/samples/k31.png` | 398 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/clarity_best.png` | 462 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/compare_grid.png` | 571 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/identity_best.png` | 537 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k00.png` | 537 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k01.png` | 506 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k02.png` | 462 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k04.png` | 458 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k05.png` | 542 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k06.png` | 477 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k07.png` | 523 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k08.png` | 477 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k09.png` | 511 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k10.png` | 441 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k11.png` | 484 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k12.png` | 473 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k13.png` | 465 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k14.png` | 508 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k15.png` | 484 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k16.png` | 499 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k17.png` | 536 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k18.png` | 505 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k20.png` | 499 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k21.png` | 480 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k22.png` | 476 KB |
| `artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02/samples/k23.png` | 470 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/blip_rerank_best.png` | 456 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/clip_nounmin_best.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/clip_nounprod_best.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/compare_grid.png` | 1,388 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/identity_best.png` | 441 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k00.png` | 441 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k01.png` | 498 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k02.png` | 485 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k03.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k04.png` | 450 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k05.png` | 495 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k06.png` | 456 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k07.png` | 465 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k08.png` | 498 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k09.png` | 486 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k11.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k12.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k13.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_2026-12-02/samples/k14.png` | 513 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/blip_rerank_best.png` | 465 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/clip_nounmin_best.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/clip_nounprod_best.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/compare_grid.png` | 1,809 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/identity_best.png` | 441 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k00.png` | 441 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k01.png` | 498 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k02.png` | 485 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k03.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k04.png` | 450 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k05.png` | 495 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k06.png` | 456 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k07.png` | 465 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k08.png` | 498 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k09.png` | 486 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k11.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k12.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k13.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k14.png` | 513 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k15.png` | 432 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k16.png` | 475 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k17.png` | 466 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k18.png` | 482 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k19.png` | 458 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k20.png` | 485 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k21.png` | 456 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k22.png` | 449 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k23.png` | 462 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k24.png` | 438 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k25.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k26.png` | 434 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k27.png` | 479 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k28.png` | 446 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k29.png` | 512 KB |
| `artifacts/reports/blip_rerank_elephant_cricket_n32_2026-12-02/samples/k31.png` | 425 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/blip_rerank_best.png` | 489 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/clip_nounmin_best.png` | 489 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/clip_nounprod_best.png` | 489 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/compare_grid.png` | 999 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/identity_best.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k00.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k01.png` | 489 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k02.png` | 476 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k03.png` | 481 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k04.png` | 473 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k05.png` | 512 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k06.png` | 442 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k07.png` | 449 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k08.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k11.png` | 502 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k12.png` | 455 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k13.png` | 480 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k14.png` | 446 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_2026-12-02/samples/k15.png` | 448 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/blip_rerank_best.png` | 435 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/clip_nounmin_best.png` | 489 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/clip_nounprod_best.png` | 489 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/compare_grid.png` | 1,425 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/identity_best.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k00.png` | 445 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k01.png` | 489 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k02.png` | 476 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k03.png` | 481 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k04.png` | 473 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k05.png` | 512 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k06.png` | 442 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k07.png` | 449 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k08.png` | 444 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k10.png` | 437 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k11.png` | 502 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k12.png` | 455 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k13.png` | 480 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k14.png` | 446 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k15.png` | 448 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k16.png` | 529 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k17.png` | 498 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k18.png` | 480 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k19.png` | 477 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k20.png` | 466 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k21.png` | 450 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k22.png` | 484 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k23.png` | 435 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k24.png` | 520 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k25.png` | 454 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k26.png` | 472 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k27.png` | 455 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k28.png` | 437 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k29.png` | 478 KB |
| `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/samples/k31.png` | 472 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/blip_rerank_best.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/clip_nounmin_best.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/clip_nounprod_best.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/compare_grid.png` | 1,023 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/identity_best.png` | 505 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k00.png` | 505 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k01.png` | 449 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k03.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k04.png` | 451 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k06.png` | 481 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k07.png` | 489 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k08.png` | 511 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k09.png` | 470 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k10.png` | 512 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k11.png` | 434 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k12.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k13.png` | 436 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k14.png` | 505 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_2026-12-02/samples/k15.png` | 484 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/blip_rerank_best.png` | 505 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/clip_nounmin_best.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/clip_nounprod_best.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/compare_grid.png` | 1,517 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/identity_best.png` | 505 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k00.png` | 505 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k01.png` | 449 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k02.png` | 427 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k03.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k04.png` | 451 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k05.png` | 430 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k06.png` | 481 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k07.png` | 489 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k08.png` | 511 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k09.png` | 470 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k10.png` | 512 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k11.png` | 434 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k12.png` | 464 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k13.png` | 436 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k14.png` | 505 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k15.png` | 484 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k16.png` | 424 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k17.png` | 555 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k18.png` | 465 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k19.png` | 521 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k20.png` | 500 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k21.png` | 489 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k23.png` | 505 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k24.png` | 428 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k25.png` | 496 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k26.png` | 467 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k27.png` | 448 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k28.png` | 559 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k29.png` | 530 KB |
| `artifacts/reports/blip_rerank_leaf_butterfly_n32_2026-12-02/samples/k31.png` | 485 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/clarity_best.png` | 482 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/compare_grid.png` | 543 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/identity_best.png` | 491 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k00.png` | 491 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k01.png` | 473 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k02.png` | 426 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k03.png` | 436 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k04.png` | 474 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k05.png` | 432 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k06.png` | 496 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k07.png` | 453 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k08.png` | 498 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k09.png` | 457 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k10.png` | 458 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k11.png` | 471 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k13.png` | 460 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k14.png` | 460 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k15.png` | 450 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k16.png` | 429 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k18.png` | 423 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k19.png` | 482 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k20.png` | 455 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k21.png` | 447 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k22.png` | 446 KB |
| `artifacts/reports/blip_rerank_mouse_augprompt_n24_2026-12-02/samples/k23.png` | 428 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/blip_rerank_best.png` | 460 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/clip_nounmin_best.png` | 516 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/clip_nounprod_best.png` | 468 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/compare_grid.png` | 2,039 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/identity_best.png` | 566 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k00.png` | 566 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k01.png` | 436 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k02.png` | 468 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k03.png` | 497 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k04.png` | 434 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k05.png` | 447 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k06.png` | 516 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k08.png` | 491 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k09.png` | 468 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k10.png` | 499 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k12.png` | 460 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k13.png` | 439 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k14.png` | 465 KB |
| `artifacts/reports/blip_rerank_stoplights_2026-12-02/samples/k15.png` | 530 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/blip_rerank_best.png` | 516 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/clip_nounmin_best.png` | 509 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/clip_nounprod_best.png` | 468 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/compare_grid.png` | 2,088 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/identity_best.png` | 566 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k00.png` | 566 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k01.png` | 436 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k02.png` | 468 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k03.png` | 497 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k04.png` | 434 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k05.png` | 447 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k06.png` | 516 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k08.png` | 491 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k09.png` | 468 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k10.png` | 499 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k12.png` | 460 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k13.png` | 439 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k14.png` | 465 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k15.png` | 530 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k16.png` | 454 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k17.png` | 448 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k18.png` | 489 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k19.png` | 553 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k20.png` | 439 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k21.png` | 509 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k22.png` | 516 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k23.png` | 465 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k24.png` | 501 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k25.png` | 507 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k26.png` | 506 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k27.png` | 485 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k28.png` | 519 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k29.png` | 490 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k30.png` | 450 KB |
| `artifacts/reports/blip_rerank_stoplights_n32_2026-12-02/samples/k31.png` | 455 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/blip_rerank_best.png` | 521 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/clip_nounmin_best.png` | 486 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/clip_nounprod_best.png` | 486 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/compare_grid.png` | 1,528 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/identity_best.png` | 487 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k00.png` | 487 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k01.png` | 483 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k03.png` | 473 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k04.png` | 521 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k05.png` | 476 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k06.png` | 510 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k07.png` | 506 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k08.png` | 494 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k09.png` | 489 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k10.png` | 493 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k12.png` | 486 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k13.png` | 492 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k14.png` | 505 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_2026-12-02/samples/k15.png` | 488 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/blip_rerank_best.png` | 534 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/clip_nounmin_best.png` | 525 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/clip_nounprod_best.png` | 525 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/compare_grid.png` | 1,579 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/identity_best.png` | 487 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k00.png` | 487 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k01.png` | 483 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k03.png` | 473 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k04.png` | 521 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k05.png` | 476 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k06.png` | 510 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k07.png` | 506 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k08.png` | 494 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k09.png` | 489 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k10.png` | 493 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k11.png` | 462 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k12.png` | 486 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k13.png` | 492 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k14.png` | 505 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k15.png` | 488 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k16.png` | 525 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k18.png` | 499 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k19.png` | 460 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k20.png` | 499 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k21.png` | 482 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k22.png` | 534 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k23.png` | 510 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k24.png` | 487 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k25.png` | 447 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k26.png` | 452 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k27.png` | 527 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k28.png` | 451 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k29.png` | 459 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k30.png` | 488 KB |
| `artifacts/reports/blip_rerank_tiger_kitten_n32_2026-12-02/samples/k31.png` | 499 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/blip_rerank_best.png` | 456 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/clip_nounmin_best.png` | 402 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/clip_nounprod_best.png` | 461 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/compare_grid.png` | 1,798 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/identity_best.png` | 425 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k00.png` | 425 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k01.png` | 439 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k02.png` | 464 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k03.png` | 442 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k04.png` | 415 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k05.png` | 397 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k06.png` | 450 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k07.png` | 402 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k08.png` | 483 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k09.png` | 395 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k10.png` | 458 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k11.png` | 418 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k13.png` | 461 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k14.png` | 429 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k15.png` | 479 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k16.png` | 477 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k17.png` | 484 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k18.png` | 432 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k19.png` | 454 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k20.png` | 469 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k21.png` | 453 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k22.png` | 426 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k23.png` | 487 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k24.png` | 425 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k25.png` | 431 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k26.png` | 443 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k27.png` | 409 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k28.png` | 438 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k29.png` | 456 KB |
| `artifacts/reports/blip_rerank_tin_n32_2026-12-02/samples/k30.png` | 419 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/blip_rerank_best.png` | 463 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/clip_nounmin_best.png` | 462 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/clip_nounprod_best.png` | 462 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/compare_grid.png` | 1,497 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/identity_best.png` | 521 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k00.png` | 521 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k01.png` | 473 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k02.png` | 463 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k03.png` | 456 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k04.png` | 492 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k05.png` | 496 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k06.png` | 491 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k07.png` | 451 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k08.png` | 500 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k09.png` | 462 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k11.png` | 468 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k12.png` | 484 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k13.png` | 449 KB |
| `artifacts/reports/blip_rerank_tire_bottle_2026-12-02/samples/k14.png` | 500 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/blip_rerank_best.png` | 532 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/clip_nounmin_best.png` | 462 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/clip_nounprod_best.png` | 462 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/compare_grid.png` | 1,562 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/identity_best.png` | 521 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k00.png` | 521 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k01.png` | 473 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k02.png` | 463 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k03.png` | 456 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k04.png` | 492 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k05.png` | 496 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k06.png` | 491 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k07.png` | 451 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k08.png` | 500 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k09.png` | 462 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k10.png` | 426 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k11.png` | 468 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k12.png` | 484 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k13.png` | 449 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k14.png` | 500 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k15.png` | 442 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k16.png` | 469 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k18.png` | 473 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k19.png` | 433 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k20.png` | 532 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k21.png` | 467 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k22.png` | 486 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k23.png` | 533 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k24.png` | 487 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k25.png` | 424 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k26.png` | 465 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k28.png` | 530 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k29.png` | 426 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k30.png` | 452 KB |
| `artifacts/reports/blip_rerank_tire_bottle_n32_2026-12-02/samples/k31.png` | 522 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/blip_rerank_best.png` | 496 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/clip_nounmin_best.png` | 504 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/clip_nounprod_best.png` | 461 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/compare_grid.png` | 1,881 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k01.png` | 461 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k02.png` | 471 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k03.png` | 438 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k04.png` | 457 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k05.png` | 458 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k06.png` | 448 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k07.png` | 496 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k08.png` | 446 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k09.png` | 490 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k10.png` | 416 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k11.png` | 516 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k12.png` | 485 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k13.png` | 476 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k14.png` | 503 KB |
| `artifacts/reports/blip_rerank_tire_rug_2026-12-02/samples/k15.png` | 504 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/blip_rerank_best.png` | 453 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/clip_nounmin_best.png` | 504 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/clip_nounprod_best.png` | 512 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/compare_grid.png` | 1,891 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k01.png` | 461 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k02.png` | 471 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k03.png` | 438 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k04.png` | 457 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k05.png` | 458 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k06.png` | 448 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k07.png` | 496 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k08.png` | 446 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k09.png` | 490 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k10.png` | 416 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k11.png` | 516 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k12.png` | 485 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k13.png` | 476 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k14.png` | 503 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k15.png` | 504 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k16.png` | 477 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k17.png` | 474 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k18.png` | 447 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k19.png` | 516 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k20.png` | 535 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k21.png` | 434 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k22.png` | 514 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k23.png` | 512 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k24.png` | 451 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k25.png` | 416 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k26.png` | 453 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k27.png` | 476 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k28.png` | 474 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k29.png` | 440 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k30.png` | 503 KB |
| `artifacts/reports/blip_rerank_tire_rug_n32_2026-12-02/samples/k31.png` | 499 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/clarity_best.png` | 436 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/compare_grid.png` | 475 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/identity_best.png` | 437 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k00.png` | 437 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k02.png` | 412 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k03.png` | 404 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k04.png` | 443 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k05.png` | 423 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k06.png` | 471 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k07.png` | 433 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k08.png` | 439 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k09.png` | 458 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k10.png` | 423 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k12.png` | 421 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k13.png` | 458 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k14.png` | 441 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k15.png` | 407 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k16.png` | 409 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k17.png` | 372 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k18.png` | 412 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k19.png` | 380 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k20.png` | 436 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k21.png` | 416 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k22.png` | 441 KB |
| `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/samples/k23.png` | 425 KB |
| `artifacts/reports/blip_rerank_volcano_n2_mps_diag_2026-12-03/samples/clip_nounprod_best.png` | 356 KB |
| `artifacts/reports/blip_rerank_volcano_n2_mps_diag_2026-12-03/samples/compare_grid.png` | 793 KB |
| `artifacts/reports/blip_rerank_volcano_n2_mps_diag_2026-12-03/samples/identity_best.png` | 373 KB |
| `artifacts/reports/blip_rerank_volcano_n2_mps_diag_2026-12-03/samples/k00.png` | 373 KB |
| `artifacts/reports/blip_rerank_volcano_n2_mps_diag_2026-12-03/samples/k01.png` | 356 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/blip_rerank_best.png` | 356 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/clip_nounprod_best.png` | 398 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/compare_grid.png` | 1,506 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/identity_best.png` | 373 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k00.png` | 373 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k02.png` | 425 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k03.png` | 372 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k04.png` | 433 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k05.png` | 437 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k06.png` | 421 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k07.png` | 396 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k08.png` | 391 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k09.png` | 386 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k10.png` | 390 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k11.png` | 428 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k12.png` | 396 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k13.png` | 442 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k14.png` | 417 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k15.png` | 462 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k16.png` | 486 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k17.png` | 396 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k18.png` | 356 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k19.png` | 422 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k20.png` | 414 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k21.png` | 436 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k22.png` | 368 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k23.png` | 395 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k24.png` | 376 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k25.png` | 419 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k26.png` | 434 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k27.png` | 447 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k28.png` | 398 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k29.png` | 393 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k30.png` | 469 KB |
| `artifacts/reports/blip_rerank_volcano_n32_2026-12-02/samples/k31.png` | 403 KB |
| `artifacts/reports/blip_rerank_wallet_2026-12-02/samples/blip_rerank_best.png` | 505 KB |
| `artifacts/reports/blip_rerank_wallet_2026-12-02/samples/compare_grid.png` | 1,787 KB |
| `artifacts/reports/blip_rerank_wallet_2026-12-02/samples/identity_best.png` | 453 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/clarity_best.png` | 386 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/compare_grid.png` | 437 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/identity_best.png` | 372 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k00.png` | 372 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k01.png` | 402 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k02.png` | 396 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k03.png` | 343 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k04.png` | 386 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k05.png` | 350 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k06.png` | 387 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k07.png` | 444 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k08.png` | 340 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k09.png` | 354 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k10.png` | 384 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k11.png` | 346 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k12.png` | 375 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k14.png` | 348 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k15.png` | 370 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k16.png` | 410 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k17.png` | 405 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k18.png` | 375 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k19.png` | 378 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k20.png` | 362 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k21.png` | 434 KB |
| `artifacts/reports/blip_rerank_wallet_augprompt_n24_2026-12-02/samples/k22.png` | 416 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/blip_rerank_best.png` | 505 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/clip_nounmin_best.png` | 406 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/compare_grid.png` | 1,787 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/identity_best.png` | 453 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k00.png` | 453 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k02.png` | 431 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k03.png` | 445 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k04.png` | 425 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k05.png` | 412 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k06.png` | 428 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k07.png` | 453 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k08.png` | 406 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k09.png` | 465 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k10.png` | 482 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k11.png` | 440 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k12.png` | 392 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k13.png` | 388 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k14.png` | 407 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k15.png` | 431 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k16.png` | 447 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k17.png` | 483 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k18.png` | 392 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k19.png` | 408 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k20.png` | 505 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k21.png` | 453 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k22.png` | 407 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k23.png` | 395 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k24.png` | 408 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k25.png` | 472 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k26.png` | 452 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k27.png` | 387 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k28.png` | 443 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k29.png` | 404 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k30.png` | 468 KB |
| `artifacts/reports/blip_rerank_wallet_n32_2026-12-02/samples/k31.png` | 471 KB |
| `artifacts/reports/clear_feat_wins_pack_2026-12-02/samples/book_vase_grid.png` | 386 KB |
| `artifacts/reports/clear_feat_wins_pack_2026-12-02/samples/tin_grid.png` | 436 KB |
| `artifacts/reports/clear_feat_wins_pack_2026-12-02/samples/tire_bottle_grid.png` | 390 KB |
| `artifacts/reports/clear_feat_wins_pack_2026-12-02/samples/tire_rug_grid.png` | 486 KB |
| `artifacts/reports/method_comparison_2026-12-02/figures/blip_rr_delta_vs_id.png` | 43 KB |
| `artifacts/reports/method_comparison_2026-12-02/figures/gate15_blip_rr_deltas.png` | 49 KB |
| `artifacts/reports/method_comparison_2026-12-02/figures/method_blip_products.png` | 52 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_blip_rr.png` | 497 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_clip_full.png` | 497 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_identity.png` | 497 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k00.png` | 497 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k01.png` | 459 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k02.png` | 489 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k03.png` | 440 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k04.png` | 508 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k05.png` | 497 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k06.png` | 503 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k07.png` | 460 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k08.png` | 532 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k09.png` | 451 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k10.png` | 484 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_k11.png` | 478 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_methods_grid.png` | 838 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_bench_car_noun_min.png` | 460 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_blip_rr.png` | 477 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_clip_full.png` | 461 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_identity.png` | 452 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_k00.png` | 452 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_k01.png` | 457 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_k02.png` | 468 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_k03.png` | 477 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_k04.png` | 442 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_k05.png` | 461 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_k06.png` | 478 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_k07.png` | 434 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_methods_grid.png` | 790 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_cat_apple_noun_min.png` | 461 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_blip_rr.png` | 440 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_clip_full.png` | 440 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_identity.png` | 419 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k00.png` | 419 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k01.png` | 423 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k02.png` | 381 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k03.png` | 440 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k04.png` | 427 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k05.png` | 446 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k06.png` | 423 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k07.png` | 456 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k08.png` | 397 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k09.png` | 425 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k10.png` | 438 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_k11.png` | 435 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_methods_grid.png` | 734 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_train_dog_horse_noun_min.png` | 427 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_blip_rr.png` | 488 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_clip_full.png` | 442 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_identity.png` | 424 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_k00.png` | 424 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_k01.png` | 488 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_k02.png` | 442 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_k03.png` | 453 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_k04.png` | 454 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_k05.png` | 444 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_k06.png` | 442 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_k07.png` | 470 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_methods_grid.png` | 772 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/color_val_136_noun_min.png` | 442 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_blip_rr.png` | 390 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_clip_full.png` | 396 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_identity.png` | 396 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_k00.png` | 396 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_k01.png` | 342 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_k02.png` | 384 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_k03.png` | 452 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_k04.png` | 426 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_k05.png` | 389 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_k06.png` | 390 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_k07.png` | 429 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_methods_grid.png` | 433 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_egg_pillow_noun_min.png` | 396 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_blip_rr.png` | 415 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_clip_full.png` | 425 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_identity.png` | 423 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_k00.png` | 423 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_k01.png` | 425 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_k02.png` | 357 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_k03.png` | 396 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_k04.png` | 417 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_k05.png` | 403 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_k06.png` | 415 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_k07.png` | 399 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_methods_grid.png` | 727 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_sign_trophy_noun_min.png` | 425 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_blip_rr.png` | 407 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_clip_full.png` | 355 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_identity.png` | 480 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k00.png` | 480 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k01.png` | 407 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k02.png` | 410 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k03.png` | 363 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k04.png` | 413 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k05.png` | 381 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k06.png` | 338 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k07.png` | 355 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k08.png` | 375 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k09.png` | 434 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k10.png` | 414 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_k11.png` | 435 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_methods_grid.png` | 713 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_train_tiara_bracelet_noun_min.png` | 407 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_blip_rr.png` | 402 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_clip_full.png` | 402 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_identity.png` | 425 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_k00.png` | 425 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_k01.png` | 439 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_k02.png` | 464 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_k03.png` | 442 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_k04.png` | 415 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_k05.png` | 397 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_k06.png` | 450 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_k07.png` | 402 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_methods_grid.png` | 503 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/shape_val_83_noun_min.png` | 402 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_blip_rr.png` | 486 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_clip_full.png` | 431 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_identity.png` | 486 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_k00.png` | 486 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_k01.png` | 519 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_k02.png` | 518 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_k03.png` | 447 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_k04.png` | 486 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_k05.png` | 431 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_k06.png` | 486 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_k07.png` | 507 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_methods_grid.png` | 790 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_car_desk_noun_min.png` | 431 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_blip_rr.png` | 404 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_clip_full.png` | 412 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_identity.png` | 404 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_k00.png` | 404 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_k01.png` | 450 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_k02.png` | 435 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_k03.png` | 435 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_k04.png` | 431 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_k05.png` | 394 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_k06.png` | 412 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_k07.png` | 412 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_methods_grid.png` | 750 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_gloves_teddy_noun_min.png` | 450 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_blip_rr.png` | 410 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_clip_full.png` | 373 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_identity.png` | 406 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_k00.png` | 406 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_k01.png` | 410 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_k02.png` | 385 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_k03.png` | 383 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_k04.png` | 406 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_k05.png` | 353 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_k06.png` | 373 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_k07.png` | 367 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_methods_grid.png` | 878 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_train_marble_fabric_noun_min.png` | 353 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_blip_rr.png` | 374 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_clip_full.png` | 374 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_identity.png` | 453 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_k00.png` | 453 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_k01.png` | 374 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_k02.png` | 431 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_k03.png` | 445 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_k04.png` | 425 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_k05.png` | 412 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_k06.png` | 428 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_k07.png` | 453 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_methods_grid.png` | 492 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples/texture_val_15_noun_min.png` | 374 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/color_val_134_archive_grid.png` | 447 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/color_val_136_archive_grid.png` | 724 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/shape_val_181_archive_grid.png` | 581 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/shape_val_83_archive_grid.png` | 492 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/texture_val_15_archive_grid.png` | 746 KB |
| `artifacts/reports/method_comparison_2026-12-02/samples_eval_archive/texture_val_30_archive_grid.png` | 433 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/color_val_12_identity.png` | 413 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/color_val_134_best.png` | 403 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/color_val_134_identity.png` | 387 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/color_val_136_best.png` | 397 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/color_val_136_identity.png` | 442 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/meysam_00_best.png` | 412 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/shape_val_181_best.png` | 310 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/shape_val_181_identity.png` | 385 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/shape_val_83_best.png` | 411 KB |
| `artifacts/reports/phase_a_gate_complete_2026-12-03/figures/shape_val_83_identity.png` | 440 KB |
| `artifacts/reports/required_noun_n32_comparison_2026-12-02/samples/bird_n32_grid.png` | 693 KB |
| `artifacts/reports/required_noun_n32_comparison_2026-12-02/samples/tin_n32_grid.png` | 734 KB |
| `artifacts/reports/required_noun_n32_comparison_2026-12-02/samples/wallet_n32_grid.png` | 760 KB |

## Image sets dropped from git (second pass, to keep the upload under ~100 MB)

462 PNGs, 192.2 MB, still on the Ali Mac at the same paths. Copies:
- `artifacts/heldout_vqa_recompute_20261203T002201Z/vqa/**.png`: per-image copies of the frozen `heldout_complete_v9` held-out images (random/teacher/M1/M2) used for the VQA re-score. Also in Kaggle dataset `alinikkhah2001/heldout-images-png-v2` and `artifacts/heldout_complete_v9/heldout-images.zip` (Mac). The VQA scores and JSON/MD files of this folder are in git.
- `artifacts/teacher_test_180_v1/pairs/**.png`: teacher test-180 pair images. Also in Kaggle dataset `alinikkhah2001/teacher-test-180-v1`.
