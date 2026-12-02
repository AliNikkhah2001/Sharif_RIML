# Path 1 literature depth: mapper-side token routing versus Attend-and-Excite

Checked 2026-11-22. This note records papers, repositories, and notebooks located for Path 1. It does not report a project experiment. No ReNO teacher trajectory, mapper training run, or image score was produced for this note. Author-reported scores are not copied.

The local Path 1 code in `src/path1_routing.py` is a candidate implementation and staging wrapper. `experiments/path1_semantic_routing.txt` already marks it as not a registered study and not a measured result. That status is unchanged.

## Question

Path 1 proposes a prompt-conditioned mapper that predicts a residual \(\Delta = z^\* - z\). Here \(z\) is the initial SD-Turbo latent and \(z^\*\) is the latent selected by a ReNO teacher with the generator frozen. The architectural increment is masked cross-attention inside the mapper: spatial features of the latent attend to frozen text tokens. The generator's own cross-attention is not edited at sampling time.

The comparison asked for here is that design against Attend-and-Excite and the nearby attribute-binding literature, plus any noise mapper, residual predictor, or amortized noise optimizer that itself routes text tokens, plus InitNO-style attention scores used as binding measures.

## What was and was not found

No paper located in this search trains that exact model. In particular, none of the located papers jointly do all of the following:

- freeze SD-Turbo,
- take the selected latent of a ReNO trajectory as a paired target,
- train a residual mapper by supervised latent regression onto \(\Delta = z^\* - z\),
- and put masked cross-attention from spatial mapper features onto frozen text tokens, while leaving generator attention untouched at sampling time.

The nearest trained noise models are different in the target, the features that form the query, or both. The binding methods named in the task are inference-time edits of the generator's cross-attention, not trained mappers.

`trained_supervised_mapper_with_token_routing` below is **no** unless a paper both trains on paired noise or latent targets and attends a text-token sequence inside that trained noise model. A reward-trained network that does attend tokens is therefore **no** on this field, with the attention fact recorded separately. Absence from this search is not a proof that no such paper exists.

## Why Attend-and-Excite is the generator-side baseline

Attend-and-Excite (Chefer et al., 2023, arXiv:2301.13826) is the right contrast for Path 1 because it is the paper that defined generative semantic nursing and tied subject neglect, and some attribute-binding failures, to the generator's cross-attention. At sampling time it backpropagates an attention loss into the latent so subject tokens are strengthened. It does not train a network, does not see a ReNO teacher, and does not predict a residual.

Path 1 is on the other side of that cut:

| | Attend-and-Excite | Path 1 |
|---|---|---|
| Where attention sits | Cross-attention inside the diffusion UNet | A separate mapper, queried by spatial features of \(z\) |
| When it runs | During multi-step sampling, as a latent gradient step | One forward pass of a trained residual predictor |
| What is optimized | The sample latent, so subject-token maps are excited | Mapper weights, so \(\hat\Delta\) matches a stored ReNO target |
| Generator weights and attention at inference | Frozen weights, but the sampling trajectory is intervened on | Frozen generator, and its attention is not an optimization variable |
| What an attention map means | A generator map over image positions for a text token | A mapper weight. It is not an object mask and not an InitNO score |

A published Attend-and-Excite gain does not imply that a one-pass residual mapper will bind attributes. A future Path 1 gain would not mean the generator's cross-attention had been repaired. The two ask different questions: can sampling-time attention intervention fix faithfulness, versus can a single residual trained to imitate ReNO, with its own token access, do so at lower per-image cost than the teacher.

There is also a generator mismatch. The official repository defaults to Stable Diffusion 1.4, with an SD 2.1 flag, and the project's 2026-11-22 catalog recorded example settings of guidance 7.5 and 50 steps. The assignment generator is one-step SD-Turbo at guidance 0. Attend-and-Excite needs a denoising trajectory to update. It is not a drop-in baseline on that one-step generator. SynGen and Divide-and-Bind share that limitation: they are stronger binding losses on the same generator-side intervention, not mapper-side routing.

## Field used in the table

`token-routing mapper` answers only the strict question above. `mapper text attention` records whether a trained noise model attends text tokens, even when the loss is a reward or a preference rather than paired regression.

## Generator-side binding

These methods edit or supervise the generator. They do not predict \(\Delta\) for a frozen SD-Turbo ReNO teacher.

| Work | Year | arXiv | Code | License | Token-routing mapper | How it differs from Path 1 |
|---|---|---|---|---|---|---|
| Attend-and-Excite. Chefer, Alaluf, Vinker, Wolf, Cohen-Or | 2023 | [2301.13826](https://arxiv.org/abs/2301.13826) | [yuval-alaluf/Attend-and-Excite](https://github.com/yuval-alaluf/Attend-and-Excite) | MIT | no | Inference-time excite loss on generator cross-attention. Notebooks: `notebooks/explain.ipynb`, `notebooks/generate_images.ipynb`. |
| SynGen. Rassin, Hirsch, Glickman, Ravfogel, Goldberg, Chechik. Linguistic Binding | 2023; PDF is arXiv v3, 23 Jan 2024 | [2306.08877](https://arxiv.org/abs/2306.08877) | [RoyiRa/Linguistic-Binding-in-Diffusion-Models](https://github.com/RoyiRa/Linguistic-Binding-in-Diffusion-Models) | no license detected. The paper URL `RoyiRa/Syntax-Guided-Generation` resolves to this repository | no | spaCy dependency parse, then an inference loss that increases attention overlap for modifier–noun pairs and decreases it otherwise. Notebook: `syngen_notebook.ipynb`. |
| Structured Diffusion Guidance. Feng, He, Fu, Jampani, Akula, Narayana, Basu, Wang, Wang. ICLR 2023 on the PDF | 2022 / ICLR 2023 | [2212.05032](https://arxiv.org/abs/2212.05032) | [weixi-feng/Structured-Diffusion-Guidance](https://github.com/weixi-feng/Structured-Diffusion-Guidance) | `LICENSE` is MIT. GitHub's SPDX field was `NOASSERTION` | no | Training-free rewrite of cross-attention keys and values from a linguistic parse. Notebook: `scripts/txt2img_demo.ipynb`. |
| Divide & Bind. Li, Keuper, Zhang, Khoreva. BMVC 2023 on the PDF | 2023 | [2307.10864](https://arxiv.org/abs/2307.10864) | [boschresearch/Divide-and-Bind](https://github.com/boschresearch/Divide-and-Bind) | AGPL-3.0, archived | no | Inference losses on the latent: total-variation attendance for object tokens, and Jensen–Shannon alignment of attribute and object maps. Notebooks: `examples_generation.ipynb`, `examples_generation_latest.ipynb`, `generate_images.ipynb`. AGPL constrains reuse. |
| A-STAR. Agarwal, Karanam, Joseph, Saxena, Goswami, Srinivasan | 2023 | [2306.14544](https://arxiv.org/abs/2306.14544) | none found | — | no | Test-time segregation and retention losses on generator cross-attention maps. The first page does not print a venue. No repository found in a GitHub search on 2026-11-22. |
| CONFORM. Meral, Simsar, Tombari, Yanardağ. Repository README says CVPR 2024 | 2023 | [2312.06059](https://arxiv.org/abs/2312.06059) | [gemlab-vt/CONFORM](https://github.com/gemlab-vt/CONFORM) | MIT | no | InfoNCE on generator attention maps so bound attribute–object pairs agree and other pairs separate, including across adjacent timesteps. Notebook: `notebook.ipynb`. |
| Predicated Diffusion. Sueyoshi and Matsubara. arXiv journal reference and repository README: CVPR 2024 | 2023 / v2 2024 | [2311.16117](https://arxiv.org/abs/2311.16117) | [tksmatsubara/PredicatedDiffusion](https://github.com/tksmatsubara/PredicatedDiffusion) | no license detected | no | Fuzzy predicate logic on generator attention pixels, optimized at inference. No notebook in the default-branch tree. |
| Attention Refocusing. Phung, Ge, Huang. Project page says CVPR 2024 | 2023 | [2306.05427](https://arxiv.org/abs/2306.05427) | [Attention-Refocusing/attention-refocusing](https://github.com/Attention-Refocusing/attention-refocusing) | MIT | no | Refocuses cross- and self-attention toward a layout, with layouts from an LLM in their setup. Needs spatial boxes. The only `.ipynb` in the tree is inside a bundled detector, not a method demo. |
| Be Yourself / Bounded Attention. Dahary, Patashnik, Aberman, Cohen-Or. Repository README says ECCV 2024 | 2024 | [2403.16990](https://arxiv.org/abs/2403.16990) | [omer11a/bounded-attention](https://github.com/omer11a/bounded-attention) | MIT | no | Training-free bounds on attention flow during sampling, conditioned on subject boxes and token indices. No notebook in the tree. |
| Object–Attribute Binding. Trusca, Nuyts, Thomm, Hönig, Hofmann, Tuytelaars, Moens | 2024 | [2404.13766](https://arxiv.org/abs/2404.13766) | none found. The PDF says code and data will be released upon acceptance | arXiv license CC BY 4.0. No code license | no | Focused cross-attention restricts generator maps with a syntactic parse. DisCLIP edits the text embedding. EPViT is their evaluator, not a noise mapper. GitHub search on 2026-11-22 found no repository. |
| T-SAM. Kim, Esmaeili, Qiu. Text Embedding is Not All You Need | 2024 | [2411.15236](https://arxiv.org/abs/2411.15236) | [t-sam-diffusion/code](https://github.com/t-sam-diffusion/code) | no code license detected. arXiv license CC BY 4.0 | no | Test-time alignment of generator cross-attention similarity with the text encoder's self-attention. No notebook in the tree. |
| TokenCompose. Wang, Sha, Ding, Wang, Tu. Repository README says CVPR 2024 | 2023 / v2 2024 | [2312.03626](https://arxiv.org/abs/2312.03626) | [mlpc-ucsd/TokenCompose](https://github.com/mlpc-ucsd/TokenCompose) | Apache-2.0 code. arXiv license CC BY-SA 4.0 | no | Fine-tunes the UNet with token-level segmentation consistency. That is generator training, not a noise residual. Notebook: `notebooks/example_usage.ipynb`. |

Notebook paths above were present in each repository's default-branch tree on 2026-11-22. The notebooks were not opened or run.

## Noise mappers and amortized residual predictors

| Work | Year | arXiv | Code | License | Token-routing mapper | Mapper text attention | How it differs from Path 1 |
|---|---|---|---|---|---|---|---|
| LENS. Jeon and Lee. Low-Frequency Eigen Noise Shaping | 2026. Authors' project page says accepted at NeurIPS 2026; the PDF first page checked here does not print that venue | [2605.07253](https://arxiv.org/abs/2605.07253) | [JeonHaewon/LENS](https://github.com/JeonHaewon/LENS) at `aa453e851e50884b71b0b734900209fcbaa16492` (2026-10-27) | No `LICENSE` file in that tree. arXiv license CC BY-NC-ND 4.0 | **no** | **yes** | Closest trained neighbor. A small transformer predicts an additive update to low-frequency PCA coefficients of the initial noise. Queries are those coefficient tokens. Keys and values are prompt-token embeddings, with `key_padding_mask` from the tokenizer mask, plus a pooled text bias. The inspected code initializes the cross-attention gate at \(-2\). The loss is a reward tilt (CLIP, HPSv2.1, ImageReward, PickScore), not mean squared error to a stored ReNO latent. The README includes an `sd-turbo` training script. No notebook in the tree. |
| Noise Projection. Tong, Zhu, Hu, Yang, Zhao | 2025 | [2510.14526](https://arxiv.org/abs/2510.14526) | none found | arXiv license CC BY 4.0. No code license | **no** | **yes, as described in the paper** | The paper's noise projector starts with cross-attention between noise and the Stable Diffusion prompt embedding, then a mixture of experts and a UNet. Training uses token-level VLM scores, a distilled reward, and quasi-direct preference optimization, after a Gaussian-proximity pretraining stage. Experiments named in the paper use SDXL at 1024, not SD-Turbo, and not a ReNO pair. Code was not found, so the attention block was not checked in a repository. |
| Noise Hypernetworks. Eyring et al. PDF already in the literature folder | 2025 | [2508.09968](https://arxiv.org/abs/2508.09968) | [ExplainableML/HyperNoise](https://github.com/ExplainableML/HyperNoise) | MIT | **no** | inherited, not a new mapper block | The paper instantiates the noise module as LoRA on the frozen generator, including its text-conditioning pathways, and trains with a reward-tilted objective. Any text-token cross-attention is the UNet's own attention reused inside that LoRA module. It is not masked attention from a small spatial CNN onto tokens, and it is not regression onto a saved ReNO \(z^\*\). No notebook in the default-branch tree. This pass did not re-audit which LoRA layers the code enables. |
| Golden Noise / NPNet. Zhou, Shao, Bai, Zhang, Xu, Han, Xie. ICCV 2025 open-access listing | 2024 / 2025 | [2411.09502](https://arxiv.org/abs/2411.09502) | [xie-lab-ml/Golden-Noise-for-Diffusion-Models](https://github.com/xie-lab-ml/Golden-Noise-for-Diffusion-Models) | Apache-2.0 | **no** | **no** | This is supervised paired noise regression, but the text path in the paper is AdaGroupNorm of a text embedding, not cross-attention over tokens. A separate branch predicts singular values with self-attention over the SVD factors. Targets come from their re-denoise sampling, not from ReNO. Reported generators in the paper are SDXL, DreamShaper-xl-v2-turbo, and Hunyuan-DiT. No notebook in the tree. |
| ReNO. Eyring et al. Already in the literature folder | 2024 | [2406.04312](https://arxiv.org/abs/2406.04312) | [ExplainableML/ReNO](https://github.com/ExplainableML/ReNO) | MIT | no | no | The teacher that would supply \(z^\*\). Per-image reward optimization of initial noise. Not a learned mapper and not an attention-binding method. |

LENS is the paper that actually trains text-token cross-attention inside a noise predictor, including an SD-Turbo script. It still does not supervise that predictor on a stored ReNO residual, and its queries are PCA coefficient tokens rather than spatial features of a convolutional mapper.

## InitNO diagnostics

InitNO (Guo, Liu, Cui, Li, Yang, Huang, arXiv:2404.04650; CVPR 2024 open-access page) does not train a mapper. It partitions initial noise using two generator-side scores, then optimizes the initial noise at test time.

On maps averaged over layers and heads at \(16\times 16\), after dropping the start-of-text token and renormalizing, the paper defines a cross-attention response score

\[
\mathcal{S}_{\mathrm{CrossAttn}} = 1 - \min_{y_i} \max(A^c_{y_i})
\]

and a self-attention conflict score from the overlap of self-attention maps at the spatial argmax of each subject token. In their experiments, noise is called valid when the response score is below \(0.2\) and the conflict score is below \(0.3\). Those thresholds are the authors' settings, not a result of this project. The scores are computed from the initial noise and the first denoising step of a multi-step Stable Diffusion run. The repository is Apache-2.0, at [xiefan-guo/initno](https://github.com/xiefan-guo/initno). Its page describes `fn_show_attention` in `attn_utils.py`. This pass did not open that file. The default-branch tree has no notebook.

These scores are a possible generator-side diagnostic for images from identity, ReNO, and a mapper. They are not the mapper's attention weights. A high response score is the authors' proxy for subject neglect. It does not by itself prove that an object is missing, and it is not defined, in their paper, for a one-step SD-Turbo UNet. Porting the hooks is new work.

OptiPrune (Lu, arXiv:2507.00789, 2025; arXiv license CC BY 4.0) reuses those two formulas inside a module it calls LatentMapper. The paper says the method is training-free test-time noise optimization, plus similarity-based token pruning in the diffusion network. The name is not a trained residual predictor, and the pruning is not mapper-side routing onto text tokens. No repository was found. The preprint's in-text name "PNS" for reference [6] does not match the bibliography entry, which is a different paper, so that citation is not used here. Author-reported CLIP similarities from OptiPrune are not treated as evidence.

Good Seed Makes a Good Crop (Xu, Zhang, Shi, arXiv:2405.14828) was checked on the abstract page and then set aside. It discovers initial seeds. It is not an attention-binding method and not a token-routing mapper. Its PDF was not downloaded.

## Files and hashes

PDFs are under `research/literature/papers/`. SHA-256 is of the local bytes downloaded from `https://arxiv.org/pdf/<id>.pdf` on 2026-11-22, except the two files that were already in the folder. Unversioned arXiv URLs return whatever version arXiv served that day. The machine-readable copy is `artifacts/pipeline_notebook_run/lit_depth_path1.json`.

| File | Status | SHA-256 |
|---|---|---|
| `attend-and-excite-arxiv-2301.13826.pdf` | already present | `c86e3c6d0878d39a84ab6e6ae987d093dc479e96a627d9446cf854abc9dde3a0` |
| `noise-hypernetworks-arxiv-2508.09968.pdf` | already present | `b14d6875a1511455848f912d438e8e79577194432e3d783e4914929fb8c69497` |
| `structured-diffusion-arxiv-2212.05032.pdf` | downloaded | `2204a93d53fc62a99bd031adccecca2faada2f49a9b548e4d236c5f811c367b5` |
| `syngen-arxiv-2306.08877.pdf` | downloaded | `82295c391085e78a9a06560d44dc4a2dd9f8faf9a0633836ca9363ca3840bf0e` |
| `divide-and-bind-arxiv-2307.10864.pdf` | downloaded | `93b376335ec917976fcadb8c810cbd84b320a88c0c1da353a9cf19a99da9dea6` |
| `initno-arxiv-2404.04650.pdf` | downloaded | `6de8cbc3d8adb7de87cb8bada46e22459f3c53ff0945041660a14855d646fca5` |
| `golden-noise-arxiv-2411.09502.pdf` | downloaded | `e005f2648779531f7d70b4344d8969f9644e42f5d47ca9c3b599bfeac2dbddc1` |
| `lens-arxiv-2605.07253.pdf` | downloaded | `1475c890ed0682030abc43069e4b964ba597a0bcd2545b53435f57a27ad71736` |
| `noise-projection-arxiv-2510.14526.pdf` | downloaded | `75fa28ba8305243d1fbc34fe631c579fedfccf8df4d1d92574ac118a5872e121` |
| `a-star-arxiv-2306.14544.pdf` | downloaded | `acba1c10649fc31c0e4581ae81962f8564e969babcc95ce841e18ef35ba1e94b` |
| `conform-arxiv-2312.06059.pdf` | downloaded | `45106709644b6a96a62262ea62f3b57a9789949335373d37634761f2016048e9` |
| `predicated-diffusion-arxiv-2311.16117.pdf` | downloaded | `02a519443f4fcfc12cf1eaf2c9214f7222bebd3481283227587dd10a65a2c199` |
| `attention-refocusing-arxiv-2306.05427.pdf` | downloaded | `2f6842193032bd96894a96c62860250f40a0919bede36d2c06b65f8e3a1a2540` |
| `bounded-attention-arxiv-2403.16990.pdf` | downloaded | `a1af77054aabec1d4b4643e74707deeb63a28960afff209d6f9ce532f99011cd` |
| `object-attribute-binding-arxiv-2404.13766.pdf` | downloaded | `18959d9aaaee6ba1c241d19aa2e8b2947ae1d546a4af566932443e3aa4956612` |
| `tsam-arxiv-2411.15236.pdf` | downloaded | `34eb7771cc6dcb47bfb5759251f1013eafadeaa5c654696f9fef6054be0f7a43` |
| `tokencompose-arxiv-2312.03626.pdf` | downloaded | `5bfff2a177ee9fee8800a7a9f1bfb7192a38aa8ad50b34c9e516fc74d1045ef8` |
| `optiprune-arxiv-2507.00789.pdf` | downloaded | `45073e1aa22613ea918ef354cd5573a39f93fa31906586c0e76aa3b676475bb4` |

First-page text of each new PDF was checked against the title used above. The older `research/literature/papers/manifest.json` was not rewritten.

## Search limit

This was a targeted search on 2026-11-22 of arXiv abstract pages, PDFs, GitHub repository metadata, default-branch trees, the LENS project page, and the LENS source files named above. It was not a full systematic review. Prompt-to-Prompt and other general attention-control papers were not re-read in this pass. No project metric was computed.
