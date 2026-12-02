# Specialist run inventory

Snapshot: 2026-11-19, approximately 14:43 local (UTC+03:30). This is an inventory of the 93 *other* specialist transcript IDs present in the current conversation directory; this inventory worker is excluded. The five concurrent 14:41 assignments were still producing transcript activity or had no terminal record in the snapshot, but live process state was not independently available. Counts may change while agents work.

## How to interpret the statuses

- **72 completed**: transcript contains `turn_ended` with status `success`. This is a successful agent turn, not proof that its entire research objective or real GPU work succeeded.
- **16 error-ended**: transcript contains `turn_ended` with status `error`; 9 say repeated connection failure, 4 say API rate limit, and 3 say HTTP 402 credit/limit. These are errors in the **last recorded turn**. Several IDs were resumed, and a prior turn may have successfully delivered work. They must not be equated with an empty worktree.
- **5 unknown / active at snapshot**: no terminal event observed. They were newly assigned at 14:41; absence of an ending alone does not prove running, failure, interruption or cancellation. Ask the parent task manager for live notifications and wait for their result. **No separate live-running, cancelled or terminated count is asserted.**
- Full UUIDs are transcript IDs; short titles below are the assignment's specialist/workstream names, not necessarily the framework's `subagent_type`. Times listed are dispatch/request times evidenced by the transcript, not inferred end times. Status applies to the last recorded turn in that ID, not all previous resumptions. Transcript events are observational snapshots and do not independently prove current process state.
- Parent transcript contains `Task` dispatches and continuation messages; no structured `task_notification`, `task_id`, `agent_id`, or `TaskOutput` records were found by focused search. Current task notifications beyond persisted transcript are not directly exposed to this worker. Transcript IDs therefore provide the reliable unit of enumeration, not a claim to have audited every possible nonpersisted invocation.

## Follow-up after snapshot (14:45 local)

Completion notifications confirm that the teacher recovery (`09ccf0ab-210e-4776-9845-d1bb04e29f02`) and experiment-matrix (`62c0c6f4-9cd1-40cb-ad97-281001e370b4`) assignments finished successfully. The five-path notebook (`b00dbc14-2ab8-4763-ba6a-27fe94771235`) and evaluation notebook (`beadcee3-9be8-40f8-9a44-5e33433f939b`) assignments also finished successfully. The mapper hardening assignment (`3514e02d-70fc-4327-ac24-bc73188dc63d`) subsequently finished successfully, reporting 85 local CPU regression tests and resume support; Kaggle execution remained unverified at that point. All five originally unknown assignments have now returned successful notifications. New follow-up assignments are separate turns; do not infer their current status. The counts in this report remain the original time-stamped transcript snapshot, not current aggregate counts.

The teacher follow-up checked 45 intact shard records, 582 missing, matching original embedded source and recorded provenance. Its CPU teacher regression reported 50 passed and 12 skipped; the initially failing shared-storage fixture was corrected before that successful run. The pair interrupted at point 25 must restart from its initial latent; intermediate snapshots are not optimizer checkpoints. A separate continuation bundle and source/output hash inventory were prepared at `artifacts/teacher_shard1_resume_prepared/` and `artifacts/teacher_shard1_resume_provenance/`; the expected Kaggle input mount must still be verified on the provider before executing it.

## Unknown at snapshot — 5

All dispatched around 14:41 local; current task state and later results must be checked rather than inferred.

- `09ccf0ab-210e-4776-9845-d1bb04e29f02` — teacher shard-1 failure recovery and resume.
- `62c0c6f4-9cd1-40cb-ad97-281001e370b4` — future GPU experiment/run matrix.
- `3514e02d-70fc-4327-ac24-bc73188dc63d` — mapper checkpoint/resume and notebook hardening.
- `b00dbc14-2ab8-4763-ba6a-27fe94771235` — five-path notebook builder.
- `beadcee3-9be8-40f8-9a44-5e33433f939b` — held-out/VQA/FID notebook robustness.

## Error-ended — 16

### Repeated connection failure — 9

All initial requests below were at approximately 12:49 local. Partial files may exist; completion is not established by their existence.

- `3b34a5a1-2d12-413f-880a-fe4a61e73353` — research plotting and vector figures.
- `714ef464-c366-48e5-be2a-6f22be796b2d` — mapper reproducibility, TensorBoard and lockfile.
- `ca524c39-c262-404d-971f-d3165af8ce2d` — Path 3 adaptive refinement.
- `f1a0d16f-c15f-4c87-9b58-9d2212f41ac2` — Path 1 semantic routing.
- `a99bf2c9-06b4-4aec-aa5e-9e77618d3066` — five path reports.
- `f2497d54-4867-4cbb-bd48-173f6050b013` — open-reference PDF inventory.
- `67b5494b-a948-49a8-91e0-2f8a8bc588c2` — Path 4 geometry and trust-region mapper.
- `ab0fb902-f8b5-4014-b943-bbefdb3c12d0` — Path 5 stochastic mixture mapper.
- `3255fd40-52c4-446f-9923-fca6a3ef93c4` — Path 2 multiscale mapper.

### HTTP 402 account/credit limit — 4

- `37ba58fc-ed68-425f-a999-f71e4f2d3a52` — monitor joint/sequential GPU diagnostics; request 12:25. Error, but independently retrieved diagnostic results are documented in `research/notes/kaggle-execution-log.md`.
- `76c36ed8-7af6-4d8b-95d2-e8567b9ecbe1` — token sidecar and routing Kaggle staging; request 12:29. Artifact completeness not independently established by this inventory.
- `b99a259d-0caf-47af-b0d1-02e224eb9c54` — held-out/VQA Kaggle builder; request 12:30. Later specialist work exists; current active evaluation-notebook worker is separately listed above.
- `5b6479ca-8e92-472e-8838-c08fc69b5ce3` — real teacher workflow, then resumed sharding follow-up; initial 09:40, resumed 09:45. Error in follow-up after source edits; later bounded split integration and independent reviews exist, but do not establish real-data or GPU correctness.

### API rate limit — 3

- `5355971c-27f0-4bf3-aa96-15a34f8e16a7` — independent teacher generation audit, requested 12:16; ended before delivering final audit. A later independent audit `68714fe9-73ff-4471-8e3f-99029220353c` is a separate completed effort.
- `9aa9f689-d5c2-48e2-8436-3a481544d4da` — results aggregation and bounded-audit follow-up, initial 09:39, resumed 09:43; follow-up edited `src/main_results.py` and ended before a final result.
- `9f8e2a0c-2843-4893-a2cd-8f506f2cb52d` — geometry loss, then geometry sweep integration, initial 09:42 and resumed 09:44; last turn rate-limited after edits and a regression-test invocation. The parent explicitly identified the sweep as interrupted; see independent tests below.

## Completed — 72

The title is a compact description of its requested work; success refers only to its recorded final turn.

- `4a6f3a65-62e7-4ca1-8e03-950a2ff06105` — controlled upstream/adapter diagnostic, 14:29.
- `e4cc4540-ca01-4ab9-844d-48b567e273df` — isolated TensorBoard environment, 14:27.
- `2992d36d-048a-4f7d-9144-a29ad5ccfd9c` — clone original teacher notebook for resume, 14:27.
- `68714fe9-73ff-4471-8e3f-99029220353c` — independent upstream teacher audit, 14:27.
- `200adf11-a1be-4c40-9f99-472e0e820bc7` — Path 2–5 protocol corrections, 14:21.
- `c34536d7-a365-4861-a6c4-437521bf8750` — held-out provenance compatibility, 14:21.
- `6e6969ef-3f38-49b1-9924-e17e0d265dec` — teacher timing integration, 14:18.
- `7cddd9bf-17dc-443c-81ab-4abf3576c46c` — teacher/mapper pipeline audit, 14:18.
- `d8c45dd1-6a06-4343-ad18-3dcfddc515f5` — five-path code/report audit, 14:18.
- `b5be1069-4b53-40fd-89df-012c17e9a7ca` — references and PDF follow-up, 14:18.
- `b002b75c-3b8e-4948-9208-b8af23f5d0a9` — teacher end-to-end timing, 12:31.
- `b26e01ce-d274-4416-8da9-df8f7c608d97` — held-out image generation pipeline, 12:22.
- `b92a573a-7a36-4b8c-9c23-f288b2f27f4b` — token-routed residual mapper, 12:22.
- `d82fbf26-51ac-45a3-a586-702fb9d1d849` — approved bounded split integration, 12:11.
- `74eb16b4-7f2e-4c21-84c2-e8ad332d1fa7` — teacher-to-mapper Kaggle workflow, 12:11.
- `fa8d9e1d-9e8d-4c3e-8ac2-22b2fba42f0a` — Section 8 research planning, 12:12.
- `7516b2ba-e9aa-4fe9-9031-43a67b578142` — diagnose dropout replacement, 11:01.
- `7ae7efa2-8ffe-4e7f-8179-9a99233aa2ff` — practical automated split, 09:42.
- `ff8de5d6-367e-40d6-8299-6dfe69c62f96` — production FID backend, 09:43.
- `ed175060-e1fa-45ef-911c-502af650d0af` — mapper sweeps and real-data adapter, initial 09:39.
- `aa296cce-9434-4430-b0ae-dc8f70409158` — five report layouts and page sizing, initial 09:39.
- `58801110-27f8-4030-ab30-700a70373872` — Section 8 hypotheses and literature, 09:39.
- `d3c8ac8d-4a82-4eca-ad33-8f2596650bbc` — Kaggle quota/concurrency review, 09:39.
- `c5e5ebaf-4649-4425-8825-98c87056f991` — ReNO Kaggle diagnostic bundle, 08:06.
- `c299aa1c-69f1-461e-837f-851446267da8` — four-reward input staging, 07:44.
- `6c24cbef-2351-48ed-9325-b14d1beaeeb5` — VQA compatibility diagnostic notebook, initial 07:34.
- `3833491c-f6c9-4c10-ac8a-6f4772760a67` — four-reward diagnostic preparation, 07:34.
- `cdbbf9a0-3da9-4ad8-8132-f16f95431234` — SD-Turbo and PickScore license review, 07:34.
- `0483808d-9576-4372-a35c-099c582e80e9` — joint/sequential diagnostic comparator, 07:22.
- `925d6bd7-e1fc-4682-8850-f9b5e8f42961` — SD-Turbo GPU-smoke notebook, 07:24.
- `cea9cac4-0064-4ee5-bc39-d5614707bad0` — Kaggle CLI and quota operations, 07:24.
- `1981c488-22f8-4015-867a-aaa70b4cb31a` — pilot readiness independent audit, 07:22.
- `e04dc2a9-1e95-4ce7-83d6-388525fd5b7e` — common report and independent audit follow-up, initial 07:04.
- `f7fa1bba-9446-4335-aaaa-8db37b9c8d5f` — local model constructor injection, 07:17.
- `8de68622-23e7-4d3b-b95c-b1d925b2c9a4` — Kaggle pilot and compute plan, 07:17.
- `277c6d80-32bd-4d6a-a363-f72b71446f60` — independent report audit, 07:17.
- `c27db2ec-1057-4a28-8aae-7e014fc0e5b5` — teacher interchange and audit fixes, initial 06:59.
- `380d07bb-51a4-434b-84f1-09f7854e5d08` — teacher scorer/device guards, 07:04.
- `e20cd03b-d4f8-4260-bb57-716ab6cf582a` — independent teacher interchange audit, 07:04.
- `ebe097e1-87a0-4275-b2c3-168e72d3f15a` — independent bounded-review sampling audit, 06:59.
- `da38d4c2-02d2-4715-b70b-fbc1f6bb9d80` — independent teacher semantics audit, 06:59.
- `a50ecfb1-9cdc-4cc5-9c15-261de77a6276` — bounded-review queue and sampling, 06:55.
- `52498c62-de73-47bb-a758-66a87bac3ac8` — pilot GPU telemetry, 04:17.
- `1bb31de9-9c34-4f16-8be7-4c69ca6552b2` — split-review feasibility design, 04:17.
- `b1f352cf-a0e9-4e68-ab80-a474c3b364a8` — FID evaluation primitives, 04:14.
- `603015cb-8b0f-426c-869f-fb0311ff0ea8` — semantic review and split freeze, 04:10.
- `033f9d9e-9519-4856-9a74-e0e96f84c5bd` — ReNO dependency provenance, 04:09.
- `9620528b-1e9a-4785-aa2c-b5f7c80fb6e2` — official VQA adapter, 04:09.
- `59d3bc33-9b52-433f-8fca-9321159b0ede` — outcome-blind semantic split review, 04:10.
- `2e4dec27-f4a7-4313-9736-4dfd3e6802bb` — independent candidate split audit, 04:07.
- `81abf822-8e10-4e27-8ff6-129c5fe91649` — ReNO loader readiness, 04:06.
- `a18b17b2-60d7-4483-9737-78a923710496` — paired evaluation primitives, 04:05.
- `965b9895-d657-4f54-bceb-1edbb931944e` — prompt manifest normalization/provenance, 04:02.
- `36997ff8-54ad-4b2e-9f7d-e374e751be31` — Kaggle workflow infrastructure, 04:03.
- `55413cb3-e429-42bb-ad07-4169d2e9d717` — faithful ReNO teacher/pilot preparation, 03:57.
- `5a583fe3-912d-44a1-b5a5-99eb657c31f7` — draft split independent audit, 04:01.
- `82c5e4e6-3c08-4725-b052-4c80e5e05cd9` — five report layout prototypes, 03:57.
- `ed66fffc-3beb-4aef-b472-8aecfdb8a21b` — T2I prompt manifest pipeline, 03:57.
- `17e0d240-c76b-4c3f-a19e-5f14d7d2cd80` — M1/M2/M3 mapper implementations, 03:57.
- `c6783e74-4beb-4687-8273-19ec1c88ec7c` — primary literature and hypotheses, 03:52.
- `26cb3356-b3e0-4ca2-9a7b-269b4ae7e0b3` — split and evaluation design, 03:52.
- `c84efaab-65cb-4793-bc2d-eac339cedf75` — project readiness audit, 03:52.
- `6ade5764-d602-4a97-8d22-5cc8dbe14e45` — report template survey, 03:52.
- `98c78410-1206-4b64-8bc2-d5383e0d186c` — initial implementation readiness audit, 02:45.
- `a330b8e1-2655-4747-a45f-a2dc4d4ffb2b` — scientific validity audit, 02:43.
- `29048264-a6be-4502-8c47-47b2c1cf26b0` — M1/M2/M3 resource-aware protocol, 02:41.
- `297feb59-ce44-409b-9195-a1b6cb1a9a44` — full ReNO memory feasibility, 02:37.
- `7c834613-3842-4bac-a9f2-3df24335ae60` — OpenGAN protocol review, 01:48; later determined irrelevant to intended project.
- `6120cdfa-cdbb-4f51-9316-f61a728673ff` — OpenGAN implementation audit, 01:48; irrelevant candidate.
- `6997ed53-1fee-4c43-9092-3f41833e82b8` — OpenGAN research framing, 01:48; irrelevant candidate.
- `6db5ac8e-1436-468c-bae8-ff45e8da3802` — OpenGAN resource review, 01:48; irrelevant candidate.
- `b1c0773d-e55d-4544-8a15-2516fcd3dcd0` — OpenGAN report/artifact audit, 01:48; irrelevant candidate.

## Reconciliation and independent verification

- **Geometry partial work:** the parent recorded an API rate-limit interruption in the resumed `9f8e2a0c` sweep. Current `src/m1_geometry_sweep.py` and tests exist. Independently on 2026-11-19 at 14:42 local, `python -m pytest -q tests/test_m1_geometry_loss.py tests/test_m1_geometry_sweep.py` gave **20 passed**. This verifies only the current synthetic CPU tests, not the interrupted specialist's final reporting, a real dataset, GPU performance or scientific result.
- **Results/plotting partial work:** `src/main_results.py`, `src/research_plotting.py`, and corresponding tests exist. Independently at 14:43 local, `python -m pytest -q tests/test_research_plotting.py tests/test_main_results.py` gave **44 passed**. This does not prove real metrics exist, complete the unreported specialists' full specifications, or verify diagrams against actual results.
- **Paths 1–5:** nine connection failures include the original individual path/report/reference workers. A distinct later worker `200adf11` reported completing prioritized Path 2–5 corrections with 38 synthetic CPU tests, and `d8c45dd1` reported an audit; these later successes do not prove all original requirements, model training or research hypotheses. The current notebook builder is a separate, not-yet-terminal assignment.
- **TensorBoard:** `714ef464` ended on connection failure, but later `e4cc4540` reported a real event round-trip in an isolated environment and 564 passed/16 skipped for the then-current full local suite. That was the worker's reported run, not independently rerun for this inventory; it does not validate Kaggle/GPU. The worker also reported replacing the project `.venv`; global Python was not changed.
- **Teacher and GPU:** `5355971c`, `5b6479ca` and `37ba58fc` error-ended; later successful work includes the independent audit in `research/notes/real-teacher-independent-audit.md` and a local controlled upstream diagnostic notebook (`4a6f3a65`, reported 55 CPU tests). The execution log documents joint v9/sequential v4 one-point completion but **failed** numerical equivalence gates; a submitted job or `COMPLETE` does not prove faithful upstream trajectory. The audit documents historical notebook/provenance mismatches. A later held-out worker `c34536d7` reported a tested split-specific provenance fix; real artifacts remain unverified, so do not treat the audit's older held-out blocker as necessarily unchanged code.
- **Active shard evidence:** the 14:41 assignment reports shard 1 as Kaggle ERROR and shard 0 as running; this inventory did not independently query the provider or validate the download. Treat both as time-stamped reports, not current provider state. Do not overwrite recovered records or rebuild from changed source for resume without checking identity and provenance.
- **No implied full verification:** most successful entries have not been individually rerun here. CPU toy tests, source inspection, an existing notebook, or an agent's successful turn cannot establish completed 50-point real trajectories, validated datasets, trained mappers, official VQA/FID, or final scientific results.

## Recommended follow-up

1. Parent should collect the five pending specialist notifications and refresh this snapshot; do not cancel or relaunch them solely for missing transcript endings.
2. For error-ended runs, compare current artifacts with their exact task requirements and later workers' work before reassigning. Especially audit token-sidecar staging, plotting/diagram completeness, bounded-audit integration, and full Path 1–5 protocols rather than overwriting files.
3. Preserve and validate actual shard outputs and original embedded code/provenance before any resume. Recheck Kaggle status and available quota separately; avoid assuming an active job or its progress from an old report.
4. Independently test the combined final worktree after concurrent workers stop editing, then validate a real teacher trajectory and controlled paired GPU comparison before scaling. Keep the failed one-point joint/sequential equivalence result and all unresolved reproducibility limitations visible.
