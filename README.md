# Research Project Workspace

A dedicated local repository for research sources and notes, implementation, notebooks, configurations, reports, experiment metadata, and generated artifacts.

## Current status

This repository is initialized, but the research question, dataset, method, and deliverables have not yet been provided. No research-specific design, compute estimate, experiment, GPU reservation, or result has been assumed or started. Treat all estimates as pending project details.

## Layout

- `.cursor/agents/` — specialist role definitions and guardrails.
- `research/literature/` — source records and literature review material.
- `research/notes/` — research brief, decisions, hypotheses, and evaluation notes.
- `data/raw/`, `data/processed/` — local data locations; data are ignored by Git by default.
- `notebooks/` — explanatory, reproducible experiment notebooks.
- `src/`, `tests/` — reusable implementation and automated tests.
- `configs/` — versioned experiment configurations without secrets.
- `reports/` — LaTeX sources, figures, and tables.
- `experiments/logs/`, `artifacts/` — generated outputs; ignored by Git by default.

## Operating gates

1. **Scope** — record the research question, hypotheses, dataset/source and size, methods, comparisons, metrics, and deliverables in `research/PROJECT_BRIEF.md`.
2. **Design and resources** — review the protocol and data handling; estimate compute, runtime, storage, and cost range from stated assumptions. Do not reserve remote compute at this stage.
3. **Local verification** — create a small synthetic-data smoke test and run it locally. Label its outputs as synthetic/software checks, never as research evidence.
4. **Remote execution** — only after the user approves a specific cost/resource plan and provides an authorized credential mechanism. Keep credentials out of files, notebooks, outputs, and Git history. Verify the remote instance and stop/terminate it according to the approved plan.
5. **Evaluation and reporting** — preserve configs, seeds, environment, code revision, logs, metrics, and figure provenance; independently evaluate claims before reporting them.

## Compute planning

Use `research/notes/compute-estimation-template.md` only after the project brief and protocol are defined. Record measured workload assumptions, candidate instances, rate sources, runtime/storage/cost ranges, and an explicit spending cap. Credentials alone do not authorize spending; do not reserve any instance without approval of the exact plan.

## Independent idea generation

If access to xAI/Grok, Google/Gemini, OpenAI/ChatGPT, or Anthropic models becomes available, query each separately with the same research brief and constraints. Archive provider/model identifier, date, prompt, and raw response where permitted. Compare proposals against predeclared criteria (novelty, testability, feasibility, validity, and resource needs); record individual scores, rationale, disagreements, and a transparent aggregate vote. Model suggestions are brainstorming, not evidence; verify citations and claims independently.

## Specialist roles

See `.cursor/agents/` for the researcher, ML engineer, implementation engineer, report styler, and evaluator charters. These are project role instructions; provider/API access and remote execution are not implied by their presence.
