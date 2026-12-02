# Independent model-provider ideas status

**Checked:** 2026-11-19 after receiving the complete assignment.

## Provider availability

- **xAI / Grok:** No direct provider integration/API tool in the active Cursor tool catalog. No user-provided endpoint/key, and none was requested or used.
- **Google / Gemini:** No direct provider integration/API tool in the active catalog. No separate response obtained.
- **Anthropic:** No direct provider integration/API tool in the active catalog. No separate response obtained.
- **OpenAI / ChatGPT:** Current assistant runs on OpenAI technology; this assistant's response is the primary agent's work, not an independently sampled second OpenAI response. There is no separate ChatGPT API endpoint exposed here for a discrete independent query.
- **Cursor specialist agents:** Researcher, ML Engineer, Evaluator, and Implementation Engineer locally reviewed parts of research framing/resource feasibility/validity/code readiness. These are within the current agent environment and **not** separate external-provider model outputs. Do not label them Grok/Gemini/OpenAI/Anthropic votes.

## What is honestly available

The current assistant can continue transparent local synthesis based on primary sources and specialist subagent analyses. No cross-provider vote/score matrix exists because only one externally attributable system is available, and using multiple subagents from that system would not satisfy cross-provider independence. Do not invent missing provider opinions or fill a score table with hypothetical answers.

## Next action if access becomes available

Use the common prompt and predeclared rubric in `research/notes/idea-voting-protocol.md` separately against each accessible endpoint. Record exact provider/model identifier and date, prompt, full response if retention is allowed, independently verify claims/citations, score novelty/testability/validity/feasibility/resource fit, and report missing providers explicitly. Never send credentials or private data in prompts.
