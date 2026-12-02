# Kaggle GPU QUEUED diagnosis (2026-12-02)

## Hard lesson (remember forever)
**Kaggle notebook (`kernel_type: notebook`) pushes only upload the `.ipynb`.** Sibling `.py` files in the folder are NOT on the kernel. Always either:
1. embed sources inside notebook cells, or
2. ship code as a **dataset** and mount it, or
3. use a **script** kernel with all files listed.

Private notebooks are invisible to other logins → look “nonexistent” unless owner-authenticated or public.

## What `NvidiaTeslaT4` means now
After P100 retirement (2026-09), free GPU shape is **GPU T4 x2**. Metadata `machine_shape: NvidiaTeslaT4` is that dual-T4 machine — there is no separate free “single T4” vs “multi GPU plan” toggle for us. UI “GPU T4 x2” ≠ us accidentally submitting two different plans.

## Evidence on our accounts
| Check | Result |
|---|---|
| GPU quota | 30.00h remaining both meysam + cyrus (0.00h used) |
| Primary/secondary GPU | 0.00h remaining until 2026-12-05 — cannot A/B schedule on established accounts today |
| CPU session | Cyrus `tertiary-cpu-smoke-v1` **COMPLETE** (proves API push + scheduler path works for CPU) |
| GPU longrun | Both accounts **QUEUED**, `failureMessage: null`/empty, empty logs |
| A/B minimal smoke | Deleted meysam longrun → pushed 1-cell `gpu-queue-smoke-v1` (`enable_gpu`, `NvidiaTeslaT4`) → still **QUEUED** within minutes. Rules out notebook size/deps as the cause. |
| Batch GPU cap | Hit `Maximum batch GPU session count of 2` when 2 GPU commits existed |
| Public page | Notebooks exist; Logs show Queued… / Accelerator GPU T4 x2 |
| REST status | `{"status":"queued","failureMessage":"","hasFailureMessage":false}` — no actionable error string |

## Smoking-gun evidence (2026-12-02 evening)
User opened smoke in **Edit** (interactive) after phone verify and saw:

> Waiting for the next available notebook. Your position in the queue is **1377**.

That is **platform T4 x2 capacity / user volume**, not VPN, not dual GPU plans, not our notebook, not missing phone verify.

## Likely causes (ranked)
1. **T4 x2 capacity / global queue depth** — interactive position **1377**; batch CLI also QUEUED with empty `failureMessage`. Matches Nov–Dec Product Feedback (hours–20h+).
2. **Concurrent batch GPU slots** — max ~2 per account; keep **one** job per account so we don’t double-wait.
3. **Batch vs interactive** — interactive at least shows a real queue; batch may look “stuck” with no position. Prefer one interactive wait **or** one batch smoke, not both fighting for the same account slots.
4. **VPN/IP** — **downgraded**; queue depth 1377 is capacity, not geo block.
5. **Not** single+multi GPU plans — free tier is only **GPU T4 x2**.
6. ~~Phone verification~~ — **ruled out** (user confirmed both verified).

## Best operational path (phone verify DONE; interactive queue **1377**)
1. **Stay in that interactive queue** — cancel/resubmit resets you to the back. Position 1377 is capacity drain, not a bug in our code.
2. Prefer **one** interactive wait on one account; don’t also thrash batch CLI on the same account. Second account can keep a parallel lottery ticket if desired.
3. When the session starts: smoke → then load **self-contained** gate/longrun (embed `.py` in `.ipynb`). Checkpoints → dataset. Browser+caffeinate is only for surviving the *wait*, not for a 10h train tab.
4. VPN will not skip a 1377-deep T4 queue.
5. First GPU work once live: `kaggle_short_reno_gate` (self-contained) per `research/notes/equal_cat_scarce_gpu_plan_2026-12-02.md` — not 10h clear-feat before noun gate.
6. MCP = one OAuth identity; meysam/cyrus via `kaggle_as.sh`.

## Why MCP wasn’t bound to the two new accounts
MCP `authorize` / `mcp_auth` links Cursor to a single Kaggle user via OAuth, not via API-key files. Binding meysam + cyrus would require each account to complete that OAuth in a client that supports multi-account MCP (Cursor’s `user-kaggle` does not). API-key slots via `kaggle_as.sh` are the correct control plane for those two.
