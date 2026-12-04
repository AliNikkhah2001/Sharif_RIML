# Kaggle 403 edge block (2026-12-03T14:08:59.258368+00:00)

Egress IP seen: `141.227.131.247` (datacenter-like).  
`https://www.kaggle.com/` and Kernels API return **HTTP 403 Forbidden** for CLI, curl, and Cursor browser.

Impact: cannot poll/push/download gate status until egress changes (residential VPN / different network).

Last known state before block:
- cyrus `reno-short-multireward-gate-v1` **QUEUED** (v5 hardened notebook)
- meysam gate **QUEUED** (may be pre-v5); v5 push blocked by max batch sessions earlier

Monitors should be restarted after connectivity returns.
