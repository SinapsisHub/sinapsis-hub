---
name: sinapsis-run-debug
description: Run and troubleshoot Sinapsis workflows locally or through authorized API backends. Use for invalid configurations, missing Templates, package conflicts, CPU/GPU or CUDA memory errors, model lifecycle issues, timeouts and failed jobs.
---

# Run and debug Sinapsis

1. Identify the actual execution backend, exact environment, installed versions, complete error and smallest reproducible case. Do not assume `sinx` is local. Use MCP `get_runtime_environment` for a trusted local server, or inspect the project environment directly.
2. Locate the failure stage: installation, discovery, canonical schema validation, packet handoff, backend initialization, execution, transport, or remote authorization. Read [diagnostic playbook](references/debug.md).
3. Use version-matched catalogue docs and the installed implementation. Inspect actual Template names, attributes, dependency graph and received/produced packets. If Cloud, retrieve permitted status/results by explicit job ID; do not confuse local history with all remote jobs.
4. Make one evidence-backed change. For CUDA/OOM examine hardware, model precision, batch, repeated loading and retained references; for timeouts distinguish connect, read, queue and backend execution; for Pydantic errors inspect the actual validation path. Avoid broad upgrades or unrelated refactors.
5. Validate and rerun the smallest representative input only with authorization. Use the explicit backend. Inspect actual output semantics. Never run Cloud jobs or cancel jobs without user permission.
6. Report cause, fix, validation evidence and remaining limitations. Redact credentials, sensitive data and private URLs from shared diagnostics. Never circumvent permissions, private package access or resource limits.

For MCP, use `validate_api_agent` / `get_api_job_status` / `get_api_job_result` for Local API jobs, and the Cloud-specific tools for Cloud jobs. Results are bounded summaries, not raw artifacts. Do not retry a timed-out remote submission until you check whether it was accepted.
