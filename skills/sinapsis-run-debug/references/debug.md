# Diagnostic playbook

| Symptom | First check |
| --- | --- |
| Missing dependency | Target interpreter, installed distribution version, declared extras and package index access |
| Template not found | Class name, distribution, lazy export, selected environment and registered vs installed version |
| Pydantic/graph error | Canonical builder error path, actual attributes, `class_name`, `template_name` and `template_input` |
| Empty downstream output | Upstream packet modality, annotations, branch copy semantics and empty-container behavior |
| CUDA unavailable | Actual backend build, driver/device availability, supported model and configured device |
| OOM | Model size, precision, input resolution/batch, repeated model loads and retained tensors; distinguish GPU from host RAM |
| Slow inference | Separate initialization, inference, preprocessing, transfer and serialization; measure before optimizing |
| Timeout | Determine connect, read, queue, inference or cancellation stage; check idempotency before retrying |
| 401/403 | Intended account/profile, key scopes, team permissions; do not expose or bypass credentials |
| Remote-only failure | Worker dependency/runtime, model/artifact accessibility, UDT encoding and actual input contract |

Documented local commands:

```bash
uv tree
uv run sinx-venv templates show-all --names-only
uv run sinx-venv templates example-config TemplateName --output json
uv run sinx-venv jobs run agent.yaml
```

Documented API-backed job commands (`sinx-cloud` or `sinx-api`):

```bash
sinx-cloud jobs status JOB_ID
sinx-cloud jobs result JOB_ID
sinx-cloud jobs stream JOB_ID
```

Streaming can be long-running; use appropriate bounds and avoid leaking outputs. Do not assume a Cloud job status model matches a Local API one. The CLI's `jobs list` is local history. Do not retry a submission automatically when its result is ambiguous; check whether a job was created. Do not claim an operation succeeded solely because a subprocess returned zero. For local debug use the canonical runtime, not a guessed replacement schema or fake backend. See https://docs.sinapsis.tech/docs/latest/reference for version-sensitive references.
