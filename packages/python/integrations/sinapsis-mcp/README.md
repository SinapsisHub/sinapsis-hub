# Sinapsis MCP

A Python 3.13+ Model Context Protocol server for external developers using Sinapsis. Discover published Templates before installing them, use the actual installed runtime to inspect and validate Agents, and execute through an explicitly selected backend. Public catalogue discovery does not require an account or installed Template packages. See the [AI-assistant setup guide](https://github.com/SinapsisHub/sinapsis-hub/blob/main/docs/ai-assistants/README.md) for Agent Skills and MCP client setup.

## Install

Requires Python 3.13+. With [uv](https://docs.astral.sh/uv/), run the public discovery server directly from PyPI:

```bash
uvx --python 3.13 sinapsis-mcp
```

Alternatively, install the command in a persistent tool environment:

```bash
uv tool install --python 3.13 sinapsis-mcp
sinapsis-mcp --help
```

Alternatively, in an activated Python 3.13+ virtual environment:

```bash
python -m pip install sinapsis-mcp
```

For stdio, configure the MCP client to launch the command; the server reads protocol messages from stdin.

### Choose the features you need

| Extra | Features | Activation |
|---|---|---|
| None | Public catalogue and documentation discovery | Default stdio |
| `local` | Installed Template inspection, Agent validation and optional direct execution | `--local` |
| `cloud` | Authenticated Cloud registry and job operations | `--cloud` |
| `api` | Local API validation and job operations | `--local-api` |
| `http` | Self-hosted Streamable HTTP for public discovery | `--transport streamable-http` |

For local inspection and execution, install the package in the **target project's environment**, not an isolated tool environment:

```bash
uv add --dev 'sinapsis-mcp[local]'
uv run sinapsis-mcp --local --project-dir "$PWD"
```

Combine extras as needed, for example `uv add --dev 'sinapsis-mcp[local,cloud,api]'`. The Cloud and Local API extras require the Sinapsis SDK 1.1+ (below 2.0). The server uses the official MCP Python SDK v2; its HTTP discovery transport is compatible with modern and legacy protocol clients supported by that SDK.

## Tools

| Category | Tools | Opt-in |
|---|---|---|
| Discovery | `search_templates`, `get_template`, `list_packages`, `search_documentation`, `get_documentation` | Default; public docs API |
| Discovery | `search_registry`, `search_registry_filters`, `get_registry_template`, `list_registry_packages` | `--cloud`; SDK identity |
| Development | `get_runtime_environment`, `list_installed_templates`, `inspect_local_template`, `list_installed_examples`, `get_installed_example`, `validate_agent` | `--local` |
| Development | `validate_api_agent` | `--local-api` |
| Execution | `get_cloud_job_status`, `get_cloud_job_result` | `--cloud` |
| Execution | `run_cloud_agent`, `cancel_cloud_job` | `--cloud --execution` |
| Execution | `get_api_job_status`, `get_api_job_result` | `--local-api` |
| Execution | `run_api_agent`, `cancel_api_job` | `--local-api --execution` |
| Execution | `run_local_agent` | `--local --execution` |

Public search uses the existing documentation API; Cloud uses `TemplatesResource` including `search_registry(filters, limit, offset)`. Use registry filters matching the [OpenAPI contract](https://api.sinapsis.tech/openapi.json). Catalogue records preserve upstream JSON. Cloud catalogue tools target `latest`; authenticated historical-version lookups are not exposed through MCP. Use returned schemas, versions, package information and existing example files, and verify installed schemas before execution.

Local discovery uses `sinapsis.templates`, `make_example_template_config` and `AttributesBaseModel.model_json_schema()` in the target interpreter. Example tools read only recorded YAML under installed `configs/` directories; editable/source installs may not record them in wheel metadata. Use the version-matched source when this occurs. Remote example configuration retrieval is limited to the metadata returned by the API.

Direct execution invokes the native `generic_agent_builder`. Local API validation uses `client.agents.validate`, and submission uses the resulting canonical schema. Cloud submission uses `client.jobs.submit`. Outputs are bounded text and packet-count summaries, not full binary payloads. Cloud results use live output or the SDK's recent archive fallback. Use the CLI or SDK for full results, raw logs and artifact downloads.

## Run modes and security

```bash
# From a project with the local extra installed
uv run sinapsis-mcp --local --project-dir "$PWD"

# Standalone API-backed servers with the SDK configured
uvx --python 3.13 --from 'sinapsis-mcp[cloud]' sinapsis-mcp --cloud
uvx --python 3.13 --from 'sinapsis-mcp[api]' sinapsis-mcp --local-api

# From a trusted project with all three stdio extras installed
uv run sinapsis-mcp --local --cloud --local-api --execution --project-dir "$PWD"

# Self-hosted public discovery
uvx --python 3.13 --from 'sinapsis-mcp[http]' sinapsis-mcp --transport streamable-http --port 8000
```

Set `--project-dir` to the intended project and `--local-timeout` for a trusted operation deadline. Local/SDK imports and execution run in a child process; child stdout/stderr cannot corrupt MCP framing. This is **not** a sandbox: imported Templates can execute code, and running an Agent can read/write files or call external services. Enable only for trusted projects. The client must ask for user approval for execution or cancellation; flags only register capabilities, not per-call user consent. Never automatically retry a timed-out submission; the backend may have accepted the job. The local timeout terminates the local child, not a remotely submitted job.

Cloud uses the SDK's configured identity and endpoint (existing SDK credential store and `SINAPSIS_API_URL`). Local API uses `BaseAPIConfig()` and the SDK's existing local URL/access token environment entries. Configure these through the existing Sinapsis mechanisms, not tool parameters or committed secrets. MCP-specific HTTP settings use `sinapsis.env_vars.EnvVarEntry` and are loaded only for HTTP mode. Worker exception logging uses `sinapsis.logging.sinapsis_logger` and logs only exception types; SDK/runtime logs are captured separately from protocol stdout.

Streamable HTTP listens on `127.0.0.1:8000/mcp` by default and exposes **anonymous discovery only**. HTTP mode rejects `--local`, `--local-api`, `--cloud` and `--execution`, regardless of the listener address or credentials available in the process environment. For authenticated and execution tools, use trusted stdio with the existing SDK identity. Self-hosting does not require any changes to Sinapsis authentication or infrastructure.

### Self-hosted HTTP configuration

Use the `http` extra, either via `uvx` or by installing `sinapsis-mcp[http]` in a dedicated environment. The default stdio installation does not require HTTP hosting dependencies. Explicit CLI values override the corresponding environment entries; the default transport remains stdio.

| Environment variable | CLI option | Default |
| --- | --- | --- |
| `SINAPSIS_MCP_HOST` | `--host` | `127.0.0.1` |
| `SINAPSIS_MCP_PORT` | `--port` | `8000` |
| `SINAPSIS_MCP_PATH` | `--path` | `/mcp` |
| `SINAPSIS_MCP_ALLOWED_HOSTS` | `--allowed-hosts` | Exact loopback hosts and selected port |
| `SINAPSIS_MCP_ALLOWED_ORIGINS` | `--allowed-origins` | None |
| `SINAPSIS_MCP_CONCURRENCY` | `--concurrency` | `100` |
| `SINAPSIS_MCP_SHUTDOWN_TIMEOUT` | `--shutdown-timeout` | `30` seconds |

Use comma-separated literal hosts or origins, with an explicit port where relevant. Non-loopback binding requires an explicit Host allowlist. Wildcards, credentials and ambiguous paths are rejected. Browser CORS is opt-in; HTTPS origins or explicit loopback HTTP origins are accepted. DNS-rebinding protection stays enabled. Host/Origin checks are not access authentication.

For a user-managed HTTPS proxy, preserve the external Host header and MCP path:

```bash
uvx --python 3.13 --from 'sinapsis-mcp[http]' sinapsis-mcp --transport streamable-http \
    --host 0.0.0.0 --port 8000 --path /mcp \
    --allowed-hosts mcp.example.test,mcp.example.test:443
```

Only expose the private listener to your proxy or trusted network. Terminate TLS and enforce access restrictions and rate limits at the proxy. The application uses stateless HTTP, bounded request bodies and concurrency, and graceful shutdown. No separate hosting entry point or managed endpoint is required.

`/healthz` and `/readyz` return process-local probe responses; they do not test the upstream API. Connect an MCP client and run a public catalogue search to verify discovery. The source distribution and repository include a smoke-check script and container configuration; see the [self-hosting guide](https://github.com/SinapsisHub/sinapsis-hub/blob/main/packages/python/integrations/sinapsis-mcp/docker/README.md).

## Development

To contribute to the server, run the following from the MCP package directory in a source checkout:

```bash
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run ty check src
uv run deptry .
uv run pytest -q
uv build
uv run twine check dist/*
```

For a live discovery smoke check, start the HTTP transport and run the following in a second terminal from the same directory:

```bash
uv run python scripts/smoke_public.py http://127.0.0.1:8000/mcp
```

The smoke check verifies the five discovery tools and performs a public catalogue search using modern and legacy protocols.
