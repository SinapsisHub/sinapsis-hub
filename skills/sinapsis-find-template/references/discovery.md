# Discovery and minimal installation

Canonical public catalogue: https://docs.sinapsis.tech/docs/latest/templates and https://docs.sinapsis.tech/docs/latest/packages. REST contract: https://api.sinapsis.tech/openapi.json. Public documentation routes support `release`, `q`, `category`, `package`, `tag`, `limit` and `offset` on the Templates listing; check OpenAPI for current parameters. A configured Cloud identity is required for private registry discovery.

Documented CLI commands (Sinapsis CLI 1.x):

```bash
sinx-cloud templates search "object detection" --limit 10
sinx-cloud templates show TEMPLATE_UUID
sinx-cloud templates packages
uv run sinx-venv templates show-all --names-only
uv run sinx-venv templates docstring TemplateName
uv run sinx-venv templates example-config TemplateName --output json
```

`TEMPLATE_UUID` and `TemplateName` are placeholders for verified results. The Cloud CLI must be configured with the intended user's credentials. `uv tool install sinapsis-cli` is useful for remote administration, but that isolated interpreter is not the project's local Template environment.

Use PyPI for ordinary public dependencies. Use `uv add` or `pip` for verified distributions; inspect real extras and `Requires-Python`. For authorized private indexes use `sinx-cloud packages indexes` and `sinx-cloud packages login --help`. Use explicit index mappings for the intended distributions; never embed credentials in URLs or relax access checks. Do not install `[all]` if a narrower extra is sufficient. Use installed version metadata and the actual local schema for validation after installation.

If catalogue metadata is stale or a Template is missing, compare registered and installed versions and inspect version-matched source or documentation. Do not infer that a missing private result means the package does not exist.

Sinapsis CLI 1.1.0 may exit with status 1 after a successful `show-all --names-only`; do not treat that alone as missing Templates. Prefer MCP `list_installed_templates` or the runtime `sinapsis.templates.__all__` in the intended environment.
