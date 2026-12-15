# Sinapsis project guidance

These instructions apply to Sinapsis-related work in this project. Preserve existing project instructions and unrelated source changes. This is optional project-root guidance, not a file to generate for individual Template packages; do not copy the Sinapsis monorepo playbook or release infrastructure.

- Target the installed Sinapsis release (1.x) and compatible Python version (3.13+ for 1.x). Install only required distributions and extras in the project's environment.
- Use the Sinapsis MCP tools if available for discovery; otherwise use the official catalogue, SDK or CLI. Inspect exact Template metadata before installing or writing configurations. Public docs: https://docs.sinapsis.tech/; catalogue: https://docs.sinapsis.tech/docs/latest/templates; REST contract: https://api.sinapsis.tech/openapi.json.
- Use installed source and `sinapsis.agent.generic_agent_schema_builder` for actual validation. Preserve top-level `agent` and `templates`, distinguish class and instance names, and verify all packet-level data dependencies. Do not invent APIs, YAML keys or Template classes.
- For custom Templates, prefer public `sinapsis.*` interfaces, typed attributes, semantic DataContainer contracts, explicit lifecycle and real tests. Verify backend return shapes and supported discovery mechanisms.
- Use `sinx-venv` for direct local Python execution, `sinx-api` for Local API, and `sinx-cloud` for Cloud. Bare `sinx` uses the configured profile. Verify the actual environment and backend.
- Ask before installing expensive dependencies, running paid/remote jobs, cancelling jobs, publishing or destructive changes. Keep credentials out of code, configs, logs and tool arguments. Respect existing package visibility and authorization.
- Use the installed Sinapsis skills when relevant; state which checks actually ran and which remain unverified.
