---
name: sinapsis-find-template
description: Discover and compare real Sinapsis Templates, package distributions, capabilities, configuration schemas and dependencies before installation. Use when a developer asks for a model, integration, hardware-compatible capability or the smallest package set for a workflow.
---

# Discover Sinapsis capabilities

Target Sinapsis 1.x on Python 3.13+. Sinapsis uses reusable Templates connected by Agents and a shared DataContainer. No full monorepo checkout is required for ordinary usage.

1. Identify the requested operation, input/output modality, hardware, latency/accuracy, licensing, language and offline/remote constraints. Separate requirements from preferences.
2. Search the catalogue **before installing anything**. Use `search_templates` (public) or `search_registry` (configured Cloud account) when Sinapsis MCP is connected. Use `search_registry_filters` for exact management capability filters, consulting the OpenAPI schema first. Use `list_registry_packages` for entitled package listings. Use documented API or CLI fallbacks otherwise. Follow pagination if relevant; search alternate terminology and inspect candidate records.
3. Retrieve exact Template metadata using the catalogue identifier via `get_template` or `get_registry_template`. Record actual class name, distribution, available version, attribute types/defaults and capabilities. Do not equate a class name, distribution name and registry ID.
4. Inspect package metadata and example configs. Verify hardware, model downloads, external services, credentials, licensing and compatibility against the relevant package documentation. Never infer performance solely from a class name or default `device`.
5. Compare candidates with evidence. If constraints or availability cannot be verified, identify the gap. Do not invent benchmarks, versions, package extras or accessible private packages.
6. Propose only the required packages and extras. Install only with the developer's authorization and use the target project's environment.

See [discovery and installation](references/discovery.md) for exact documented fallback commands. For composition, use the `sinapsis-create-agent` skill if installed; do not treat all DataContainer-compatible Templates as semantically compatible.
