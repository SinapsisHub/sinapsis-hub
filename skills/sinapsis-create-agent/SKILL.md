---
name: sinapsis-create-agent
description: Design, configure, validate and test Sinapsis Agents in external Python projects. Use for natural-language AI pipelines, YAML creation, graph changes, multimodal workflows and configuration failures.
---

# Build a Sinapsis Agent

1. Inspect the user's project, Python environment, requirements and existing files. Default to local Python execution for a local project unless the user chooses another backend.
2. Discover real Template candidates through MCP or the catalogue/CLI. Retrieve each class's exact attributes, capabilities and existing examples before writing YAML. Use the `sinapsis-find-template` skill when available.
3. Design the graph and packet-level data flow. Check the producer actually supplies the consumer's required modality, annotations, color space and metadata. Check branch ownership, copies and merges. Keep orchestration in the Agent.
4. Install only verified required distributions/extras. Use the user's chosen package manager and target environment. Do not install heavy models just to inspect catalogue entries.
5. Generate the definition from real examples. Keep `agent` and `templates` top-level; distinguish `class_name` from the graph instance `template_name`; `template_input` specifies dependencies. Do not fabricate generated output nodes or schema fields.
6. Prefer installed package examples via `list_installed_examples` / `get_installed_example`; inspect the catalogue or version-matched source for not-yet-installed packages. Validate using `validate_agent` if the local MCP tool points at the target environment, or use `sinapsis.agent.generic_agent_schema_builder` directly. Resolve errors at their real source; do not write a parallel schema validator.
7. With authorization, execute on a representative input using the explicitly chosen backend. Inspect outputs and downstream contracts, not just the exit code. Report what was tested and what remains unverified.

Read [configuration and execution](references/agent.md) for the documented contract and example shape. Never submit a paid Cloud job or modify remote resources without explicit authorization.
