---
name: sinapsis-create-template
description: Extend Sinapsis by creating or modifying static, stateful or dynamic Templates that integrate Python functions, AI models, libraries and APIs. Use for external developer packages, custom integrations and Template tests.
---

# Develop a Sinapsis Template

Target Python 3.13 and Sinapsis 1.x. Preserve the user's existing repository conventions; do not impose Sinapsis monorepo release infrastructure on external projects. A new Template or distribution does not require its own AGENTS.md, CLAUDE.md, playbook, skills, MCP server or AI manifest. Keep any optional assistant instructions at the owning project/repository root, not in each package. Do not create CI, contributor documents or other scaffolding unless the owning project actually needs them.

1. Inspect the actual installed base class, attributes, data contracts, backend return paths and a comparable current Template. Use MCP documentation and registry discovery, then inspect installed source for exact signatures. Read [Template development](references/template.md).
2. Define the semantic boundary: input packets/annotations, output changes, mutation/ownership, side effects and state lifetime. Use a static Template for explicit computation; use dynamic wrappers only for faithfully introspectable callables where the installed mechanism supports them.
3. Prefer public `sinapsis.*` imports. Use typed Pydantic attributes, documented UI metadata, and existing framework Packets. Avoid duplicating scheduling, storage, validation, or UDT. Do not invent class names or hooks.
4. Separate independent operations and reuse initialized clients/models across calls. Capture persistent upstream state before early returns where appropriate; do not cache per-input predictions. Follow actual reset/shutdown/update contracts and release only owned resources.
5. Expose the Template through the supported discovery mechanism, using existing lazy exports for package integrations. Declare direct dependencies and optional consumer extras; avoid eager imports and heavyweight unrelated libraries.
6. Write a focused test using the actual runtime and backend where possible, plus a real Agent example. Test discovery, attribute validation, packet contracts, repeated calls, failure paths and resource cleanup as relevant.
7. Validate via the canonical Agent builder and execute a representative case. Report separately any fake/mocked, static or skipped evidence. Never publish a package or expose a secret without authorization.

Use Google-style docstrings and explicit `Attributes:` sections for metadata where relevant. Use Ruff, clear typing, Pydantic for boundary validation, immutable slotted dataclasses for constants where useful, and the project's logging and environment conventions. For Sinapsis code use `self.logger` within Templates, `sinapsis.logging.sinapsis_logger` elsewhere and `sinapsis.env_vars.EnvVarEntry` for new environment variables. Verify their installed interfaces; use preformatted messages and no application print statements. Use enums only where useful.
