# Template development reference

Official architecture: https://docs.sinapsis.tech/docs/latest/architecture/models/template-model and https://docs.sinapsis.tech/docs/latest/architecture/system/overview. Source and examples: https://github.com/SinapsisHub/sinapsis-hub. Use version-matched existing implementations as the authoritative starting point.

The Sinapsis 1.0.0 public facade exports `sinapsis.template.Template`, `TemplateAttributes`, `UIPropertiesMetadata`, `OutputTypes`; `sinapsis.data_transport.DataContainer`. Confirm actual installed exports before implementing. Ordinary Templates process one DataContainer and return one DataContainer. Do not invent fields, overwrite unrelated packets, or hide graph coordination inside a Template.

Use `AttributesBaseModel` with a Pydantic attribute subclass, `UIProperties` with metadata matching existing catalogue conventions, and `execute(self, container: DataContainer) -> DataContainer`. An illustrative `CountImages` stores `len(container.images)` in `container.generic_data` under a configured key or `self.instance_name`; use this pattern only after verifying the target version. Preserve inherited model configuration and distinguish mutable defaults from `default_factory` values. In a package, follow the existing lazy `templates/__init__.py` lookup and `__all__`, and test imports/discovery in a clean environment. A project-local extension need not be a separately published distribution.

## Minimal package layout

If a separately installable distribution is useful, adapt the following example to the existing project. `sinapsis-example` is a placeholder, not a package to install from PyPI.

```text
sinapsis-example/
  pyproject.toml
  README.md
  LICENSE-MIT                 # if using this license
  LICENSE-APACHE              # if using this license
  uv.lock                     # according to the project lock policy
  src/sinapsis_example/
    __init__.py
    templates/
      __init__.py             # public lazy lookup and __all__
      count_images.py
    configs/
      count_images.yaml
  tests/
```

Add helpers or additional modules only when needed. Preserve the owning project's existing license, CI, repository policy and instructions. Do not create per-package AGENTS.md, CLAUDE.md, playbooks, skills, MCP servers or AI manifests. Optional instructions belong at the owning repository/project root. Existing package metadata, Template attributes, docstrings and example configs are the discovery contract; no registration changes are required for ordinary local extensions. Official Sinapsis packages use the existing Inspector and publishing pipeline.

For stateful models, inspect the actual lifecycle hooks. Load the first model lazily or at the intended initialization boundary, reuse it, validate replacements before marking them active, and reset only owned state. A persistent consumer can receive multiple independent containers; missing per-container metadata is not equivalent to missing run state. Across distributed boundaries use durable references instead of process-local caches. Check modality, coordinate system, color space and batch/result alignment against backend return paths. Document external service requirements and keep secrets out of YAML and logs.

For packaging use PEP 621, Python 3.13, Hatchling where appropriate, `uv`, explicit dependencies and consumer extras. Prefer actual sibling package conventions for integrations. Keep tests and tools in dependency groups. Check `uv run sinx-venv templates show-all --names-only`, `templates docstring TemplateName` and `templates example-config TemplateName` in the target environment. The canonical builder remains `sinapsis.agent.generic_agent_schema_builder`. Run tests with real imports and backend when possible; mocks demonstrate only the particular contract simulated.
