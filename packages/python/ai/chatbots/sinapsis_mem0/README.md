<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis Mem0
<br>
</h1>

<h3 align="center">Add long-term memory operations with Mem0.</h3>

## Overview

**`sinapsis-mem0`** — Sinapsis templates for Mem0 memory management.

A chatbot can retain useful facts between otherwise independent prompts by making memory reads and writes explicit workflow steps. This integration isolates the memory provider from the LLM, letting an Agent decide when to retrieve or update personal/contextual memory.

### Where it fits

Use memory selectively: not every exchange should become a durable memory. Choose managed or self-hosted Mem0 configuration according to your privacy and persistence requirements.

## Installation

Requires **Python 3.13 or later**, as declared in this package’s manifest. Install the base distribution using your preferred package manager:

```bash
uv pip install sinapsis-mem0
# or
pip install sinapsis-mem0
```

## Optional features and dependencies

The base installation includes the dependencies required by the package. The following **extras** are declared in this package’s `pyproject.toml`; install only those needed by your workflow. They are standard Python optional dependencies, not separate execution profiles.

The manifest also defines development-only dependency groups: `dev` (`ruff`, `pre-commit`). These support source development and testing and are **not** runtime extras.

<h2 id="features">🚀 Features</h2>

<h3>Templates Supported</h3>

- **Managed Mem0 templates**: `Mem0ManagedAdd`, `Mem0ManagedGetAll`, `Mem0ManagedGetMemory`,
  `Mem0ManagedSearch`, `Mem0ManagedDeleteAll`, `Mem0ManagedDeleteMemory`, `Mem0ManagedReset`
- **OSS Mem0 templates**: `Mem0OSSAdd`, `Mem0OSSGetAll`, `Mem0OSSGetMemory`, `Mem0OSSSearch`,
  `Mem0OSSDeleteAll`, `Mem0OSSDeleteMemory`, `Mem0OSSReset`

<details>
<summary><strong><span style="font-size: 1.25em;">🌍 Managed Templates</span></strong></summary>

- Managed templates use the Mem0 platform through `MemoryClient`.
- `memory_config` can include values such as `host`, `org_id`, and `project_id`.
- Operation-specific arguments are passed through `add_args`, `get_args`, `search_args`, or `delete_args`
  depending on the selected template.
- `Mem0ManagedDeleteAll` uses only the configured `delete_args` scope; it does not derive scope from packet identity.

</details>

<details>
<summary><strong><span style="font-size: 1.25em;">🧱 OSS Templates</span></strong></summary>

- OSS templates use the self-hosted Mem0 backend through `Memory`.
- `memory_config` is used to configure the local backend.
- The same operation families are available: add, get, search, delete, and reset.
- `Mem0OSSDeleteAll` uses only the configured `delete_args` scope; it does not derive scope from packet identity.

</details>

## Example Agent

The following is adapted directly from the package’s shipped [`reset.yaml`](src/sinapsis_mem0/configs/managed/reset.yaml) configuration. Save it as `my_mem0_agent.yaml`. The example may require model checkpoints, input files, additional Template packages, or provider credentials as described in its configuration.

For the managed version you also need to set your api key: ```export MEM0_API_KEY=my-key```
```yaml
agent:
  name: my_mem0_agent
  description: Resets the managed Mem0 client state.

templates:
  - template_name: InputTemplate
    class_name: InputTemplate
    attributes: {}

  - template_name: Mem0ManagedReset
    class_name: Mem0ManagedReset
    template_input: InputTemplate
    attributes: {}
```

```bash
sinx jobs run my_mem0_agent.yaml
```

More configurations: [`reset.yaml`](src/sinapsis_mem0/configs/managed/reset.yaml), [`delete_all_memories.yaml`](src/sinapsis_mem0/configs/managed/delete_all_memories.yaml), [`get_all_memories.yaml`](src/sinapsis_mem0/configs/managed/get_all_memories.yaml), [`search_memories.yaml`](src/sinapsis_mem0/configs/managed/search_memories.yaml), [`add_memories.yaml`](src/sinapsis_mem0/configs/managed/add_memories.yaml), [`reset.yaml`](src/sinapsis_mem0/configs/oss/reset.yaml), [`delete_all_memories.yaml`](src/sinapsis_mem0/configs/oss/delete_all_memories.yaml), [`get_all_memories.yaml`](src/sinapsis_mem0/configs/oss/get_all_memories.yaml), [`search_memories.yaml`](src/sinapsis_mem0/configs/oss/search_memories.yaml), [`add_memories.yaml`](src/sinapsis_mem0/configs/oss/add_memories.yaml).

## Documentation

- [Sinapsis documentation](https://docs.sinapsis.tech/)
- [Tutorials and examples](https://docs.sinapsis.tech/docs/latest/tutorials)
- [Sinapsis website](https://sinapsis.tech/)

## License

Sinapsis open-source components are available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), unless otherwise noted.
