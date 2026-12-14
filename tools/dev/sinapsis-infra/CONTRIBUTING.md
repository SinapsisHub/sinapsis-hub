# Contributing to Sinapsis Infra

Contributions are welcome, whether you want to test infra on new hardware, improve
a compatibility policy, or add support for another runtime. For installation and
usage, see the [README](README.md).

<p align="center">
  <a href="#ways-to-contribute">Ways to contribute</a> &bull;
  <a href="#development-setup">Development Setup</a> &bull;
  <a href="#architecture">Architecture</a> &bull;
  <a href="#extending-sinapsis-infra">Extending Infra</a> &bull;
  <a href="#code-quality">Code Quality</a> &bull;
  <a href="#testing">Testing</a> &bull;
  <a href="#release-process">Release</a> &bull;
  <a href="#license">License</a>
</p>

## Ways to contribute

- **Hardware testing:** tell us which CPU, GPU, drivers and runtime versions work
  or fail. Results on Windows, older NVIDIA cards and Apple Silicon are useful.
- **Provider compatibility:** update reviewed binary/wheel candidates, driver
  constraints or verification probes.
- **New runtimes:** suggest or implement runtime-specific provisioning. vLLM,
  SGLang, Ollama and MLX are potential extensions, not registered service providers.
- **Developer experience:** improve diagnostics, docs, examples or installation
  and cache handling.
- **Regression tests:** reproduce failures in a small, deterministic fixture
  whenever possible.

For a substantial provider, backend or lifecycle change, open an issue to discuss
the intended interfaces, supported platforms, dependencies and verification first.
Keep pull requests focused and include tests or documented hardware results.

### Report a compatibility issue

Provide enough information for someone with a different machine to reproduce or
understand the failure:

- Infra version (from the installed package metadata or source commit).
- OS/version and architecture, Python version, GPU model and driver version.
- Toolkit version where relevant, and Docker Engine/Desktop and context if used.
- Output of `sinx-infra doctor`, with any sensitive information redacted.
- The exact command, expected result, actual failure, and a relevant log excerpt.
- Whether the failure happened during detection, dependency resolution, download,
  build, installation, verification or actual model execution.
- If it is a successful hardware test, include the selected accelerator/runtime
  version, how you tested it, and whether actual inference ran on the device.

Do not attach environment files, access tokens, private index credentials,
authenticated URLs or private model/input data. Review diagnostic output before
sharing. For a public issue, a small publicly accessible reproducer is preferable.

## Development setup

From the repository checkout, install Python 3.13 and uv, then run from the
infra package directory:

```sh
cd tools/dev/sinapsis-infra
uv sync --group dev --python 3.13
uv run sinx-infra doctor
```

## Architecture

### Directory structure and dependency boundaries

`sinapsis-infra` separates in-place runtime installation from managed provisioning.
`install` modifies an existing unmanaged venv; `plan` resolves immutable managed
plans, and `provision` creates or reuses verified managed environments. `run`
executes an explicit command, while `launch` coordinates local agent execution
using those environments. Both installation paths reuse hardware detection and
runtime policy.

```text
src/sinapsis_infra/
├── __init__.py
├── __main__.py
├── cli.py                         # top-level argument parsing and dispatch
├── presentation.py                # shared CLI branding and output
├── env_vars/                      # infra environment settings
├── core/
│   ├── commands.py                # runner protocol and subprocess execution
│   ├── constants.py
│   ├── errors.py
│   ├── models.py                  # shared requests, plans, hardware and capabilities
│   └── protocol.py                # protocol serialization extras
├── hardware/
│   ├── detection.py               # platform, GPU, Python and Docker probes
│   ├── cuda.py                    # compatibility and CUDA family selection
│   └── cuda-policy.toml           # packaged, curated compatibility matrix
├── launch/
│   ├── config.py                  # runtime settings and environment
│   ├── manager.py                 # application startup and registration
│   ├── control.py                 # background lifecycle commands
│   ├── processes.py               # process and container supervision
│   ├── services.py                # model service startup
│   └── state.py                   # running instance records
├── projects/
│   ├── application.py             # application and service coordination
│   ├── discovery.py               # local projects and remote catalog
│   ├── examples.py                # example and variant declarations
│   ├── metadata.py                # package metadata parsing
│   ├── assets.py                  # declared config and asset staging
│   ├── editable.py                # editable application sources
│   └── wheels.py                  # local application wheels
├── provisioning/
│   ├── manager.py                 # provisioning orchestration
│   ├── planner.py                 # resolve immutable plans
│   ├── resolution.py              # requirements and locks
│   ├── project_lock.py            # managed uv project locking
│   ├── indexes.py                 # index policy and scoped authentication
│   ├── request_cache.py           # reusable Docker resolutions
│   ├── cache.py                   # managed cache inspection and cleanup
│   ├── recipes.py                 # build recipes and constraints
│   ├── verification.py            # managed profile verification orchestration
│   ├── storage.py                 # state, persistence and locks
│   ├── execution.py               # run commands inside ready profiles
│   └── backends/
│       ├── docker.py              # build, cache and verify Docker images
│       ├── docker_sdk.py          # Docker SDK adapter
│       ├── venv.py                # create and verify native environments
│       └── dispatch.py            # backend verification selection
└── runtimes/
    ├── registry.py                # explicit in-place installer registry
    ├── environment.py             # unmanaged venv ownership guard
    ├── spec.py                    # shared managed provider contract
    ├── providers.py               # managed provider composition and acceleration policy
    ├── torch.py                   # PyTorch distribution policy
    ├── tensorrt.py                # TensorRT distribution policy
    ├── media.py                   # ONNX and media/system libraries
    └── llama_cpp/
        ├── bindings.py            # in-place Python bindings candidate selection/install
        ├── cache.py               # shared standalone server installations
        ├── native.py              # native server release resolution/build
        ├── provider.py            # managed bindings/server requirements and CMake settings
        ├── verification.py        # shared bindings and native server probes
        └── cli.py                 # bindings-specific arguments and adapter
```

The tree is a navigation guide; repetitive `__init__.py` files are omitted.
`core` must remain independent of higher-level packages. `hardware` uses core
contracts. Runtime modules reuse these two layers, without requiring the managed
provisioning implementation. Managed provisioning consumes runtime policies and
probes; projects coordinate managed provisioning. The launch package owns running
instance state and uses immutable artifacts from provisioning. Presentation is
separate from runtime policy. The top-level CLI composes these responsibilities.

### Module ownership

| Change | Owner |
| --- | --- |
| New CUDA family or compute compatibility | `hardware/cuda-policy.toml`, `hardware/cuda.py` |
| New hardware detection | `hardware/detection.py` and, if needed, `core/models.py` |
| New llama.cpp binding wheel, source flags or installation behavior | `runtimes/llama_cpp/bindings.py`, `provider.py` |
| New llama.cpp native release format | `runtimes/llama_cpp/native.py` |
| llama.cpp verification | `runtimes/llama_cpp/verification.py` |
| New runtime installation target | New package under `runtimes/`, one entry in `runtimes/registry.py` |
| Docker or venv behavior | `provisioning/backends/` |
| Managed requirements, recipes or profile identity | `provisioning/` and relevant runtime provider |
| Example declarations, catalog discovery and application assets | `projects/` |
| Agent startup, service ports, readiness or runtime lifecycle | `launch/` |
| Package index policy and authentication | `provisioning/indexes.py` |
| Managed resolution reuse or cache cleanup | `provisioning/request_cache.py`, `provisioning/cache.py` |
| Protocol selection | `core/protocol.py`, `projects/examples.py`, `projects/application.py` |
| CLI help and display | `cli.py`, `presentation.py` |

### Provisioning lifecycle

- `install` detects the host, selects runtime candidates and installs into an
  existing unmanaged Python environment. Runtime-specific checks determine
  whether the installation is usable. Do not modify system Python or a managed
  profile through this workflow.
- `plan` resolves requested capabilities, compatibility policies and dependencies
  into a managed plan. `provision` creates or reuses a Docker image or virtual
  environment and verifies it before registering a ready profile.
- Project metadata and service definitions coordinate application provisioning;
  service installation is separate from service startup.
- `run` executes a command in a verified profile; `launch` owns the running
  application, HTTP API/router, optional inference service and temporary assets.
  Detached execution retains a supervisor and private runtime record. Cleanup
  stops only owned resources and preserves reusable artifacts.

Keep runtime selection and checks independent of backend execution and managed
state. See `provisioning/manager.py`, `planner.py` and `storage.py` for the managed
workflow, and `runtimes/registry.py` for in-place installer dispatch.

## Extending Sinapsis Infra

### Adding an in-place runtime installer

1. Create `runtimes/<runtime>/` with `__init__.py`, implementation and CLI adapter.
   Keep external downloads, versions, package constraints and runtime-specific
   verification inside that package. Reuse `core.commands.Runner`, hardware
   detection and applicable accelerator policies. Use the shared environment
   guard before modifying an existing Python environment.
2. Provide a `configure_parser(parser)` function for runtime-specific arguments,
   and an `execute_install(args, runner, host)` function returning a JSON-compatible
   `dict[str, object]`. Use `InfraError` subclasses for operational failures.
3. Register it in `runtimes/registry.py` using `Installer(help, configure, execute)`.
   The main CLI automatically discovers its subcommand and options from this explicit
   registry. No runtime-specific changes to the top-level parser/dispatcher are needed.
4. Add tests with an injected fake runner and hardware snapshots. Cover dry-run,
   unsupported hardware, candidate order, failures and verification. Dry-run must not
   install packages, create services or modify state.

For example, once implemented, an Ollama adapter would be registered as:

```python
from sinapsis_infra.runtimes.ollama import cli as ollama_cli

# Add to the existing INSTALLERS mapping:
"ollama": Installer(
    "Install Ollama",
    ollama_cli.configure_parser,
    ollama_cli.execute_install,
),
```

This illustrative entry is not registered today. Do not import an unimplemented
provider. Ollama may require native service management; vLLM may require pinned
Python/CUDA/PyTorch combinations. Their implementation should not be forced into
llama.cpp-specific assumptions. The registry governs CLI dispatch, not a universal
installation strategy.

Installer-specific flags follow the runtime name. Inspect the registered commands
with `sinx-infra install --help` and runtime options with
`sinx-infra install llama-cpp-python --help`.

### Adding a managed runtime provider

If a new runtime must
also be supported by `plan`/`provision`, add an appropriate capability in
`core/models.py`, provider spec and verification, then integrate with
`runtimes/providers.py`, managed resolution, recipes and backend handling as needed.
These existing managed paths still contain capability-specific orchestration
(e.g. llama.cpp native artifacts); the in-place registry does not automatically
register a managed provider. Do not add speculative capability enums or stubs before
an actual provider is implemented.

### Adding a provisioning backend

Use `provisioning/backends/` for backend-specific build, execution and verification
logic. Review the shared backend models, planner, recipes, dispatch, storage and
verification contracts when adding a backend. The current Docker and venv
implementations provide examples; a new backend requires managed workflow
integration, not just a registry entry for an in-place installer.

### Updating CUDA compatibility policies

Keep CUDA family definitions and provider availability in
`hardware/cuda-policy.toml`, and compatibility logic in `hardware/cuda.py`.
The policy is distributed as package data. Review upstream references in the
[runtime guide](docs/runtimes.md#upstream-compatibility-references), verify actual artifacts,
and test driver and GPU architecture boundaries before changing candidates.
Do not assume that every upstream CUDA family is supported by every provider.

### Runtime verification

Keep runtime-specific checks with the runtime implementation. Managed profile
verification belongs in `provisioning/verification.py` and the corresponding
backend. Distinguish package import and device capability checks from actual
model-level inference. Cover failed checks and fallback behaviour in tests.

## Code quality

The project uses Ruff with Google-style docstrings and strict Pyright checking.
Follow the configuration in `pyproject.toml` and use typed interfaces for shared
contracts. Keep runtime-specific dependencies and behaviour in their owning
modules. In particular:

- Use `sinapsis_logger` from `sinapsis.logging`; use Loguru brace-style
  formatting, not percent-style logging placeholders. Reserve stdout for
  intentional CLI output; do not log tokens or credentials.
- Prefer frozen, slotted dataclasses for immutable configuration/constants,
  enums for constrained choices, and validated Pydantic models for structured
  external contracts where appropriate. Follow existing module conventions.
- Use the Sinapsis `EnvVarEntry` convention for runtime settings; ports, addresses,
  timeouts and other configurable values belong in the existing configuration
  layer rather than hardcoded call sites.
- Preserve lazy access to credentials: public registries must not trigger
  keyring authentication; never put secrets in lockfiles, images or logs.
- Reuse existing provider and command contracts. Keep hardware-dependent code
  behind injected runners and hardware snapshots so tests can run on CPU CI.
- Preserve deterministic identity and verified cache reuse. Do not delete,
  overwrite or rebuild valid environments unnecessarily.
- Keep the CLI's existing presentation layer and clean error reporting;
  operational failures should be actionable without exposing secrets.

```sh
uv run ruff check --no-fix .
uv run ruff format --check .
uv run pyright
```

## Testing

Verify the relevant path rather than treating all provider checks as equivalent.
A compatible resolution, package import, device visibility and actual model
inference are distinct validation levels. Tests should cover unsupported
combinations as well as the happy path.

### Unit and mocked integration tests

```sh
uv run pytest -q
```

Focused suites for the relevant changes include:

```sh
uv run pytest -q tests/test_binding_installer.py tests/test_runtime_registry.py
uv run pytest -q tests/test_cuda_profiles.py tests/test_llama_server_verification.py
uv run pytest -q tests/test_indexes.py tests/test_request_cache.py
uv run pytest -q tests/test_launch_assets.py tests/test_launch_control.py tests/test_launch_registration.py
```

Cover candidate ordering, explicit accelerator restrictions, source-build opt-in,
verification failures, cleanup and cache reuse. When changing authentication,
test anonymous public access and restricted authentication challenges separately;
use synthetic credentials. When changing launch, test readiness, failure
propagation and ownership-safe cleanup.

### Native integration tests

The native integration tests require uv on PATH and a compatible Python interpreter.
They exercise managed profile creation, reuse and dependency resolution, including
synthetic local wheel fixtures. Run them separately when working on provisioning:

```sh
uv run pytest -q tests/test_native_integration.py tests/test_m4_integration.py
```

### Full acceptance suite

Run the following commands on hosts with the corresponding hardware, drivers
and toolchains. Docker cases also require a running Docker daemon with GPU
access where applicable. These commands may download large dependencies and
build images or environments.

```sh
uv run python scripts/acceptance.py --backend=docker --acceleration=cuda --allow-source-build --apps
uv run python scripts/acceptance.py --backend=venv --acceleration=apple --allow-source-build --apps
uv run python scripts/acceptance.py --backend=venv --acceleration=cpu
```

The acceptance script continues across profiles, reports failures and exits
nonzero if any fail. `--case NAME` selects individual cases. `--apps` is opt-in
because real ML packages can be large. Separate case profiles isolate independent
acceptance tests; the combined Torch/TRT profile is a single environment.

The suite exercises managed provisioning. Test the in-place installer separately
in a disposable virtual environment on the relevant hardware; do not assume a
successful managed profile validates the in-place installation path.

## Release process

### Release validation

Before publishing, record the results of real Docker daemon integration,
GPU execution, native Windows/macOS checks and live upstream dependency
resolution on relevant hosts. Unit tests and mocked transport tests are not
substitutes for hardware acceptance tests. Review redistribution obligations
and third-party licensing before release.

For each release, confirm the intended version and MIT/Apache-2.0 license
metadata, that both license files are included, and that the README and examples
reflect supported public configuration. Check that the
wheel contains the packaged CUDA policy resource and exposes the `sinx-infra`
console entry point.

### Building distributions

From a clean checkout with the release metadata in place:

```sh
uv build
```

Test the built wheel in a clean Python 3.13 virtual environment before publishing.
Verify `sinx-infra --help`, `sinx-infra doctor`, and
`sinx-infra install llama-cpp-python --help` using the installed package, rather than
relying solely on imports from the source tree. From outside the monorepo,
validate the documented standalone quick start using the intended public wheel
and an appropriate test model. Verify that public provisioning does not require
a Sinapsis account. Test catalog launches separately where the public catalog
and application wheels are available. Report platforms actually tested; do not
infer hardware certification from unit tests.

### Publishing

After release validation and approval, publish the intended distributions using
the project's configured PyPI publishing workflow. For a manual release with
appropriate credentials, `uv publish` uploads the built distributions. Ensure the
package name, version and artifacts are correct before uploading.

## License

Contributions are made to the project under its documented licensing terms.
See [License](README.md#license) in the README.