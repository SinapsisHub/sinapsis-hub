# Managed infrastructure provisioning

Configuration, dependency locking, Docker/venv profiles, project metadata,
registries and cache management.

Return to the [README](../README.md). Unless stated otherwise, relative paths
and repository commands start in `tools/dev/sinapsis-infra/`.

## Configuration-first provisioning

`sinx-infra` is a coordination layer, not a replacement for uv, Docker, Compose,
application frameworks or the internal cloud orchestration service. Packages own
Python dependencies and extras. A project declares supported infrastructure, and
an example/variant selects published package requirements and logical services.

```sh
# From a Hub checkout, a project directory, or an explicit local source:
sinx-infra list
sinx-infra info bank-reconciliation
sinx-infra provision bank-reconciliation local --dry-run
sinx-infra provision bank-reconciliation openai
sinx-infra provision --help-all
```

An omitted variant selects the declared default (or sole variant). Bare provision
selects the sole example in the nearest project when no explicit base-profile intent
is present; `--no-discovery` retains the explicit profile workflow. Advanced options include
`--example-file`, `--example`, `--variant`, `--deps`, `--sinapsis-packages`,
`--metadata`, `--backend`, `--acceleration`, and other flags.
`--accelerator` aliases `--acceleration`. `--service-accelerator NAME=VALUE`
overrides a selected service separately. `--llama-version` overrides its release.
Default help hides advanced flags, not functionality. Use `--format=json` for machine-readable output.

See `examples/schema2/` for a miniature Hub with illustrative application and
package-example definitions using `schema_version = 2`. Example and variant
`dependencies` contain published Python requirement strings including extras.
Common example dependencies and selected variant dependencies are additive. Requirements
for the same distribution are merged by normalized name, with the union of extras
and all applicable version constraints. For example, `pkg[demo]` and `pkg[endpoint]`
become `pkg[demo,endpoint]`. uv remains responsible for resolving the dependency graph.
The selected **published** distribution must actually provide those extras: adding an
extra to a local pyproject does not change an already published wheel. uv warnings
about missing extras are treated as provisioning errors instead of silently accepting
an incomplete environment. Publish a new package version and update its local
metadata when adding extras.

Examples accept published Python distribution names (including third-party
requirements such as `llama-cpp-python`), without direct URLs or markers. Prefer
Sinapsis package extras when the underlying dependency belongs to a package.
The legacy `--sinapsis-packages` flag remains Sinapsis-only. Direct requirements
for known hardware-sensitive distributions select their existing providers before
the first uv lock. Infrastructure metadata declares supported backends and accelerators,
including extra-specific constraints; Python dependencies belong in standard project
metadata. The schema validates enabled, supported backends,
accelerators, `requires-python`, service references, entrypoint types and relative paths.
For `plan` and `provision`, automatic backend selection prefers native venv
when allowed and selects Docker when venv is excluded. `launch` has its own
[platform-aware backend selection](local-deployment.md#launch-a-local-agent). Hardware fallback
and source-build policies are opt-in. The default Python is 3.13; use
`--python` for a project requiring a different installed version.

Services are definitions, not unconditional installations. Only referenced services
are provisioned, using separate profiles and aliases. The CPU application
can therefore coexist with an automatically selected CUDA/Metal llama-server.
The current registered service provider is `llama-cpp`; it uses a
hash-checked native installer and server-focused source builds. `provision` installs the
service binary/profile, but does not start it or download a model. Each profile is
verified and cached independently; a multi-profile operation is not yet transactional.

### Local development (unpublished packages)

Normal provisioning, including `--source PATH`, uses published distributions.
Opt in to an editable venv when testing changes before a PyPI release:

```sh
# From the application or package project directory
sinx-infra provision bank-reconciliation --editable
sinx-infra provision bank-reconciliation inplace --editable

# Or select a checkout explicitly, from any directory
sinx-infra provision bank-reconciliation --source /path/to/sinapsis-bank-reconciliation --editable

# Resolve only, or run a command in the resulting environment
sinx-infra plan bank-reconciliation --editable
sinx-infra run --env bank-reconciliation-local-editable -- python --version
```

The selected project must be one of the example's requested distributions and
declare its name, version, dependencies and optional dependencies statically
in `pyproject.toml`. Common and variant extras are merged exactly as in published
mode. uv resolves the selected project's metadata from the checkout rather than
PyPI; other Python dependencies remain version- and hash-pinned. The selected
source is installed with uv in editable mode, without re-resolving its runtime
dependencies. The project's build backend must support PEP 660 and its build
requirements must be available (they are not part of the runtime hash lock).

Editable environments have a separate default alias ending in `-editable`,
and their profile identity includes the absolute source path, requested extras
and pyproject digest. Python source edits are visible immediately; changing
`pyproject.toml` or dependency versions requires provisioning again. Old
editable environments cannot be verified after their metadata changes or their
checkout is moved/deleted. The regular published profile is unaffected. Only
the selected project is editable; sibling packages and native services retain
their normal resolution policy. This mode is intentionally non-portable and
does not support Docker, remote `--ref`, `--no-discovery` or `--base-only`.

### Remote catalog

Generate the catalog in the Hub checkout (not in each package):

```sh
python scripts/generate_catalog.py /path/to/sinapsis-hub
```

Commit/publish the generated root `catalog.json` through Hub CI. The CLI discovers
`applications/*/pyproject.toml` and `packages/python/*/pyproject.toml` locally, with
local matches taking precedence. From elsewhere it can read the official GitHub
catalog and matching project metadata. A `--ref` explicitly selects a remote
revision; the branch/tag is resolved to a commit SHA before both files are fetched.
`--source` aliases `--example-file` for an explicit local directory or file.
The catalog generator rejects duplicate IDs; the resolver rejects ambiguous local
matches and invalid metadata rather than silently changing source. Remote discovery
requires a published Hub catalog. Dependencies must be published.
For agent launches, infra also fetches declared configuration and asset files
from the resolved commit; arbitrary application source is not installed remotely.
See [local deployment](local-deployment.md#launch-a-local-agent) for limits and
execution details.

### Runtime execution boundary

`provision` creates a verified environment without starting a workload.
`run --env PROFILE -- COMMAND` runs an explicit command inside an existing profile.
Agent examples can declare an `entrypoint` and assets for `launch`, which provisions
the application and any referenced service, starts the local API and router,
registers the agent, and reports connection information. See
[local deployment](local-deployment.md) for lifecycle and readiness controls.
The schema fixtures in `examples/schema2/` are illustrative metadata, not complete
runnable applications. Use a published example or an explicit local source.
For other services, use your own Dockerfile, Compose or process configuration.
Kubernetes workers and cloud orchestration remain outside this project.

## Provision and compose

```sh
sinx-infra doctor
sinx-infra provision --backend=docker --acceleration=cpu --name=base
sinx-infra provision --backend=docker --acceleration=cuda --deps=torch,trt --name=vision-base
sinx-infra provision --backend=docker --acceleration=cuda --deps=trt,torch --sinapsis-packages sinapsis-chatbots,sinapsis-easyocr --name=vision
sinx-infra provision --backend=venv --acceleration=apple --deps=torch,llama-cpp-python --allow-source-build --name=mac
sinx-infra verify vision
sinx-infra inspect vision --format=json
sinx-infra run --env vision -- python -c 'import torch; print(torch.cuda.is_available())'
```

These are supported request shapes, not guarantees that every published package
version or machine will resolve. For an explicit managed profile, `--backend=auto` prefers native venv when
permitted by the requested workload.
`--acceleration=auto` considers required capabilities, not just GPU presence.
`apple`, `metal` and `mps` select the native Apple family (providers select Metal
or MPS individually). Docker Desktop on macOS does not expose Metal. A fallback
from an unavailable GPU to CPU requires `--allow-cpu-fallback` unless the workload
explicitly supports only CPU. Explicit acceleration is never downgraded.

`plan` or `provision --dry-run` resolves and displays the plan, including locks,
without creating a target environment or building images. Resolution may query
upstream metadata and download metadata/artifacts to the uv cache. `--no-build`
requires the exact Docker image to already exist locally and disallows source
builds; resolution is still performed. `--allow-source-build` permits selected
llama.cpp source fallbacks. No arbitrary source builds are permitted. Some NVIDIA
TensorRT packaging shims are sdists and are specifically allowed as an exception.

## Docker SDK integration

Docker Engine operations use the official Python Docker SDK: daemon inspection,
image inspection, pulling, tagging and removal, and noninteractive verification
containers (including NVIDIA device requests, network isolation, exit status,
separate stdout/stderr and cleanup). SDK sessions are closed after each operation.
The SDK uses Docker context configuration, including Docker Desktop; the transport
checks daemon identity against the CLI before delegating Buildx operations and
rejects daemon changes. Simultaneously setting `DOCKER_HOST` and `DOCKER_CONTEXT`
is rejected to avoid ambiguous daemon selection.

Buildx remains a subprocess for architecture-specific OCI manifest inspection
and builds with BuildKit cache mounts. `sinx-infra run` retains the Docker CLI
for foreground commands with inherited terminal I/O and signal handling. Docker
CLI and Buildx therefore remain prerequisites for Docker provisioning. Native
commands and uv continue using the ordinary subprocess transport. Applications
embedding the manager should inject `DockerSDKRunner` from
`sinapsis_infra.provisioning.backends.docker_sdk` rather than `SubprocessRunner` for Docker workflows.

## Reusable Docker base and optional application layer

The infrastructure and application locks are resolved together first. The base
contains only the infrastructure closure; the application image extends it with
the selected packages. Matching base fingerprints reuse locally built images.
No external Sinapsis image registry is contacted. Python and uv foundations are
pinned by architecture-specific OCI digest. Development toolchains are isolated
in build stages except when explicitly requested via `cuda-devel`. No model
weights are baked into images. BuildKit cache mounts avoid storing download caches
in the final image. The default runtime user is non-root (`sinx`, UID/GID 10001).
The venv is created and synced as that user; builder and native artifact copies
set ownership directly. There is no recursive ownership change after installing
packages, avoiding duplicate multi-gigabyte image layers. Derived images use the
same non-root installation path. Images and build caches are not deleted automatically. The non-root uv cache
uses a dedicated BuildKit cache ID.

The base contract is `/opt/sinx/venv`, `/opt/sinx/bin`, `/opt/sinx/lib`,
`/opt/sinx/requirements.lock`, `/opt/sinx/constraints.txt`,
`/opt/sinx/infrastructure.json`, plus `/app`, `/models` and `/artifacts`.
`VIRTUAL_ENV`, `PATH`, `UV_CONSTRAINT` and accelerator index options are set.
Use the recorded image tag (PowerShell: `ConvertFrom-Json`) to extend a base:

```sh
BASE=$(sinx-infra inspect vision-base --format=json | python -c 'import json,sys; print(json.load(sys.stdin)["artifact"])')
docker build --build-arg SINX_BASE_IMAGE="$BASE" -t sinx-demo examples/base-extension
docker run --rm --gpus all sinx-demo
```

In a real demo Dockerfile:

```dockerfile
ARG SINX_BASE_IMAGE
FROM ${SINX_BASE_IMAGE}
WORKDIR /app
RUN uv pip install sinapsis-easyocr && uv pip check
COPY . .
```

Exact versions and constraints protect infrastructure in conventional uv
installs, but arbitrary manual commands can bypass them. For a reproducible
application use complete provisioning and its hashed lock; a hand-written
extension is not a managed verified artifact. Debian apt packages and source
build dependency toolchains are not fully hash-pinned; the fingerprint is a
resolved-profile identity, not a bit-for-bit build reproducibility guarantee.

For native profiles, `sinx-infra run --env NAME -- python ...` sets venv and
native-library paths. Do not mutate the managed venv. For containers, the same
command starts a new ephemeral container without host mounts or published ports.
For a demo requiring models, a workspace, secrets or ports, use normal Docker
run/Compose configuration (mount models externally and bind ports to localhost).
For catalog agent examples, [launch](local-deployment.md) manages startup,
ports, assets and runtime cleanup. Other workloads use the explicit execution
path above. Infra does not collect telemetry.

## Local metadata and examples

Package metadata opts into infrastructure discovery using `[tool.sinapsis.infra]`.
Python dependencies and extras are declared in standard project metadata. The following
example uses the schema 2 package definition in `examples/schema2/`:

```toml
[project]
name = "sinapsis-chatbots"
version = "1.0.0"
requires-python = ">=3.13"

[project.optional-dependencies]
torch = ["torch>=2"]

[tool.sinapsis.infra]
schema_version = 2
enabled = true
backends = ["docker", "venv"]
accelerators = ["cpu", "cuda", "metal"]

[tool.sinapsis.examples.chatbot]
default_variant = "openai"
description = "Chatbot package features"

[tool.sinapsis.examples.chatbot.variants.openai]
dependencies = ["sinapsis-chatbots", "sinapsis-openai"]
acceleration = "cpu"

[tool.sinapsis.examples.chatbot.variants.torch]
dependencies = ["sinapsis-chatbots[torch]"]
acceleration = "auto"
```

`enabled` defaults to false; accelerator-independent packages use `["any"]`.
Extra-specific accelerator and backend constraints may be declared under
`[tool.sinapsis.infra.extras.NAME]`. The metadata must describe the exact released
version. For a local example, metadata for directly selected distributions is
discovered from the selected project and sibling Hub projects by distribution name.
Repeatable `--metadata PATH` arguments take precedence and can also supply metadata
for transitive dependencies. `--no-discovery` disables automatic metadata lookup.
Known transitive declarations and recognised Python dependencies are considered
during resolution. Sinapsis distributions without metadata in an example remain
installable, but are not certified (a warning is emitted). The legacy package-only
automatic workflow still requires local declarations or explicit capabilities.
Discovered metadata pins the published version; it does not install local source.
The provisioner cannot discover arbitrary tool metadata from PyPI.

```sh
sinx-infra metadata examples/schema2/packages/python/sinapsis-chatbots/pyproject.toml
sinx-infra examples examples/schema2/packages/python/sinapsis-chatbots/pyproject.toml
```

Explicit `--deps` are additive. `--base-only` uses the application requirements
to resolve a compatible infrastructure image but does not install application
packages. Repeated package arguments support extras and version constraints.

The schema 2 bank reconciliation directory contains **illustrative** local and
OpenAI infrastructure variants. It does not include the actual demo Agent,
sample data or unpublished application sources. Check and adapt the package list,
extras, service release and paths to the real demo before using it.

```sh
sinx-infra examples examples/schema2/applications/bank-reconciliation/pyproject.toml
sinx-infra provision --backend=docker --example-file examples/schema2/applications/bank-reconciliation/pyproject.toml --example bank-reconciliation --variant=openai --name=bank-openai
sinx-infra provision --backend=docker --example-file examples/schema2/applications/bank-reconciliation/pyproject.toml --example bank-reconciliation --variant=local --allow-source-build --dry-run
```

If the published bank package unconditionally depends on llama.cpp, the OpenAI
variant cannot remove it merely by changing this example declaration. Make the
provider dependency optional upstream first.

## Package registries and authentication

Managed dependency resolution uses uv's `first-index` strategy, with the
curated Sinapsis patched-dependency registry first, followed by official PyPI,
the Sinapsis community registry, any enabled restricted Sinapsis repositories,
and then additional application/user indexes. The patched registry takes
precedence for names such as patched upstream distributions; additional indexes
cannot silently override a name present in an earlier registry.

Public demos require no registry credentials. Restricted community
distributions can use the existing default cloud credentials. Enable the
internal and legacy private registries explicitly when needed:

```bash
sinx-cloud configure
sinx-infra launch bank-reconciliation --internal
```

Infra does not read the cloud keyring merely because a restricted index is
enabled. Resolution and installation start without automatically supplied cloud
credentials. Only an HTTP authentication challenge from a recognised restricted
Sinapsis registry triggers the existing SDK auth manager and keyring (API key
or refreshed cloud session). A public registry rejection never triggers this
retry. Infra does not store a new credential or select a separate cloud
identity. A missing or denied credential requires configuring an account with
the appropriate registry permissions. Registry-side grants determine access.

Additional HTTPS registry URLs can be repeated:

```bash
sinx-infra launch bank-reconciliation --extra-index-url https://packages.example.com/simple/
```

For named additional indexes, use uv's index-specific username/password
environment variables (e.g. `UV_INDEX_USER_1_USERNAME` and
`UV_INDEX_USER_1_PASSWORD` for the first CLI index). The native
resolver also supports uv's standard credential providers. Docker builds
receive index-specific environment credentials using BuildKit secret mounts
only when the locked package origins can use them. Public Sinapsis dependencies
and official PyPI never receive credentials from infra; their named environment
credentials are not propagated. Host netrc and keyring files are not copied into
containers. URLs containing
embedded credentials, query strings or fragments are rejected.

The following environment settings override Sinapsis registry endpoints:
`SINAPSIS_INFRA_DEPENDENCIES_INDEX`, `SINAPSIS_INFRA_COMMUNITY_INDEX`,
`SINAPSIS_INFRA_INTERNAL_INDEX`, and `SINAPSIS_INFRA_PRIVATE_INDEX`.
Cloud credentials are only supplied automatically to the corresponding
Sinapsis registry hosts on HTTPS's standard port. Other hosts need their own
credentials. Use `--extra-index-url` instead of ambient uv index variables
when adding indexes to a managed environment.

## Verification and failure behavior

Provisioning checks the exact locked package versions and `uv pip check`, Python
version/architecture and relevant capability probes before registering a ready
profile. CUDA driver verification performs an actual device memory transfer;
Torch performs matrix multiplication on the selected device; TensorRT builds and
runs a tiny engine. Torch-TensorRT, ONNX and llama.cpp bindings have import/device
capability checks, and standalone llama-server has executable/device-list checks.
These last checks do not substitute for model-level inference testing. Provisioning verification does not download model weights. A subsequent
demo launch may download the model declared by the example. Unsupported combinations fail rather than split workloads across
containers or silently change explicit requirements.

Local state uses schema 3. The default state root is now
`${XDG_CACHE_HOME:-$HOME/.cache}/sinapsis/infra`, alongside the existing shared
native runtime cache. An absolute `XDG_CACHE_HOME` is respected; relative values
are ignored. `--root` still selects an independent environment/state directory.

```text
~/.cache/sinapsis/
├── infra/
│   ├── venvs/
│   ├── profiles/
│   └── aliases/
└── runtimes/
    └── llama-cpp/
```

Old `~/.sinx-infra` environments are not moved or deleted: virtual environments
contain absolute paths and are not safely relocatable. To continue using old
aliases, pass `--root ~/.sinx-infra`; old native binaries remain discoverable.
New default invocations provision Python environments under the new root.

```bash
sinx-infra cache info
sinx-infra cache prune --dry-run
sinx-infra cache prune
sinx-infra cache clean --venvs         # preview
sinx-infra cache clean --venvs --yes   # remove eligible environments
sinx-infra cache clean --runtimes --yes
sinx-infra cache clean --all --yes
sinx-infra cache prune --root ~/.sinx-infra
```

A missing registered venv is automatically recreated by `provision`; `prune`
removes records for missing venvs without deleting existing environments.
`clean` requires `--yes` to delete anything. It removes only registered venvs
with matching ownership manifests and identified managed llama.cpp runtime
installations. Cleanup keeps runtime references in the selected, default and
legacy state roots and respects usage markers created by `run --env`. Other
custom roots are not globally indexed; stop workloads from those roots and
inspect their references before cleaning shared runtimes. Directly launched
processes are not tracked. After an unclean shutdown, inspect any stale lock or
usage marker before manually removing it. Unknown directories, invalid manifests,
external binaries, Docker images and volumes, uv's cache, model weights and other
Sinapsis cache namespaces are left untouched. An existing environment that fails
verification is not silently deleted: inspect it or preview explicit cleanup.
Failed provisioning does not register a ready alias.

## Docker resolution reuse

Docker provisioning records the verified resolved profile for the requested
backend, daemon, dependency metadata, local wheel content and accelerator
settings. Subsequent compatible requests reuse that concrete plan before
contacting upstream registries; the image is still verified on each launch.
Names and `--new-env` do not change infrastructure identity. Compatible demos
using the same standalone inference service can share its image.

Use `sinx-infra launch EXAMPLE --refresh` (or `provision --refresh`) to bypass
the recorded resolution and resolve again from the current project and its
declared locks. This does not force dependency upgrades beyond the project lock,
nor overwrite an already running application's resources. Stop a running
application before refreshing it, or use `--new-env` for isolation. If a
recorded CPU environment remains compatible after a hardware upgrade, refresh
to reconsider accelerator selection.

A deleted image is normally rebuilt from its recorded resolved inputs; if
the actual CUDA architecture cannot be verified locally, the planner resolves
again. `--no-build` continues to prohibit builds. Cache records from a previous
implementation without a request mapping are populated on the next successful
provisioning.
