<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis Infra
<br>
</h1>

<h3 align="center">Hardware-aware provisioning for local AI workloads across CPU, CUDA and Metal.</h3>

<p align="center">
  <a href="#overview">Overview</a> &bull;
  <a href="#quick-start">Quick start</a> &bull;
  <a href="#supported-runtimes">Supported runtimes</a> &bull;
  <a href="#workflows">Workflows</a> &bull;
  <a href="#documentation">Documentation</a> &bull;
  <a href="#contributing">Contributing</a> &bull;
  <a href="#license">License</a>
</p>

## Overview

Sinapsis Infra (`sinx-infra`) installs and provisions AI runtimes without requiring
a separate environment or Dockerfile for every hardware configuration. It can be
used on its own or to launch Sinapsis applications.

- Detect available hardware, driver capabilities and compatible CUDA families.
- Prefer compatible prebuilt artifacts; permit supported source builds explicitly.
- Resolve Python dependencies with uv and project metadata.
- Provision verified native environments or Docker images.
- Reuse compatible environments, base images and native runtime artifacts.
- Keep application and inference service dependencies isolated, with independent
  accelerator selection for each service.

Infra does not install GPU drivers, collect telemetry or publish images. It does
not replace uv, Docker or an inference engine. Unsupported combinations fail with
diagnostics instead of silently overriding explicit hardware requirements.

## Quick start

Install [uv](https://docs.astral.sh/uv/) if it is not already on your PATH.
Infra requires Python 3.13 or newer; uv can install Python 3.13 if needed.

```sh
uv tool install --python 3.13 sinapsis-infra
sinx-infra doctor
sinx-infra provision --backend venv --deps llama-server --no-discovery --name llama
sinx-infra run --env llama -- llama-server --version
```

This creates or reuses a managed native profile for standalone llama.cpp,
without installing Python bindings or any Sinapsis application. Native profiles
can use CPU, CUDA or Apple Silicon Metal where a compatible artifact is available.
If a GPU candidate fails, CPU fallback needs explicit `--allow-cpu-fallback`;
for CPU-only use, add `--acceleration cpu` to the provisioning command.
Supported source builds require `--allow-source-build` and the necessary toolchain.

### Run a model

Download a GGUF model appropriate for your hardware from a source you trust.
Replace the example model path and choose an unused port:

```sh
sinx-infra run --env llama -- llama-server --model "/path/to/model.gguf" --host 127.0.0.1 --port 8080
```

Open http://127.0.0.1:8080 in your browser (substitute the selected port), or use
the server's HTTP API. This example keeps the server on loopback. Use Ctrl+C to
stop it; the profile and native binary remain cached. See the
[llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
for model, context and device options. Provisioning does not download model
weights, and validation of the executable is not a model inference benchmark.

## Supported runtimes

| Runtime or capability | CPU | NVIDIA CUDA | Native Apple Silicon |
| --- | --- | --- | --- |
| llama-server | Binary/source | Binary/source | Metal |
| llama-cpp-python | Wheel/source | Wheel/source | Metal |
| PyTorch | CPU distribution | CUDA distribution | MPS |
| TensorRT | — | CUDA | — |
| Torch-TensorRT | — | Linux CUDA | — |
| ONNX Runtime | CPU | CUDA variant | CPU |
| FFmpeg / OpenCV | System libraries | System libraries | Host prerequisites |

These are existing provider policies, not a guarantee that every version or
GPU is validated. llama.cpp is the inference service currently integrated with
the application launcher. PyTorch, TensorRT, ONNX and media capabilities are
available for managed dependency provisioning.

| Platform | Native | Docker |
| --- | --- | --- |
| Linux | CPU, NVIDIA CUDA | CPU on compatible architectures; CUDA on Linux/amd64 |
| macOS (Apple Silicon) | CPU, Metal/MPS | CPU only; no Metal passthrough |
| Windows (x64) | CPU, NVIDIA CUDA candidates | Linux containers via WSL2 |

Platform and runtime availability depend on drivers, Python ABI, architecture,
published artifacts and the provider policy. Docker requires Engine or Desktop
with Buildx and, for CUDA, an accessible NVIDIA GPU. Native source builds need a
matching toolchain. Experimental ROCm/Vulkan source-build candidates are currently
limited to the in-place bindings installer, not managed environments.
See the [versioned provider matrix](docs/runtimes.md#candidate-provider-matrix)
and [CUDA selection policy](docs/runtimes.md#hardware-aware-cuda-selection).

## Workflows

### Install into your Python environment

If you already have an application environment and need hardware-specific
`llama-cpp-python` bindings, install infra into that environment instead of using
an isolated `uv tool`:

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install sinapsis-infra
sinx-infra install llama-cpp-python --dry-run
sinx-infra install llama-cpp-python
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` to activate the venv.
Use an explicit source-build flag if a compatible wheel is unavailable and
the necessary toolchain is installed. This workflow modifies the active
environment in place and is not a transactional managed installation.
See the [runtime installer guide](docs/runtimes.md#runtime-installation).

### Plan and provision managed environments

Plan a CUDA Docker profile with PyTorch and TensorRT and provision it when ready:

```sh
sinx-infra plan --backend docker --acceleration cuda --deps torch,trt --no-discovery
sinx-infra provision --backend docker --acceleration cuda --deps torch,trt --no-discovery --name vision
sinx-infra run --env vision -- python -c "import torch; print(torch.cuda.is_available())"
```

`plan` resolves and reports the environment without building the application
image. It may query registries, download metadata or run a Docker GPU probe.
`provision` builds or reuses the verified profile. `run` starts a command within
that profile. Native profiles persist; Docker runs start ephemeral containers
without host mounts or published ports. For custom Docker services, use your
normal Docker/Compose configuration with the provisioned image.

Packages declare dependencies in `pyproject.toml`; projects can declare additional
[infrastructure and example metadata](docs/provisioning.md#local-metadata-and-examples).
uv resolves dependencies. See [managed provisioning](docs/provisioning.md).

### Launch an application

You can also discover a published Sinapsis example from the catalog and launch it:

```sh
sinx-infra list
sinx-infra info bank-reconciliation
sinx-infra launch bank-reconciliation --detach
sinx-infra ps
sinx-infra token bank-reconciliation
```

Use the reported API URL and local token to connect to
[Studio](https://studio.sinapsis.tech/studio) or use the local API through an SDK.
The agent and inference service run locally; Studio is optional. First launch
can download a model. When finished, run `sinx-infra stop bank-reconciliation`. Unlike standalone provisioning, `launch` prefers native
on macOS and an available Docker engine elsewhere when supported by the example.
See [local deployment](docs/local-deployment.md) for service selection,
background execution and the launch lifecycle.

### Optional local HTTPS and remote access

For browsers that require HTTPS to connect to a local runtime, or for private
access from another device, see
[local HTTPS and remote access](docs/local-deployment.md#optional-local-https-and-remote-access).
Caddy and Tailscale are optional operator-managed tools, not infra dependencies.

## Caching and reuse

Native runtime installations and environments are cached under
`${XDG_CACHE_HOME:-$HOME/.cache}/sinapsis/` by default. Matching Docker profiles
reuse verified local images and compatible base layers. Model files are not
baked into images. Stopping a launched application keeps reusable artifacts.

```sh
sinx-infra cache info
sinx-infra cache prune --dry-run
sinx-infra cache clean --venvs
```

`cache clean` previews deletions unless confirmed with `--yes`; `cache prune`
removes stale records, and supports `--dry-run`.
Use `--refresh` on provisioning or launch to reconsider the recorded resolution,
and `--new-env` on launch for an independent running instance.
See [state and cleanup](docs/provisioning.md#verification-and-failure-behavior)
and [Docker resolution reuse](docs/provisioning.md#docker-resolution-reuse).

## Documentation

| Guide | Includes |
| --- | --- |
| [Runtime installation](docs/runtimes.md) | Bindings, native binaries, device policies and verification |
| [Managed provisioning](docs/provisioning.md) | Metadata, locks, Docker images, registries and cache management |
| [Local agent deployment](docs/local-deployment.md) | Catalog launches, lifecycle controls, HTTPS and remote access |
| [Contributing](CONTRIBUTING.md) | Development, provider extensions and hardware testing |

Use `sinx-infra --help` for available commands and `sinx-infra provision --help-all`
for advanced provisioning options. `sinx-infra install --help` lists registered
in-place installers.

### Upstream compatibility references

See [upstream documentation and compatibility references](docs/runtimes.md#upstream-compatibility-references)
for the sources informing provider policies.

## Contributing

Hardware test results, bug reports, additional runtime providers and improvements
to platform compatibility are welcome. Potential extensions include vLLM, SGLang,
Ollama, MLX and broader AMD support; these are not currently integrated service
providers or committed roadmap items.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report hardware compatibility
issues, extend providers and run tests.

## License

Sinapsis Infra is available under your choice of the [MIT License](LICENSE-MIT)
or the [Apache License 2.0](LICENSE-APACHE).

Third-party runtimes, Python packages, native binaries, container images and
other artifacts downloaded or installed by Sinapsis Infra are subject to their
respective licenses and terms. The license of Sinapsis Infra does not override
those terms. No third-party runtime binaries or ML packages are bundled in the
Sinapsis Infra distribution.
