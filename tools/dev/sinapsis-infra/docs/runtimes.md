# Runtime installation and hardware compatibility

Runtime-specific installation, native artifacts and accelerator selection. The
[provisioning guide](provisioning.md) covers managed environments.

Return to the [README](../README.md). Unless stated otherwise, relative paths
and repository commands start in `tools/dev/sinapsis-infra/`.

## Runtime installation

The `install` command is separate from `plan`/`provision`: it modifies the
invoking Python virtual environment rather than creating an immutable managed
profile. Installing `sinapsis-infra` alone does not install inference runtimes.
Python applications can use `llama-cpp-python` bindings directly, including local
Sinapsis llama.cpp templates. The bindings and standalone `llama-server` are
independent runtimes.

Install into the **same** environment as your application, not a separate `uv tool`
environment. For example, on Linux/macOS:

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install sinapsis-infra
sinx-infra install llama-cpp-python --dry-run
sinx-infra install llama-cpp-python
# For a Sinapsis application that embeds the bindings, also install its templates:
uv pip install sinapsis-llama-cpp
```

If no compatible wheel is available, re-run with `--allow-source-build` after
installing the required compiler and GPU SDK.

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.
Alternatively invoke the target environment's Python directly with
`python -m sinapsis_infra install llama-cpp-python`. All installation subprocesses
explicitly target that interpreter. If `sinapsis-llama-cpp` is already installed,
you can use the installer to replace its existing bindings with an accelerated build.
See the [upstream bindings installation guide](https://github.com/abetlen/llama-cpp-python#installation)
for additional platform and toolkit requirements.

| Option | Purpose |
| --- | --- |
| `--dry-run` | Detect hardware and print candidates, without downloading wheels or changing packages. |
| `--acceleration cuda` | Select NVIDIA CUDA only. |
| `--acceleration metal` | Select Apple Silicon Metal only (`apple` is equivalent). |
| `--acceleration cpu` | Select CPU only. |
| `--acceleration rocm` / `vulkan` | Experimental source build candidates; requires `--allow-source-build` or `--from-source`. |
| `--cuda-version 13.0` | Require a specific curated CUDA family; no cross-family fallback. |
| `--bindings-version 0.3.37` | Require an exact bindings version within `>=0.3.36,<0.4`. |
| `--allow-source-build` | Permit source compilation after eligible wheels fail. |
| `--from-source` | Skip wheels entirely and permit source compilation. |
| `--allow-cpu-fallback` | In auto mode, permit CPU fallback when GPU candidates fail. |
| `--require-gpu` | Reject CPU candidates even on a host with no detected accelerator. |
| `--verbose` | Print more diagnostic output. |

```sh
# GPU only, with compilation permitted
sinx-infra install llama-cpp-python --require-gpu --allow-source-build

# CUDA-specific build
sinx-infra install llama-cpp-python --acceleration cuda --allow-source-build

# CPU only
sinx-infra install llama-cpp-python --acceleration cpu --allow-source-build
```

### Binding candidate selection

- CUDA uses the same curated hardware policy as managed provisioning: prebuilt
  candidates for CUDA 13.0 and 12.4, selected according to driver and compute
  capability; source builds require a matching supported toolkit (`nvcc` on PATH).
  A CUDA 13.2-capable driver may use a CUDA 13.0 wheel, not necessarily a 13.2 wheel.
- Apple Silicon uses Metal wheels with native arm64 Python. Under Rosetta, use a
  native arm64 interpreter for Metal; an Intel Python cannot load an arm64 wheel.
- CPU uses the upstream CPU wheel index, with source builds as an opt-in alternative.
- Linux AMD ROCm and Linux/Windows Vulkan are experimental source-build candidates
  for the unmanaged installer only, not additional certified managed profiles.
  GPU detection is a hint; a compatible SDK, compiler and drivers are still required.

Wheels are discovered from upstream indexes, filtered with Python's real wheel tags
(including ABI, architecture and Linux libc compatibility), and installed by direct
URL. The known upstream v0.3.37 CUDA 13.0 Linux x86-64 and Windows x64 release URLs
are also tried if they match the requirement. Other CUDA wheel families are not
assumed supported merely because their index URLs can be constructed. Index
availability and wheel installation are determined at runtime. The installer does
not add hardware indexes to an application's universal `uv.lock`.

Source builds need a compatible C/C++ compiler, build tooling and the relevant GPU
SDK. The installer does not install OS dependencies, GPU drivers or toolkits. On
Linux, recent CUDA wheels may require glibc 2.35 or newer. Inspect `nvidia-smi`,
`nvcc --version`, `ldd --version` and `python -m platform` when troubleshooting.

### Verification and environment ownership

The installer imports the bindings in a fresh process, checks the version and GPU
offload capability, and runs `uv pip check`. This is **not** a model inference test
or proof of actual execution on a particular GPU. Verify with a small GGUF model
and inspect device/offload logs; request full model offload using `n_gpu_layers=-1`
if supported by the model and GPU memory.

```sh
python -c "import llama_cpp; print(llama_cpp.__version__); print(llama_cpp.llama_supports_gpu_offload())"
```

Installation deliberately reinstalls the bindings in place. It is not transactional:
a failed attempt can leave the last candidate installed. Use a fresh virtual
environment if recovery is needed. A later `uv sync` may overwrite the chosen wheel
with a different distribution from the lockfile. Use `uv pip install` for this
unmanaged workflow, and `uv run --no-sync` if running commands via uv.
For reproducibility, use the managed `provision` workflow instead.
The installer refuses to change detected managed profiles or system Python.

### Standalone server and future providers

Native server provisioning is independent of the Python bindings:

```sh
sinx-infra provision --backend venv --deps llama-server --no-discovery --name local-llama-server
sinx-infra run --env local-llama-server -- llama-server --version
```

This uses the hash-pinned native artifact and managed profile path. It
requires a valid native release tag; use `--llama-version` to select a specific
upstream release. There is no requirement to install the Python bindings to run the
native server. Conversely, the embedded templates do not require `llama-server`.

The `install` namespace and `sinapsis_infra.runtimes` package can be extended
with additional runtime providers (e.g. Ollama or vLLM) without introducing
mandatory inference dependencies. Those installers and service providers are not
implemented yet. Use `sinx-infra install --help` to list registered installers,
and `sinx-infra install llama-cpp-python --help` for runtime-specific options.
See [provider development](../CONTRIBUTING.md#extending-sinapsis-infra) for
ownership boundaries and how to register a new installer.

## Candidate provider matrix

| Capability | CPU | NVIDIA CUDA | Native Apple Silicon |
|---|---|---|---|
| Empty foundation / GPU access | Yes | Driver/passthrough | Native |
| torch | CPU distribution | 2.9.0 / cu126, cu128, cu130 | MPS |
| trt | No | TensorRT 10.13.3.9.post1 / CUDA 12 or 13 | No |
| torch-trt | No | 2.9.0 / cu126, cu128, cu130, Linux only | No |
| llama-cpp-python | CPU wheel/source | cu124/cu130 wheel candidates or matching source | Metal wheel/source |
| llama-server | Upstream binary/source | Matching CUDA binary/source | Metal binary/source |
| cuda-runtime / cuda-devel | No | Selected CUDA family | No |
| onnxruntime / onnxruntime-gpu | CPU | CUDA variant | CPU only |
| ffmpeg / opencv | System dependencies | Same | Host prerequisites |

These are **candidate policies**, not a hardware-certified compatibility matrix.
CUDA targets Linux/amd64 containers and Linux/Windows amd64 native hosts;
Windows Docker uses WSL2. Native macOS supports Apple acceleration only.
Python 3.14+ is permitted if artifacts resolve; Python never falls below 3.13.
ROCm and Vulkan remain outside the managed policy (experimental unmanaged
bindings source builds are described above). vLLM, Unsloth and TensorFlow do
not have curated providers.

## Hardware-aware CUDA selection

`--cuda-version=auto` is the default. Choose an explicit family only if needed:

```sh
sinx-infra doctor
sinx-infra plan --backend=docker --acceleration=cuda --deps=torch,trt
sinx-infra provision --backend=docker --acceleration=cuda --cuda-version=12.6 --deps=torch,trt --name=vision126
sinx-infra provision --backend=venv --acceleration=cuda --deps=llama-cpp-python,llama-server --allow-source-build --name=llama
```

The versioned local policy is `src/sinapsis_infra/hardware/cuda-policy.toml`. It defines
candidate CUDA 12.4, 12.6, 12.8 and 13.0 families and provider availability;
not every capability is offered in every family. It can be extended with
reviewed upstream artifacts, independently of the deferred remote registry.
The planner:

1. Reads the maximum driver CUDA version, device compute capabilities and the
   native `nvcc` version (if on PATH). Docker CUDA requests probe the daemon's
   actual GPU exposure rather than using the client's GPU version.
2. Filters by driver, every detected GPU architecture, required providers and
   matching native toolkit if a source build is needed.
3. Tries compatible prebuilt candidates newest first; tries explicitly allowed
   source builds after those candidates fail. uv checks Python wheel availability
   and dependency compatibility; standalone llama.cpp assets and Windows runtime
   companions must match the selected family and have SHA-256 digests.
4. Records `cuda_version` and `cuda_architectures` in the plan and fingerprint.
   All generated image, wheel, toolchain, loader and verification settings use
   the selected family. Explicit version requests do not fall back to another.

A 13.x-capable driver can select a 12.x family if the workload needs it. An
older driver will not select an unsupported newer family. Native prebuilt paths
need no nvcc; native compilation uses the matching compiler on PATH. Docker
compilation uses the selected development image, not the host toolkit.
ONNX Runtime GPU is currently limited to the CUDA 12 families in this policy.
The policy does not exploit CUDA minor-version forward compatibility, and does
not claim support for all CUDA releases or GPU generations. Automatic selection
of Docker on a remote GPU host without a local NVIDIA device is not guaranteed
for optional GPU workloads; explicitly select CUDA in that case.

A CUDA Docker plan may pull the small Python foundation and run a GPU probe even
in dry-run mode. It does not build the application image. `doctor` reports host
`driver_cuda` and `toolkit_cuda` separately. The selected version, not the host's
maximum version, is shown by `plan` and `inspect`. Full verification still
requires real GPU execution.

### Upstream compatibility references

Hardware compatibility, accelerator selection and dependency resolution
policies are informed by the following upstream documentation:

- [PyTorch — Previous Versions](https://pytorch.org/get-started/previous-versions/): CUDA and ROCm compatibility, supported versions and wheel distribution.
- [Torch-TensorRT — Releases](https://github.com/pytorch/TensorRT/releases): PyTorch, TensorRT and CUDA version compatibility.
- [NVIDIA TensorRT — Python Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html): Python package installation and CUDA-specific distributions.
- [llama-cpp-python — Installation and Hardware Acceleration](https://github.com/abetlen/llama-cpp-python): Supported acceleration backends, prebuilt wheels and source build requirements.
- [ONNX Runtime — CUDA Execution Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html): CUDA and cuDNN compatibility requirements for GPU inference.

## Standalone llama.cpp release assets

Versioned upstream releases may reference numbered nightly binaries through a
`nightly-tag.txt` asset. The native resolver follows a SHA-256-verified pointer,
selects matching hash-pinned server and CUDA runtime archives (including Linux
companions where published), and records their exact URLs and hashes in the plan.
If no compatible binary is available, `--allow-source-build` permits compilation
of the requested release with a matching toolkit. A CUDA-capable driver alone
is not sufficient for a native source build; check `nvcc --version` as well.
Use `--llama-version` for an explicit release override.

## Shared standalone llama.cpp runtime reuse

Native (`venv` backend) standalone llama-server provisioning now checks verified
shared installations and existing host executables before downloading release assets
or compiling source. Discovery includes `PATH`, `~/.local/bin/llama-server` (even
if absent from PATH), the original `~/.llama.cpp` installer directories, and older
managed venvs under the default, legacy or selected infrastructure state root.

A candidate must execute `--version` successfully and, for CUDA or Metal, report a
matching device through `--list-devices`. This checks device visibility, not model
inference. CPU execution through `run --env` selects CPU explicitly. The service
version in metadata is the preferred install version; compatible existing servers
can be reused with a warning if their version differs or cannot be confirmed.
Use an explicit `--llama-version` to require a matching version. An explicit CUDA
family requires a matching managed cache record rather than guessing the toolkit
used by an external executable. External installations are referenced in place,
not copied, modified, or treated as upstream hash-pinned downloads; their observed
executable digest and accelerator are rechecked on use.

New managed native servers are installed once under
`${XDG_CACHE_HOME:-$HOME/.cache}/sinapsis/runtimes/llama-cpp/<identity>/bin/`.
The identity includes release, platform, acceleration, CUDA family, artifact
hashes and relevant source-build options, but not demo or Python package settings.
Shared installation uses the existing store lock, staged publication and device
verification. Profiles retain references to the executable. Removing a demo should
not remove its shared runtime; avoid manually deleting the cache while profiles
refer to it. Docker deployments continue to use Docker's isolated image cache.
The explicit `--allow-source-build` policy remains unchanged.
