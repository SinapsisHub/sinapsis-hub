"""Managed provisioning inputs and build settings for llama.cpp."""

from sinapsis_infra.core.models import Acceleration, Capability
from sinapsis_infra.hardware.cuda import CudaPolicy
from sinapsis_infra.runtimes.spec import ProviderSpec

LLAMA_INDEX = "https://abetlen.github.io/llama-cpp-python/whl"


def llama_options(
    acceleration: Acceleration, source: bool, cuda: CudaPolicy | None, architectures: tuple[str, ...]
) -> tuple[str, ...]:
    """Select wheel index or explicit CMake backend settings for Python bindings."""
    if not source:
        variant = cuda.variant if cuda else "metal" if acceleration == Acceleration.APPLE else "cpu"
        return ("--index", f"{LLAMA_INDEX}/{variant}")
    definitions = {"GGML_NATIVE": "OFF", "GGML_CUDA": "OFF", "GGML_METAL": "OFF"}
    if acceleration == Acceleration.CUDA:
        definitions.update(GGML_CUDA="ON", CMAKE_CUDA_ARCHITECTURES=";".join(architectures))
    elif acceleration == Acceleration.APPLE:
        definitions.update(GGML_METAL="ON", CMAKE_OSX_ARCHITECTURES="arm64")
    options = ["--no-binary", Capability.LLAMA_CPP.value]
    for key, value in definitions.items():
        options.extend(("--config-settings-package", f"{Capability.LLAMA_CPP}:cmake.define.{key}={value}"))
    return tuple(options)


def llama_spec(
    deps: tuple[Capability, ...],
    acceleration: Acceleration,
    source: bool,
    cuda: CudaPolicy | None,
    architectures: tuple[str, ...],
) -> ProviderSpec:
    """Keep standalone llama-server and Python binding requirements independent."""
    requirements: list[str] = []
    options: tuple[str, ...] = ()
    build: tuple[str, ...] = ()
    system: tuple[str, ...] = ("libgomp1", "libstdc++6")
    if Capability.LLAMA_CPP in deps:
        requirements.append("llama-cpp-python>=0.3.16,<0.4")
        options = llama_options(acceleration, source, cuda, architectures)
        if source:
            build = ("build-essential", "cmake", "ninja-build")
    if Capability.LLAMA_SERVER in deps:
        system = ("libgomp1", "libstdc++6", "libcurl4t64")
    if cuda:
        requirements.extend(cuda.runtime_requirements)
    return ProviderSpec(
        requirements=tuple(requirements),
        uv_options=options,
        system_packages=system,
        build_packages=build,
        cuda_toolkit=source and acceleration == Acceleration.CUDA,
        llama_source=source,
    )
