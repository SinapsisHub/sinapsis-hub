"""Curated compute capability policies; uv owns Python dependency resolution."""

from sinapsis_infra.hardware.cuda import CudaPolicy, policy_for
from sinapsis_infra.core.models import Acceleration, Backend, Capability, Host, Target

from sinapsis_infra.runtimes.llama_cpp.provider import llama_spec
from sinapsis_infra.runtimes.media import media_spec
from sinapsis_infra.runtimes.spec import ProviderSpec, incompatible
from sinapsis_infra.runtimes.tensorrt import trt_spec
from sinapsis_infra.runtimes.torch import torch_spec

GPU_CAPABILITIES = frozenset(
    {
        Capability.TORCH,
        Capability.LLAMA_CPP,
        Capability.LLAMA_SERVER,
        Capability.ONNX_GPU,
        Capability.TRT,
        Capability.TORCH_TRT,
        Capability.CUDA_RUNTIME,
        Capability.CUDA_DEVEL,
    }
)
CUDA_ONLY = frozenset(
    {Capability.TRT, Capability.TORCH_TRT, Capability.ONNX_GPU, Capability.CUDA_RUNTIME, Capability.CUDA_DEVEL}
)
APPLE_ALIASES = frozenset({Acceleration.APPLE, Acceleration.METAL, Acceleration.MPS})


def expand_capabilities(values: tuple[Capability, ...]) -> tuple[Capability, ...]:
    """Add provider prerequisites and canonicalize order."""
    deps = set(values)
    if Capability.TORCH_TRT in deps:
        deps.update((Capability.TORCH, Capability.TRT))
    if Capability.CUDA_DEVEL in deps:
        deps.add(Capability.CUDA_RUNTIME)
    return tuple(sorted(deps))


def choose_acceleration(
    requested: Acceleration,
    backend: Backend,
    target: Target,
    host: Host,
    deps: tuple[Capability, ...],
    allowed: frozenset[Acceleration],
    fallback: bool,
) -> Acceleration:
    """Select a concrete accelerator for the workload, not just the machine."""
    has_cuda = any(g.vendor == "nvidia" for g in host.gpus)
    has_apple = target.os == "macos" and target.architecture == "arm64" and any(g.vendor == "apple" for g in host.gpus)
    cuda_target = target.os in ("linux", "windows") and target.architecture == "amd64"
    candidates = {Acceleration.CPU}
    if has_cuda and cuda_target and (backend == Backend.DOCKER or host.target.os != "macos"):
        candidates.add(Acceleration.CUDA)
    if has_apple and backend == Backend.VENV:
        candidates.add(Acceleration.APPLE)
    if set(deps) & CUDA_ONLY:
        candidates &= {Acceleration.CUDA}
    if requested in APPLE_ALIASES:
        requested = Acceleration.APPLE
    if requested != Acceleration.AUTO:
        if requested not in candidates or requested not in allowed:
            raise incompatible(
                f"Acceleration {requested} is unavailable for {target.platform} or the requested capabilities."
            )
        return requested
    preferred = (
        (Acceleration.CUDA, Acceleration.APPLE, Acceleration.CPU)
        if set(deps) & GPU_CAPABILITIES
        else (Acceleration.CPU, Acceleration.CUDA, Acceleration.APPLE)
    )
    for choice in preferred:
        if choice not in candidates or choice not in allowed:
            continue
        if (
            choice == Acceleration.CPU
            and set(deps) & GPU_CAPABILITIES
            and (has_cuda or any(g.vendor == "apple" for g in host.gpus))
            and allowed != frozenset({Acceleration.CPU})
            and not fallback
        ):
            raise incompatible(
                "No compatible GPU acceleration was found. Select --acceleration=cpu or --allow-cpu-fallback."
            )
        return choice
    raise incompatible("No compatible acceleration for the requested profile.")


def cuda_spec(deps: tuple[Capability, ...], cuda: CudaPolicy) -> ProviderSpec:
    """Install a runtime only unless a development toolchain was explicitly requested."""
    development = Capability.CUDA_DEVEL in deps
    return ProviderSpec(
        requirements=cuda.runtime_requirements,
        build_packages=("build-essential", "cmake", "ninja-build") if development else (),
        cuda_toolkit=development,
    )


def compose_specs(deps: tuple[Capability, ...], specs: tuple[ProviderSpec, ...]) -> ProviderSpec:
    """Combine independent provider declarations without independently installing them."""
    return ProviderSpec(
        deps,
        tuple(sorted({value for spec in specs for value in spec.requirements})),
        tuple(value for spec in specs for value in spec.uv_options),
        tuple(sorted({value for spec in specs for value in spec.system_packages})),
        tuple(sorted({value for spec in specs for value in spec.build_packages})),
        any(spec.cuda_toolkit for spec in specs),
        any(spec.llama_source for spec in specs),
    )


def provider_spec(
    deps: tuple[Capability, ...],
    acceleration: Acceleration,
    target: Target,
    *,
    llama_source: bool = False,
    cuda_version: str | None = None,
    architectures: tuple[str, ...] = (),
) -> ProviderSpec:
    """Compose only requested providers; incompatible combinations fail before installation."""
    deps = expand_capabilities(deps)
    if set(deps) & CUDA_ONLY and acceleration != Acceleration.CUDA:
        raise incompatible("TensorRT, CUDA libraries and ONNX Runtime GPU require CUDA.")
    if Capability.ONNX in deps and Capability.ONNX_GPU in deps:
        raise incompatible("CPU and GPU ONNX Runtime distributions share an import namespace.")
    if acceleration == Acceleration.APPLE and target.os != "macos":
        raise incompatible("Apple acceleration requires native macOS.")
    cuda = policy_for(cuda_version) if acceleration == Acceleration.CUDA else None
    if cuda and Capability.LLAMA_CPP in deps and not llama_source and not cuda.llama_wheel:
        raise incompatible(f"No curated llama.cpp wheel for CUDA {cuda.version}.")
    if cuda and llama_source and not architectures:
        raise incompatible("CUDA source compilation requires detected compute architectures.")
    specs = [media_spec(deps, target, cuda)]
    if Capability.TORCH in deps:
        specs.append(torch_spec(acceleration, target, cuda))
    if Capability.TRT in deps:
        assert cuda is not None
        specs.append(trt_spec(deps, target, cuda))
    if Capability.LLAMA_CPP in deps or Capability.LLAMA_SERVER in deps:
        specs.append(llama_spec(deps, acceleration, llama_source, cuda, architectures))
    if Capability.CUDA_RUNTIME in deps:
        assert cuda is not None
        specs.append(cuda_spec(deps, cuda))
    return compose_specs(deps, tuple(specs))
