"""Select a supported CUDA family from hardware and provider requirements."""

import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.constants import AUTO, MANAGED_PLATFORM_HINT
from sinapsis_infra.core.errors import CompatibilityError
from sinapsis_infra.core.models import Backend, Capability, Host, ProvisionRequest


def version_parts(version: str) -> tuple[int, int]:
    """Parse a major/minor pair without using floating-point ordering."""
    if not re.fullmatch(r"\d+\.\d+", version):
        raise CompatibilityError(f"Expected numeric major.minor version, got {version!r}.")
    major, minor = version.split(".")
    return int(major), int(minor)


@dataclass(frozen=True, slots=True)
class CudaPolicy:
    """One curated family and its candidate distribution sources."""

    version: str
    min_compute: str
    max_compute: str
    development_image: str
    torch: str | None = None
    trt: str | None = None
    torch_trt: str | None = None
    llama_wheel: bool = False
    onnx: bool = False
    trt_min_compute: str | None = None
    onnx_min_compute: str | None = None
    cublas_range: str | None = None

    @property
    def major(self) -> int:
        """CUDA ABI major."""
        return version_parts(self.version)[0]

    @property
    def variant(self) -> str:
        """Wheel index variant."""
        return "cu" + self.version.replace(".", "")

    @property
    def runtime_requirements(self) -> tuple[str, ...]:
        """Pin the runtime minor and constrain cuBLAS to the compatible ABI."""
        major, minor = version_parts(self.version)
        suffix = f"-cu{major}" if major < 13 else ""
        bounds = f">={self.version},<{major}.{minor + 1}"
        return (f"nvidia-cuda-runtime{suffix}{bounds}", f"nvidia-cublas{suffix}{self.cublas_range or bounds}")

    @property
    def trt_distribution(self) -> str:
        """Explicit TensorRT CUDA ABI distribution."""
        return f"tensorrt-cu{self.major}"


@lru_cache(maxsize=1)
def policies() -> tuple[CudaPolicy, ...]:
    """Load bundled, versioned policy data; highest compatible family first."""
    data = tomllib.loads(files("sinapsis_infra.hardware").joinpath("cuda-policy.toml").read_text(encoding="utf-8"))
    if data["schema_version"] != 1:
        raise CompatibilityError("Unsupported CUDA policy schema.")
    return tuple(
        sorted(
            (CudaPolicy(version, **fields) for version, fields in data["versions"].items()),
            key=lambda item: version_parts(item.version),
            reverse=True,
        )
    )


def policy_for(version: str | None) -> CudaPolicy:
    """Look up a resolved family; never silently substitute a default."""
    for policy in policies():
        if policy.version == version:
            return policy
    raise CompatibilityError(
        f"Unsupported CUDA family: {version!r}. Supported: {', '.join(p.version for p in policies())}."
    )


def compute_architectures(host: Host) -> tuple[str, ...]:
    """Return actual visible NVIDIA architectures for native/CMake builds."""
    values = [gpu.compute_capability for gpu in host.gpus if gpu.vendor == "nvidia"]
    if not values or any(value is None or not re.fullmatch(r"\d+\.\d+", value) for value in values):
        raise CompatibilityError("Cannot determine NVIDIA compute capability; update nvidia-smi or GPU access.")
    return tuple(sorted({value.replace(".", "") for value in values if value is not None}, key=int))


def rejection_reason(
    policy: CudaPolicy, host: Host, deps: tuple[Capability, ...], request: ProvisionRequest, backend: Backend
) -> str | None:
    """Explain why a candidate cannot satisfy the detected target and providers."""
    if host.driver_cuda is None or version_parts(policy.version) > version_parts(host.driver_cuda):
        return f"driver reports {host.driver_cuda or 'unknown'}"
    for gpu in host.gpus:
        if gpu.vendor == "nvidia" and gpu.compute_capability is not None:
            minimum = version_parts(policy.min_compute)
            if Capability.TRT in deps and policy.trt_min_compute:
                minimum = max(minimum, version_parts(policy.trt_min_compute))
            if Capability.ONNX_GPU in deps and policy.onnx_min_compute:
                minimum = max(minimum, version_parts(policy.onnx_min_compute))
            if Capability.LLAMA_CPP in deps or Capability.LLAMA_SERVER in deps:
                minimum = max(minimum, (6, 0))
            if not minimum <= version_parts(gpu.compute_capability) <= version_parts(policy.max_compute):
                return f"{gpu.name} compute capability {gpu.compute_capability} outside candidate range"
    for capability, available in (
        (Capability.TORCH, policy.torch),
        (Capability.TRT, policy.trt),
        (Capability.TORCH_TRT, policy.torch_trt),
        (Capability.ONNX_GPU, policy.onnx),
    ):
        if capability in deps and not available:
            return f"no curated {capability} distribution"
    if Capability.LLAMA_CPP in deps and not policy.llama_wheel and not request.allow_source_build:
        return "no curated llama binding wheel; use --allow-source-build"
    needs_toolkit = Capability.CUDA_DEVEL in deps or (Capability.LLAMA_CPP in deps and not policy.llama_wheel)
    if backend == Backend.VENV and needs_toolkit and host.toolkit_cuda != policy.version:
        return f"native compilation requires matching nvcc on PATH (found {host.toolkit_cuda or 'none'})"
    return None


def candidates(
    host: Host, deps: tuple[Capability, ...], request: ProvisionRequest, backend: Backend
) -> tuple[CudaPolicy, ...]:
    """Filter and rank candidates without ever overriding an explicit version."""
    compute_architectures(host)
    selected = policies() if request.cuda_version == AUTO else (policy_for(request.cuda_version),)
    eligible: list[CudaPolicy] = []
    rejected: list[str] = []
    for policy in selected:
        reason = rejection_reason(policy, host, deps, request, backend)
        if reason is None:
            eligible.append(policy)
        else:
            rejected.append(f"{policy.version}: {reason}")
    if not eligible:
        raise CompatibilityError(f"No compatible CUDA profile ({'; '.join(rejected)}). {MANAGED_PLATFORM_HINT}")
    sinapsis_logger.debug("Rejected CUDA profiles: {}", rejected)
    return tuple(eligible)
