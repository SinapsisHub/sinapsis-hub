"""Torch managed runtime provider policies."""

from sinapsis_infra.core.models import Acceleration, Target
from sinapsis_infra.hardware.cuda import CudaPolicy
from sinapsis_infra.runtimes.spec import ProviderSpec, incompatible

TORCH_VERSION = "2.9.0"
TORCH_INDEX = "https://download.pytorch.org/whl"


def torch_requirements(
    acceleration: Acceleration, target: Target, cuda: CudaPolicy | None
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Select a curated release-family candidate and its package source."""
    if target.os == "macos" or (target.architecture == "arm64" and acceleration == Acceleration.CPU):
        return (f"torch=={TORCH_VERSION}",), ()
    variant = cuda.variant if cuda else "cpu"
    version = cuda.torch if cuda else TORCH_VERSION
    if version is None:
        raise incompatible("No PyTorch distribution in selected CUDA profile.")
    pin = f"{version}+{variant}"
    return (f"torch=={pin}",), ("--torch-backend", variant)


def torch_spec(acceleration: Acceleration, target: Target, cuda: CudaPolicy | None) -> ProviderSpec:
    """Supply the hardware-specific PyTorch distribution and loader libraries."""
    requirements, options = torch_requirements(acceleration, target, cuda)
    return ProviderSpec(requirements=requirements, uv_options=options, system_packages=("libgomp1", "libstdc++6"))
