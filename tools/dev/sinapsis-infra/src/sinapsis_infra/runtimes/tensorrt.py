"""Tensorrt managed runtime provider policies."""

from sinapsis_infra.core.models import Capability, Target
from sinapsis_infra.hardware.cuda import CudaPolicy
from sinapsis_infra.runtimes.spec import ProviderSpec, incompatible
from sinapsis_infra.runtimes.torch import TORCH_INDEX

NVIDIA_INDEX = "https://pypi.nvidia.com"


def trt_spec(deps: tuple[Capability, ...], target: Target, cuda: CudaPolicy) -> ProviderSpec:
    """Use an explicitly selected CUDA ABI TensorRT distribution."""
    if cuda.trt is None:
        raise incompatible("No TensorRT distribution in selected CUDA profile.")
    requirements = [f"{cuda.trt_distribution}=={cuda.trt}", *cuda.runtime_requirements]
    options = ["--index", NVIDIA_INDEX, "--no-binary", cuda.trt_distribution, "--no-binary", "tensorrt"]
    if Capability.TORCH_TRT in deps:
        if target.os == "windows":
            raise incompatible("Torch-TensorRT on native Windows is not in the initial supported matrix.")
        if cuda.torch_trt is None:
            raise incompatible("No Torch-TensorRT distribution in selected CUDA profile.")
        requirements.append(f"torch-tensorrt=={cuda.torch_trt}+{cuda.variant}")
        options.extend(("--index", f"{TORCH_INDEX}/{cuda.variant}"))
    return ProviderSpec(
        requirements=tuple(requirements), uv_options=tuple(options), system_packages=("libgomp1", "libstdc++6")
    )
