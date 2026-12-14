"""Media managed runtime provider policies."""

from sinapsis_infra.core.models import Capability, Target
from sinapsis_infra.hardware.cuda import CudaPolicy
from sinapsis_infra.runtimes.spec import ProviderSpec, incompatible


def media_spec(deps: tuple[Capability, ...], target: Target, cuda: CudaPolicy | None) -> ProviderSpec:
    """Resolve ONNX and the optional media/system-library capabilities."""
    requirements: list[str] = []
    system: list[str] = []
    if Capability.ONNX_GPU in deps:
        if cuda is None or not cuda.onnx:
            raise incompatible("No ONNX Runtime GPU distribution in selected CUDA profile.")
        requirements.extend(
            ("onnxruntime-gpu>=1.21,<1.27", f"nvidia-cudnn-cu{cuda.major}>=9,<10", *cuda.runtime_requirements)
        )
    if Capability.ONNX in deps:
        requirements.append("onnxruntime>=1.21,<2")
    if Capability.ONNX in deps or Capability.ONNX_GPU in deps:
        system.extend(("libgomp1", "libstdc++6"))
    if Capability.FFMPEG in deps:
        system.append("ffmpeg")
    if Capability.OPENCV in deps and target.os == "linux":
        system.extend(("libgl1", "libglib2.0-0t64"))
    return ProviderSpec(requirements=tuple(requirements), system_packages=tuple(system))
