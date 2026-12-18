"""Typed pytorch conversion arguments."""
from pydantic import Field

from sinapsis_framework_converter.schemas.base import BackendOptions


class TorchONNXConverterArgs(BackendOptions):
    """Export a trusted torch.export program to ONNX with the modern Dynamo exporter.

    Attributes:
        opset_version (int | None): ONNX opset; None selects the exporter default.
    """

    opset_version: int | None = Field(default=None, ge=18)


class TorchTRTConverterArgs(BackendOptions):
    """Compile a trusted exported program using the Torch-TensorRT Dynamo frontend.

    Attributes:
        workspace_size_mb (int): Workspace size in MiB.
        optimization_level (int): TensorRT builder optimization level.
        require_full_compilation (bool): Reject graphs that require PyTorch fallback.
        allow_tf32 (bool): Allow TF32 Tensor Core math for FP32 operations.
    """

    workspace_size_mb: int = Field(default=1024, gt=0)
    optimization_level: int = Field(default=3, ge=0, le=5)
    require_full_compilation: bool = True
    allow_tf32: bool = True


class TorchOpenVINOConverterArgs(BackendOptions):
    """Convert a trusted exported PyTorch program to OpenVINO IR.

    Attributes:
        compress_to_fp16 (bool): Compress floating point weights to FP16.
    """

    compress_to_fp16: bool = True
