"""Typed onnx conversion arguments."""
from pathlib import Path
from typing import Literal
from pydantic import Field

from sinapsis_framework_converter.schemas.base import BackendOptions, ShapeProfile


class ONNXTRTConverterArgs(BackendOptions):
    """Compile ONNX to native TensorRT without Torch. Precision is encoded by the input graph.

    Attributes:
        workspace_size_mb (int): Workspace limit in MiB.
        optimization_level (int): Builder optimization level.
        allow_tf32 (bool): Allow TF32 Tensor Core math for FP32 operations.
        optimization_profiles (dict[str, ShapeProfile]): Min/opt/max shapes by input name for dynamic input tensors.
    """

    workspace_size_mb: int = Field(default=1024, gt=0)
    optimization_level: int = Field(default=3, ge=0, le=5)
    allow_tf32: bool = True
    optimization_profiles: dict[str, ShapeProfile] = Field(default_factory=dict)


class ONNXModelOptimizerArgs(BackendOptions):
    """Apply ONNX Runtime graph optimizations for CPU deployment.

    Attributes:
        level (Literal["basic", "extended", "all"]): Graph optimization level; all can specialize to host hardware.
    """

    level: Literal["basic", "extended", "all"] = "extended"


class ONNXModelQuantizerArgs(BackendOptions):
    """Apply ONNX Runtime dynamic weight quantization.

    Attributes:
        weight_type (Literal["QInt8", "QUInt8"]): Quantized weight type.
        per_channel (bool): Use per-channel weight quantization.
    """

    weight_type: Literal["QInt8", "QUInt8"] = "QInt8"
    per_channel: bool = False


class ONNXORTConverterArgs(BackendOptions):
    """Convert ONNX to ORT format and retain generated operator configuration.

    Attributes:
        optimization_style (Literal["Fixed", "Runtime"]): ORT optimization style.
    """

    optimization_style: Literal["Fixed", "Runtime"] = "Fixed"


class ONNXOpenVINOConverterArgs(BackendOptions):
    """Convert ONNX to OpenVINO IR with its paired weights file.

    Attributes:
        compress_to_fp16 (bool): Compress floating point weights to FP16.
    """

    compress_to_fp16: bool = True


class ONNXModelAutoCasterArgs(BackendOptions):
    """Select mixed precision using ModelOpt AutoCast.

    Attributes:
        low_precision_type (Literal["fp16", "bf16"]): Target precision for eligible operations.
        keep_io_types (bool): Preserve original model input/output types.
        calibration_data (Path | None): Optional local NPZ file or directory of NPZ batches.
        nodes_to_exclude (list[str]): Node name patterns to retain in full precision.
        op_types_to_exclude (list[str]): Operation types to retain in full precision.
        calibrate_per_node (bool): Reduce calibration memory by processing nodes separately.
    """

    low_precision_type: Literal["fp16", "bf16"] = "fp16"
    keep_io_types: bool = True
    calibration_data: Path | None = None
    nodes_to_exclude: list[str] = Field(default_factory=list)
    op_types_to_exclude: list[str] = Field(default_factory=list)
    calibrate_per_node: bool = False


class ONNXModelOptQuantizerArgs(BackendOptions):
    """Calibrate and explicitly quantize an ONNX graph with ModelOpt.

    Attributes:
        calibration_data_path (Path): Representative local NPZ or NPY tensors, never random calibration.
        quantize_mode (Literal["int8", "fp8"]): Q/DQ target type; FP8 requires compatible deployment hardware.
        calibration_method (Literal["entropy", "max"] | None): Defaults to entropy for INT8 and max for FP8.
        high_precision_dtype (Literal["fp32", "fp16", "bf16"]): Precision of unquantized operations.
        nodes_to_exclude (list[str]): Node name patterns to exclude from quantization.
        op_types_to_exclude (list[str]): Operation types to exclude from quantization.
        calibrate_per_node (bool): Reduce calibration memory by processing nodes separately.
    """

    calibration_data_path: Path
    quantize_mode: Literal["int8", "fp8"] = "int8"
    calibration_method: Literal["entropy", "max"] | None = None
    high_precision_dtype: Literal["fp32", "fp16", "bf16"] = "fp32"
    nodes_to_exclude: list[str] = Field(default_factory=list)
    op_types_to_exclude: list[str] = Field(default_factory=list)
    calibrate_per_node: bool = False
