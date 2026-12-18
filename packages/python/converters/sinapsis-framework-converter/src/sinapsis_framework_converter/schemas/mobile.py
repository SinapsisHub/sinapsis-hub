"""Typed mobile conversion arguments."""
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from sinapsis_framework_converter.schemas.base import BackendOptions


class TorchCoreMLConverterArgs(BackendOptions):
    """Convert a trusted exported program to an Apple Core ML ML Program.

    Attributes:
        deployment_target (Literal["iOS17", "iOS18"]): Minimum Apple deployment target.
        compute_precision (Literal["float16", "float32"]): Internal compute precision.
    """

    deployment_target: Literal["iOS17", "iOS18"] = "iOS18"
    compute_precision: Literal["float16", "float32"] = "float16"


class CoreMLModelOptimizerArgs(BackendOptions):
    """Compress Core ML ML Program weights using linear quantization.

    Attributes:
        weight_dtype (Literal["int8", "int4"]): Weight quantization data type.
    """

    weight_dtype: Literal["int8", "int4"] = "int8"


class TorchLiteRTConverterArgs(BackendOptions):
    """Convert a trusted exported program to LiteRT with LiteRT Torch.
    """


class TorchExecuTorchConverterArgs(BackendOptions):
    """Lower a trusted exported program, optionally calibrating XNNPACK INT8.

    calibration_data is a trusted NPZ containing one array per positional model
    input. Its leading dimension concatenates complete calibration batches.
    calibration_keys is the explicit input order (defaults to export signature).
    """

    quantization: Literal["none", "int8"] = "none"
    calibration_data: Path | None = None
    calibration_keys: list[str] | None = None

    @model_validator(mode="after")
    def validate_calibration(self) -> "TorchExecuTorchConverterArgs":
        """Require calibration only for the calibrated export route."""
        if (self.quantization == "int8") != (self.calibration_data is not None):
            raise ValueError("INT8 requires calibration_data; FP32 does not accept it")
        if self.calibration_keys is not None and (
            self.calibration_data is None or not self.calibration_keys
            or len(set(self.calibration_keys)) != len(self.calibration_keys)
        ):
            raise ValueError("calibration_keys requires calibration data and distinct nonempty keys")
        return self


class LiteRTModelOptimizerArgs(BackendOptions):
    """Convert and calibrate a TensorFlow SavedModel for integer LiteRT deployment.

    Attributes:
        calibration_data (Path): NPZ file containing batched representative arrays keyed by input name.
        integer_io (bool): Expose int8 rather than floating point inputs and outputs.
    """

    calibration_data: Path
    integer_io: bool = False
