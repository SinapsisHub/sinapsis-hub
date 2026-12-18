"""Typed tensorflow conversion arguments."""
from typing import Literal

from sinapsis_framework_converter.schemas.base import BackendOptions


class KerasTensorFlowConverterArgs(BackendOptions):
    """Export a trusted Keras v3 model to a TensorFlow SavedModel.
    """


class TensorFlowLiteRTConverterArgs(BackendOptions):
    """Convert a TensorFlow SavedModel to a LiteRT flatbuffer.

    Attributes:
        quantization (Literal["none", "float16", "dynamic"]): Supported post-training quantization mode.
    """

    quantization: Literal["none", "float16", "dynamic"] = "none"
