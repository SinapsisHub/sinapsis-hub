"""Apple export options with explicit local, model-ready representative inputs."""
from pathlib import Path
from typing import Literal

from pydantic import Field
from sinapsis_framework_converter.schemas.base import BackendOptions


class TorchCoreAIConverterArgs(BackendOptions):
    """Names in the flattened exported program's input/output order.

    Attributes:
        input_names (list[str]): Core AI input tensor names.
        output_names (list[str]): Core AI output tensor names.
    """
    input_names: list[str] = Field(min_length=1)
    output_names: list[str] = Field(min_length=1)


class HuggingFaceAppleArgs(BackendOptions):
    """Restricted HF export for supported encoder/classifier models.

    Attributes:
        task (Literal): Sequence classification, image classification or encoder features.
        sample_inputs (Path): NPZ of model-ready named arrays in the expected dtype/layout.
    """
    task: Literal["text-classification", "image-classification", "feature-extraction"]
    sample_inputs: Path


class HuggingFaceCoreMLConverterArgs(HuggingFaceAppleArgs):
    """Core ML conversion settings.

    Attributes:
        deployment_target (Literal): Minimum Apple deployment target.
        compute_precision (Literal): ML Program compute precision.
    """
    deployment_target: Literal["iOS17", "iOS18"] = "iOS18"
    compute_precision: Literal["float16", "float32"] = "float16"


class HuggingFaceCoreAIConverterArgs(HuggingFaceAppleArgs):
    """Core AI conversion settings; names derived from the explicit NPZ inputs."""


class CoreAIModelOptimizerArgs(HuggingFaceAppleArgs):
    """Weight palettization of a supported source HF model before Core AI export.

    Uses the maintained upstream W4 preset. Does not mutate a compiled aimodel.
    """
