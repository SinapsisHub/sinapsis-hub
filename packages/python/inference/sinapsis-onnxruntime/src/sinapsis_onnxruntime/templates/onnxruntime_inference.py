"""Persistent ONNX Runtime inference on preconverted graphs."""
from typing import Literal

from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase, InferenceAttributes, ImageInferenceMixin
from sinapsis_onnxruntime.runtime import ModelRuntime


class ONNXRuntimeInferenceAttributes(InferenceAttributes):
    """Runtime provider options.

    Attributes:
        provider (Literal): Requested execution provider; no automatic GPU fallback.
        device_id (int): Accelerator ordinal.
    """
    provider: Literal["CPUExecutionProvider", "CUDAExecutionProvider"] = "CPUExecutionProvider"
    device_id: int = Field(default=0, ge=0)


class ONNXRuntimeInference(GraphInferenceBase):
    """Execute the preconverted model on bound packet contents; preserve other packets."""

    AttributesBaseModel = ONNXRuntimeInferenceAttributes
    attributes: ONNXRuntimeInferenceAttributes
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Models", "ONNXRuntime"])

    def load_runtime(self) -> ModelRuntime:
        """Load a persistent backend session."""
        return ModelRuntime(self.attributes.model_path, self.attributes.provider, self.attributes.device_id)


class ONNXRuntimeImageInference (ImageInferenceMixin, ONNXRuntimeInference):
    """Infer on each preprocessed HWC image; replace numerical content in its packet."""

    class AttributesBaseModel(ONNXRuntimeInferenceAttributes):
        """Image input configuration.

        Attributes:
            input_name (str): Model input tensor name.
            layout (Literal): Batch layout expected by model.
        """

        input_name: str = Field(default="images", min_length=1)
        layout: Literal["NCHW", "NHWC"] = "NCHW"

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Image", "ONNXRuntime"])
