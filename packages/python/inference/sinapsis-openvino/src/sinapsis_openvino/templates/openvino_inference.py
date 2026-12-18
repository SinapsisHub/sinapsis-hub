"""Persistent OpenVINO inference on Intel and supported devices."""
from typing import Literal

from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase, InferenceAttributes, ImageInferenceMixin
from sinapsis_openvino.runtime import ModelRuntime


class OpenVINOInferenceAttributes(InferenceAttributes):
    """OpenVINO options.

    Attributes:
        device (str): Explicit OpenVINO target, such as CPU, GPU or NPU.
    """
    device: str = Field(default="CPU", min_length=1)


class OpenVINOInference(GraphInferenceBase):
    """Execute the preconverted model on bound packet contents; preserve other packets."""

    AttributesBaseModel = OpenVINOInferenceAttributes
    attributes: OpenVINOInferenceAttributes
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Models", "OpenVINO"])

    def load_runtime(self) -> ModelRuntime:
        """Load a persistent backend session."""
        return ModelRuntime(self.attributes.model_path, self.attributes.device)


class OpenVINOImageInference (ImageInferenceMixin, OpenVINOInference):
    """Infer on each preprocessed HWC image; replace numerical content in its packet."""

    class AttributesBaseModel(OpenVINOInferenceAttributes):
        """Image input configuration.

        Attributes:
            input_name (str): Model input tensor name.
            layout (Literal): Batch layout expected by model.
        """

        input_name: str = Field(default="images", min_length=1)
        layout: Literal["NCHW", "NHWC"] = "NCHW"

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Image", "OpenVINO"])
