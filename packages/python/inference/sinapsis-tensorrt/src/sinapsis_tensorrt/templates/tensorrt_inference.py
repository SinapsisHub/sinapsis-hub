"""Native TensorRT inference with persistent CUDA Python resources."""
from typing import Literal

from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase, InferenceAttributes, ImageInferenceMixin
from sinapsis_tensorrt.runtime import ModelRuntime


class TensorRTInferenceAttributes(InferenceAttributes):
    """Native TensorRT options.

    Attributes:
        device_id (int): CUDA device ordinal.
        profile_index (int): Engine optimization profile.
        offload_to_numpy (bool): Return host arrays; false retains owned local CUDA DLPack content.
    """
    device_id: int = Field(default=0, ge=0)
    profile_index: int = Field(default=0, ge=0)
    offload_to_numpy: bool = True


class TensorRTInference(GraphInferenceBase):
    """Execute the preconverted model on bound packet contents; preserve other packets."""

    AttributesBaseModel = TensorRTInferenceAttributes
    attributes: TensorRTInferenceAttributes
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Models", "TensorRT"])

    def load_runtime(self) -> ModelRuntime:
        """Load a persistent backend session."""
        return ModelRuntime(self.attributes.model_path, self.attributes.device_id, self.attributes.profile_index,
                            self.attributes.offload_to_numpy)


class TensorRTImageInference (ImageInferenceMixin, TensorRTInference):
    """Infer on each preprocessed HWC image; replace numerical content in its packet."""

    class AttributesBaseModel(TensorRTInferenceAttributes):
        """Image input configuration.

        Attributes:
            input_name (str): Model input tensor name.
            layout (Literal): Batch layout expected by model.
        """

        input_name: str = Field(default="images", min_length=1)
        layout: Literal["NCHW", "NHWC"] = "NCHW"

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Image", "TensorRT"])
