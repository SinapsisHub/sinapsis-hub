"""Native Core AI graph inference on supported Apple platforms."""
from typing import Literal

from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase, InferenceAttributes, ImageInferenceMixin
from sinapsis_coreai.runtime import ModelRuntime


class CoreAIInferenceAttributes(InferenceAttributes):
    """Core AI options.

    Attributes:
        function_name (str): Named function inside the aimodel asset.
    """
    function_name: str = Field(default="main", min_length=1)


class CoreAIInference(GraphInferenceBase):
    """Execute the preconverted model on bound packet contents; preserve other packets."""

    AttributesBaseModel = CoreAIInferenceAttributes
    attributes: CoreAIInferenceAttributes
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Models", "CoreAI"])

    def load_runtime(self) -> ModelRuntime:
        """Load a persistent backend session."""
        return ModelRuntime(self.attributes.model_path, self.attributes.function_name)


class CoreAIImageInference (ImageInferenceMixin, CoreAIInference):
    """Infer on each preprocessed HWC image; replace numerical content in its packet."""

    class AttributesBaseModel(CoreAIInferenceAttributes):
        """Image input configuration.

        Attributes:
            input_name (str): Model input tensor name.
            layout (Literal): Batch layout expected by model.
        """

        input_name: str = Field(default="images", min_length=1)
        layout: Literal["NCHW", "NHWC"] = "NCHW"

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Image", "CoreAI"])
