"""ExecuTorch host Python inference for pre-exported programs."""
from typing import Literal

from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase, InferenceAttributes, ImageInferenceMixin
from sinapsis_executorch.runtime import ModelRuntime


class ExecuTorchInferenceAttributes(InferenceAttributes):
    """ExecuTorch method options.

    Attributes:
        method (str): Exported method name.
        input_names (list[str]): Positional input names in exported order.
        output_names (list[str]): Positional output names in exported order.
    """
    method: str = "forward"
    input_names: list[str] = Field(min_length=1)
    output_names: list[str] = Field(min_length=1)


class ExecuTorchInference(GraphInferenceBase):
    """Execute the preconverted model on bound packet contents; preserve other packets."""

    AttributesBaseModel = ExecuTorchInferenceAttributes
    attributes: ExecuTorchInferenceAttributes
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Models", "ExecuTorch"])

    def load_runtime(self) -> ModelRuntime:
        """Load a persistent backend session."""
        return ModelRuntime(self.attributes.model_path, self.attributes.method, self.attributes.input_names, self.attributes.output_names)


class ExecuTorchImageInference (ImageInferenceMixin, ExecuTorchInference):
    """Infer on each preprocessed HWC image; replace numerical content in its packet."""

    class AttributesBaseModel(ExecuTorchInferenceAttributes):
        """Image input configuration.

        Attributes:
            input_name (str): Model input tensor name.
            layout (Literal): Batch layout expected by model.
        """

        input_name: str = Field(default="images", min_length=1)
        layout: Literal["NCHW", "NHWC"] = "NCHW"

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Image", "ExecuTorch"])
