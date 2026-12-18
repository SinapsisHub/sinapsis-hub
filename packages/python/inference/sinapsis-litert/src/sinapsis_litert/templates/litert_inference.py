"""LiteRT CompiledModel inference without TensorFlow."""
from typing import Literal

from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase, InferenceAttributes, ImageInferenceMixin
from sinapsis_litert.runtime import ModelRuntime


class LiteRTInferenceAttributes(InferenceAttributes):
    """LiteRT signature options.

    Attributes:
        signature (str): Exported model signature name.
        accelerator (Literal): CPU or GPU accelerator.
        output_shapes (dict): Explicit static shapes from the model signature.
        output_dtypes (dict): Explicit output dtypes.
    """
    signature: str = "serving_default"
    accelerator: Literal["CPU", "GPU"] = "CPU"
    output_shapes: dict[str, list[int]]
    output_dtypes: dict[str, Literal["float32", "int32", "int8"]]


class LiteRTInference(GraphInferenceBase):
    """Execute the preconverted model on bound packet contents; preserve other packets."""

    AttributesBaseModel = LiteRTInferenceAttributes
    attributes: LiteRTInferenceAttributes
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Models", "LiteRT"])

    def load_runtime(self) -> ModelRuntime:
        """Load a persistent backend session."""
        return ModelRuntime(self.attributes.model_path, self.attributes.signature, self.attributes.accelerator, self.attributes.output_shapes, self.attributes.output_dtypes)


class LiteRTImageInference (ImageInferenceMixin, LiteRTInference):
    """Infer on each preprocessed HWC image; replace numerical content in its packet."""

    class AttributesBaseModel(LiteRTInferenceAttributes):
        """Image input configuration.

        Attributes:
            input_name (str): Model input tensor name.
            layout (Literal): Batch layout expected by model.
        """

        input_name: str = Field(default="images", min_length=1)
        layout: Literal["NCHW", "NHWC"] = "NCHW"

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                     tags=["Inference", "Image", "LiteRT"])
