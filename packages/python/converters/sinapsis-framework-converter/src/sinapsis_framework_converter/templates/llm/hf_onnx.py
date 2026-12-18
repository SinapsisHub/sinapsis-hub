"""Export a supported Hugging Face model to ONNX graphs and companion files."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceONNXConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceONNXConverter(FrameworkConverterBase):
    """Export a supported Hugging Face model to ONNX graphs and companion files.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceONNXConverter.

        Attributes:
            conversion_args (HuggingFaceONNXConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceONNXConverterArgs = Field(default_factory=HuggingFaceONNXConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-onnx'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.ONNX, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceONNXConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
