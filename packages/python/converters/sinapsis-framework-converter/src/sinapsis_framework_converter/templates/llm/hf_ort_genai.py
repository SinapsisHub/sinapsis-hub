"""Build an ONNX Runtime GenAI model directory from a supported local checkpoint."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceORTGenAIConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceORTGenAIConverter(FrameworkConverterBase):
    """Build an ONNX Runtime GenAI model directory from a supported local checkpoint.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceORTGenAIConverter.

        Attributes:
            conversion_args (HuggingFaceORTGenAIConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceORTGenAIConverterArgs = Field(default_factory=HuggingFaceORTGenAIConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-ort-genai'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceORTGenAIConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
