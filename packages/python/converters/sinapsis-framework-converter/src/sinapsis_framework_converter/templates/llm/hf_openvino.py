"""Export a supported causal language model to OpenVINO with optional weight compression."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceOpenVINOConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceOpenVINOConverter(FrameworkConverterBase):
    """Export a supported causal language model to OpenVINO with optional weight compression.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceOpenVINOConverter.

        Attributes:
            conversion_args (HuggingFaceOpenVINOConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceOpenVINOConverterArgs = Field(default_factory=HuggingFaceOpenVINOConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-openvino'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.OPENVINO, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceOpenVINOConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
