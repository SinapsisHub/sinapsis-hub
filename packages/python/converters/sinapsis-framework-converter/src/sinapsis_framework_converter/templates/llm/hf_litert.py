"""Export a supported local language model into a LiteRT-LM bundle directory."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceLiteRTConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceLiteRTConverter(FrameworkConverterBase):
    """Export a supported local language model into a LiteRT-LM bundle directory.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceLiteRTConverter.

        Attributes:
            conversion_args (HuggingFaceLiteRTConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceLiteRTConverterArgs = Field(default_factory=HuggingFaceLiteRTConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-litert'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.LITERT, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceLiteRTConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
