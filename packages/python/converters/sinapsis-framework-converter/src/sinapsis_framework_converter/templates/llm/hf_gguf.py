"""Export a local Hugging Face checkpoint to GGUF using a pinned llama.cpp script."""
from typing import ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceGGUFConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceGGUFConverter(FrameworkConverterBase):
    """Export a local Hugging Face checkpoint to GGUF using a pinned llama.cpp script.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceGGUFConverter.

        Attributes:
            conversion_args (HuggingFaceGGUFConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceGGUFConverterArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-gguf'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.GGUF, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceGGUFConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
