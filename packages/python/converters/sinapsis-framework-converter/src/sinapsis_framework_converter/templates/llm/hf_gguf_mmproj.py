"""Export a supported multimodal checkpoint as a language GGUF plus a companion projector GGUF."""
from typing import ClassVar
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceGGUFMultimodalConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceGGUFMultimodalConverter(FrameworkConverterBase):
    """Export a supported multimodal checkpoint as a language GGUF plus a companion projector GGUF.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceGGUFMultimodalConverter.

        Attributes:
            conversion_args (HuggingFaceGGUFMultimodalConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceGGUFMultimodalConverterArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-gguf-mmproj'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.GGUF, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceGGUFMultimodalConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
