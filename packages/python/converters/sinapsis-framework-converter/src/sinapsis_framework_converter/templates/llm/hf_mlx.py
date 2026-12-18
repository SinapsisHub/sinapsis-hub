"""Convert a local Hugging Face language model to MLX format."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceMLXConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceMLXConverter(FrameworkConverterBase):
    """Convert a local Hugging Face language model to MLX format.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceMLXConverter.

        Attributes:
            conversion_args (HuggingFaceMLXConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceMLXConverterArgs = Field(default_factory=HuggingFaceMLXConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-mlx'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.MLX, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceMLXConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
