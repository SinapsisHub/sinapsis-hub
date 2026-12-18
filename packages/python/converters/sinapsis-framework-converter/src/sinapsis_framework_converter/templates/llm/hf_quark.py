"""Quantize Hugging Face Safetensors directly with AMD Quark file-to-file quantization."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceQuarkQuantizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceQuarkQuantizer(FrameworkConverterBase):
    """Quantize Hugging Face Safetensors directly with AMD Quark file-to-file quantization.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceQuarkQuantizer.

        Attributes:
            conversion_args (HuggingFaceQuarkQuantizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceQuarkQuantizerArgs = Field(default_factory=HuggingFaceQuarkQuantizerArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-quark'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.QUANTIZATION],
    )

    def conversion_args(self) -> HuggingFaceQuarkQuantizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
