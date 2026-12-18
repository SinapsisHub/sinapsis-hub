"""Compress a local Hugging Face checkpoint with LLM Compressor."""
from typing import ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceModelQuantizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceModelQuantizer(FrameworkConverterBase):
    """Compress a local Hugging Face checkpoint with LLM Compressor.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceModelQuantizer.

        Attributes:
            conversion_args (HuggingFaceModelQuantizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceModelQuantizerArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-compressed'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.LLM_COMPRESSOR, Tags.QUANTIZATION],
    )

    def conversion_args(self) -> HuggingFaceModelQuantizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
