"""Quantize a local causal language model to a Transformers bitsandbytes checkpoint."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceBitsAndBytesQuantizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceBitsAndBytesQuantizer(FrameworkConverterBase):
    """Quantize a local causal language model to a Transformers bitsandbytes checkpoint.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceBitsAndBytesQuantizer.

        Attributes:
            conversion_args (HuggingFaceBitsAndBytesQuantizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceBitsAndBytesQuantizerArgs = Field(default_factory=HuggingFaceBitsAndBytesQuantizerArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-bitsandbytes'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.QUANTIZATION],
    )

    def conversion_args(self) -> HuggingFaceBitsAndBytesQuantizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
