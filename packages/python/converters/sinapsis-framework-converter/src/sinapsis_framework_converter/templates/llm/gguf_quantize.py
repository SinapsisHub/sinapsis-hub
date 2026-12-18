"""Quantize an existing GGUF model using llama-quantize."""
from typing import ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import GGUFModelQuantizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class GGUFModelQuantizer(FrameworkConverterBase):
    """Quantize an existing GGUF model using llama-quantize.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for GGUFModelQuantizer.

        Attributes:
            conversion_args (GGUFModelQuantizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: GGUFModelQuantizerArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'gguf-quantize'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.GGUF, Tags.QUANTIZATION],
    )

    def conversion_args(self) -> GGUFModelQuantizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
