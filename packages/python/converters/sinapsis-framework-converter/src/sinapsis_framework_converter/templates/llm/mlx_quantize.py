"""Quantize a local full-precision MLX checkpoint."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import MLXModelQuantizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class MLXModelQuantizer(FrameworkConverterBase):
    """Quantize a local full-precision MLX checkpoint.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for MLXModelQuantizer.

        Attributes:
            conversion_args (MLXModelQuantizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: MLXModelQuantizerArgs = Field(default_factory=MLXModelQuantizerArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'mlx-quantize'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.MLX, Tags.QUANTIZATION],
    )

    def conversion_args(self) -> MLXModelQuantizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
