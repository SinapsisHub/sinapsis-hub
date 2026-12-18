"""Apply ONNX Runtime dynamic weight quantization."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import ONNXModelQuantizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class ONNXModelQuantizer(FrameworkConverterBase):
    """Apply ONNX Runtime dynamic weight quantization.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for ONNXModelQuantizer.

        Attributes:
            conversion_args (ONNXModelQuantizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: ONNXModelQuantizerArgs = Field(default_factory=ONNXModelQuantizerArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'onnx-quantize'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.ONNX, Tags.QUANTIZATION],
    )

    def conversion_args(self) -> ONNXModelQuantizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
