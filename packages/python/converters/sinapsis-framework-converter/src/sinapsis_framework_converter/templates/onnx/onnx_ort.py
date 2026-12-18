"""Convert ONNX to ORT format and retain generated operator configuration."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import ONNXORTConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class ONNXORTConverter(FrameworkConverterBase):
    """Convert ONNX to ORT format and retain generated operator configuration.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for ONNXORTConverter.

        Attributes:
            conversion_args (ONNXORTConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: ONNXORTConverterArgs = Field(default_factory=ONNXORTConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'onnx-ort'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.ONNX, Tags.EXPORT],
    )

    def conversion_args(self) -> ONNXORTConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
