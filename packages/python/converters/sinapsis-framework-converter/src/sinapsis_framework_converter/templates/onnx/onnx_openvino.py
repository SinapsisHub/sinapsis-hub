"""Convert ONNX to OpenVINO IR with its paired weights file."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import ONNXOpenVINOConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class ONNXOpenVINOConverter(FrameworkConverterBase):
    """Convert ONNX to OpenVINO IR with its paired weights file.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for ONNXOpenVINOConverter.

        Attributes:
            conversion_args (ONNXOpenVINOConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: ONNXOpenVINOConverterArgs = Field(default_factory=ONNXOpenVINOConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'onnx-openvino'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.ONNX, Tags.OPENVINO, Tags.EXPORT],
    )

    def conversion_args(self) -> ONNXOpenVINOConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
