"""Compile ONNX to native TensorRT without Torch. Precision is encoded by the input graph."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import ONNXTRTConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class ONNXTRTConverter(FrameworkConverterBase):
    """Compile ONNX to native TensorRT without Torch. Precision is encoded by the input graph.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for ONNXTRTConverter.

        Attributes:
            conversion_args (ONNXTRTConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: ONNXTRTConverterArgs = Field(default_factory=ONNXTRTConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'onnx-tensorrt'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.ONNX, Tags.TENSORRT, Tags.EXPORT],
    )

    def conversion_args(self) -> ONNXTRTConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
