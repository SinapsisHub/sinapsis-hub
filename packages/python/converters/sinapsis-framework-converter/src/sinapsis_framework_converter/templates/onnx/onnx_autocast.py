"""Convert an ONNX graph to mixed FP16 or BF16 with ModelOpt."""
from typing import ClassVar

from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import ONNXModelAutoCasterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class ONNXModelAutoCaster(FrameworkConverterBase):
    """Convert an ONNX graph to mixed FP16 or BF16 with ModelOpt.

    Convert once per source and publish the local artifact as a FilePacket.
    The existing conversion service owns cache validation and artifact publication.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for ONNXModelAutoCaster.

        Attributes:
            conversion_args (ONNXModelAutoCasterArgs): Typed ModelOpt options.
        """

        conversion_args: ONNXModelAutoCasterArgs = Field(default_factory=ONNXModelAutoCasterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = "onnx-autocast"
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.ONNX, Tags.MODELOPT, Tags.EXPORT],
    )

    def conversion_args(self) -> ONNXModelAutoCasterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
