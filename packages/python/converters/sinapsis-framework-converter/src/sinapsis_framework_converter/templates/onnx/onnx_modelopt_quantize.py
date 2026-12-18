"""Calibrate an ONNX graph and emit explicit INT8 or FP8 Q/DQ nodes."""
from typing import ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import ONNXModelOptQuantizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class ONNXModelOptQuantizer(FrameworkConverterBase):
    """Calibrate an ONNX graph and emit explicit INT8 or FP8 Q/DQ nodes.

    Convert once per source and publish the local artifact as a FilePacket.
    The existing conversion service owns cache validation and artifact publication.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for ONNXModelOptQuantizer.

        Attributes:
            conversion_args (ONNXModelOptQuantizerArgs): Typed ModelOpt options.
        """

        conversion_args: ONNXModelOptQuantizerArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = "onnx-modelopt-quantize"
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.ONNX, Tags.MODELOPT, Tags.QUANTIZATION],
    )

    def conversion_args(self) -> ONNXModelOptQuantizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
