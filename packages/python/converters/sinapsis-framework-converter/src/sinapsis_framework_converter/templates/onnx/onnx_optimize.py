"""Apply ONNX Runtime graph optimizations for CPU deployment."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import ONNXModelOptimizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class ONNXModelOptimizer(FrameworkConverterBase):
    """Apply ONNX Runtime graph optimizations for CPU deployment.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for ONNXModelOptimizer.

        Attributes:
            conversion_args (ONNXModelOptimizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: ONNXModelOptimizerArgs = Field(default_factory=ONNXModelOptimizerArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'onnx-optimize'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.ONNX, Tags.EXPORT],
    )

    def conversion_args(self) -> ONNXModelOptimizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
