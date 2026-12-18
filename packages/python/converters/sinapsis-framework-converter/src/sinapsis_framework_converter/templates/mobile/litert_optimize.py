"""Convert and calibrate a TensorFlow SavedModel for integer LiteRT deployment."""
from typing import ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import LiteRTModelOptimizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class LiteRTModelOptimizer(FrameworkConverterBase):
    """Convert and calibrate a TensorFlow SavedModel for integer LiteRT deployment.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for LiteRTModelOptimizer.

        Attributes:
            conversion_args (LiteRTModelOptimizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: LiteRTModelOptimizerArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'litert-optimize'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.MOBILE, Tags.LITERT, Tags.EXPORT],
    )

    def conversion_args(self) -> LiteRTModelOptimizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
