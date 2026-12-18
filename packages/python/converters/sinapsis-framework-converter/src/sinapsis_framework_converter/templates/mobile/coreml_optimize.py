"""Compress Core ML ML Program weights using linear quantization."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import CoreMLModelOptimizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class CoreMLModelOptimizer(FrameworkConverterBase):
    """Compress Core ML ML Program weights using linear quantization.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for CoreMLModelOptimizer.

        Attributes:
            conversion_args (CoreMLModelOptimizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: CoreMLModelOptimizerArgs = Field(default_factory=CoreMLModelOptimizerArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'coreml-optimize'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.MOBILE, Tags.COREML, Tags.EXPORT],
    )

    def conversion_args(self) -> CoreMLModelOptimizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
