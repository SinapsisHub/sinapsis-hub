"""CoreAIModelOptimizer: dedicated Apple model preparation Template."""
from typing import ClassVar
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_framework_converter.schemas import CoreAIModelOptimizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class CoreAIModelOptimizer(FrameworkConverterBase):
    """Prepare a trusted model for Apple inference and publish its local artifact path.

    Conversion may block on the first container. Reuses a matching artifact for the run.
    Hugging Face routes are restricted to stateless encoder/classifier models.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Conversion attributes.

        Attributes:
            conversion_args (CoreAIModelOptimizerArgs): Validated model-specific export options.
        """
        conversion_args: CoreAIModelOptimizerArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'coreai-optimize'
    UIProperties = UIPropertiesMetadata(category="ModelConversion", output_type=OutputTypes.MULTIMODAL,
                                     tags=["conversion", "models", "mobile", 'coreai'])

    def conversion_args(self) -> CoreAIModelOptimizerArgs:
        return self.attributes.conversion_args
