"""TorchCoreAIConverter: dedicated Apple model preparation Template."""
from typing import ClassVar
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_framework_converter.schemas import TorchCoreAIConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class TorchCoreAIConverter(FrameworkConverterBase):
    """Prepare a trusted model for Apple inference and publish its local artifact path.

    Conversion may block on the first container. Reuses a matching artifact for the run.
    Hugging Face routes are restricted to stateless encoder/classifier models.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Conversion attributes.

        Attributes:
            conversion_args (TorchCoreAIConverterArgs): Validated model-specific export options.
        """
        conversion_args: TorchCoreAIConverterArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'torch-coreai'
    UIProperties = UIPropertiesMetadata(category="ModelConversion", output_type=OutputTypes.MULTIMODAL,
                                     tags=["conversion", "models", "mobile", 'coreai'])

    def conversion_args(self) -> TorchCoreAIConverterArgs:
        return self.attributes.conversion_args
