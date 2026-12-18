"""Convert a trusted exported program to LiteRT with LiteRT Torch."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import TorchLiteRTConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class TorchLiteRTConverter(FrameworkConverterBase):
    """Convert a trusted exported program to LiteRT with LiteRT Torch.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for TorchLiteRTConverter.

        Attributes:
            conversion_args (TorchLiteRTConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: TorchLiteRTConverterArgs = Field(default_factory=TorchLiteRTConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'torch-litert'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.MOBILE, Tags.PYTORCH, Tags.LITERT, Tags.EXPORT],
    )

    def conversion_args(self) -> TorchLiteRTConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
