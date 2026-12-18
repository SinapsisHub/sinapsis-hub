"""Convert a trusted exported program to an Apple Core ML ML Program."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import TorchCoreMLConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class TorchCoreMLConverter(FrameworkConverterBase):
    """Convert a trusted exported program to an Apple Core ML ML Program.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for TorchCoreMLConverter.

        Attributes:
            conversion_args (TorchCoreMLConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: TorchCoreMLConverterArgs = Field(default_factory=TorchCoreMLConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'torch-coreml'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.MOBILE, Tags.PYTORCH, Tags.COREML, Tags.EXPORT],
    )

    def conversion_args(self) -> TorchCoreMLConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
