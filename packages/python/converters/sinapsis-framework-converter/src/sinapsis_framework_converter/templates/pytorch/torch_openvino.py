"""Convert a trusted exported PyTorch program to OpenVINO IR."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import TorchOpenVINOConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class TorchOpenVINOConverter(FrameworkConverterBase):
    """Convert a trusted exported PyTorch program to OpenVINO IR.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for TorchOpenVINOConverter.

        Attributes:
            conversion_args (TorchOpenVINOConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: TorchOpenVINOConverterArgs = Field(default_factory=TorchOpenVINOConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'torch-openvino'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.PYTORCH, Tags.OPENVINO, Tags.EXPORT],
    )

    def conversion_args(self) -> TorchOpenVINOConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
