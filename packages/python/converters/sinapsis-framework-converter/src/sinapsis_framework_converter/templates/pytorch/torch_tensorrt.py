"""Compile a trusted exported program using the Torch-TensorRT Dynamo frontend."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import TorchTRTConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class TorchTRTConverter(FrameworkConverterBase):
    """Compile a trusted exported program using the Torch-TensorRT Dynamo frontend.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for TorchTRTConverter.

        Attributes:
            conversion_args (TorchTRTConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: TorchTRTConverterArgs = Field(default_factory=TorchTRTConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'torch-tensorrt'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.PYTORCH, Tags.TENSORRT, Tags.EXPORT],
    )

    def conversion_args(self) -> TorchTRTConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
