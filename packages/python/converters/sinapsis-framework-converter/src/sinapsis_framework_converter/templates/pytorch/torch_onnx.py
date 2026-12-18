"""Export a trusted torch.export program to ONNX with the modern Dynamo exporter."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import TorchONNXConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class TorchONNXConverter(FrameworkConverterBase):
    """Export a trusted torch.export program to ONNX with the modern Dynamo exporter.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for TorchONNXConverter.

        Attributes:
            conversion_args (TorchONNXConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: TorchONNXConverterArgs = Field(default_factory=TorchONNXConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'torch-onnx'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.PYTORCH, Tags.ONNX, Tags.EXPORT],
    )

    def conversion_args(self) -> TorchONNXConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
