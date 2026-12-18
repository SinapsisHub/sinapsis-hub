"""Convert a TensorFlow SavedModel to a LiteRT flatbuffer."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import TensorFlowLiteRTConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class TensorFlowLiteRTConverter(FrameworkConverterBase):
    """Convert a TensorFlow SavedModel to a LiteRT flatbuffer.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for TensorFlowLiteRTConverter.

        Attributes:
            conversion_args (TensorFlowLiteRTConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: TensorFlowLiteRTConverterArgs = Field(default_factory=TensorFlowLiteRTConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'tensorflow-litert'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.TENSORFLOW, Tags.LITERT, Tags.EXPORT],
    )

    def conversion_args(self) -> TensorFlowLiteRTConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
