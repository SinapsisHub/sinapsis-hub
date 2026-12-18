"""Export a trusted Keras v3 model to a TensorFlow SavedModel."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import KerasTensorFlowConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class KerasTensorFlowConverter(FrameworkConverterBase):
    """Export a trusted Keras v3 model to a TensorFlow SavedModel.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for KerasTensorFlowConverter.

        Attributes:
            conversion_args (KerasTensorFlowConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: KerasTensorFlowConverterArgs = Field(default_factory=KerasTensorFlowConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'keras-savedmodel'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.TENSORFLOW, Tags.KERAS, Tags.EXPORT],
    )

    def conversion_args(self) -> KerasTensorFlowConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
