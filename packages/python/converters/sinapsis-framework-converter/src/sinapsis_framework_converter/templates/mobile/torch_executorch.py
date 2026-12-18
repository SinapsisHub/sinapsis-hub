"""Lower a trusted exported program to ExecuTorch with XNNPACK delegation."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import TorchExecuTorchConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class TorchExecuTorchConverter(FrameworkConverterBase):
    """Lower a trusted exported program to ExecuTorch with XNNPACK delegation.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for TorchExecuTorchConverter.

        Attributes:
            conversion_args (TorchExecuTorchConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: TorchExecuTorchConverterArgs = Field(default_factory=TorchExecuTorchConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'torch-executorch'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.MOBILE, Tags.PYTORCH, Tags.EXECUTORCH, Tags.EXPORT],
    )

    def conversion_args(self) -> TorchExecuTorchConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
