"""Export a supported local language model using Optimum ExecuTorch."""
from typing import ClassVar
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceExecuTorchConverterArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceExecuTorchConverter(FrameworkConverterBase):
    """Export a supported local language model using Optimum ExecuTorch.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceExecuTorchConverter.

        Attributes:
            conversion_args (HuggingFaceExecuTorchConverterArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceExecuTorchConverterArgs = Field(default_factory=HuggingFaceExecuTorchConverterArgs)

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-executorch'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.EXECUTORCH, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceExecuTorchConverterArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
