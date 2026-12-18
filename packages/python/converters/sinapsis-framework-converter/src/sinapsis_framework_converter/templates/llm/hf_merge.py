"""Merge a local PEFT adapter into a local causal language model."""
from typing import ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceModelMergerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceModelMerger(FrameworkConverterBase):
    """Merge a local PEFT adapter into a local causal language model.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceModelMerger.

        Attributes:
            conversion_args (HuggingFaceModelMergerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceModelMergerArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-merge'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.EXPORT],
    )

    def conversion_args(self) -> HuggingFaceModelMergerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
