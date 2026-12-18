"""Quantize and export a unified Hugging Face checkpoint with NVIDIA Model Optimizer."""
from typing import ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_framework_converter.helpers.tags import Tags
from sinapsis_framework_converter.schemas import HuggingFaceModelOptimizerArgs
from sinapsis_framework_converter.templates.base import FrameworkConverterAttributes, FrameworkConverterBase


class HuggingFaceModelOptimizer(FrameworkConverterBase):
    """Quantize and export a unified Hugging Face checkpoint with NVIDIA Model Optimizer.

    Reads a trusted local source or an upstream artifact reference; conversion may block
    on the first container. Publishes the resulting local artifact reference under the
    Template instance name and preserves all other container data.
    """

    class AttributesBaseModel(FrameworkConverterAttributes):
        """Configuration for HuggingFaceModelOptimizer.

        Attributes:
            conversion_args (HuggingFaceModelOptimizerArgs): Validated backend-specific conversion parameters.
        """

        conversion_args: HuggingFaceModelOptimizerArgs

    attributes: AttributesBaseModel
    route: ClassVar[str] = 'hf-modelopt'
    UIProperties = UIPropertiesMetadata(
        category="ModelConversion",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.CONVERSION, Tags.MODEL_CONVERSION, Tags.MODELS, Tags.LLM, Tags.HUGGINGFACE, Tags.MODELOPT, Tags.QUANTIZATION],
    )

    def conversion_args(self) -> HuggingFaceModelOptimizerArgs:
        """Return validated backend options."""
        return self.attributes.conversion_args
