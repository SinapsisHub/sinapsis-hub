"""Typed backend options and artifact references."""
from sinapsis_framework_converter.schemas.base import BackendOptions, ConversionArtifact, ConversionPolicy, ShapeProfile
from sinapsis_framework_converter.schemas.llm import (
    HuggingFaceModelQuantizerArgs,
    HuggingFaceGGUFConverterArgs,
    GGUFModelQuantizerArgs,
    HuggingFaceModelOptimizerArgs,
    HuggingFaceModelMergerArgs,
    HuggingFaceMLXConverterArgs,
    MLXModelQuantizerArgs,
    HuggingFaceExecuTorchConverterArgs,
    HuggingFaceLiteRTConverterArgs,
    HuggingFaceONNXConverterArgs,
    HuggingFaceORTGenAIConverterArgs,
    HuggingFaceOpenVINOConverterArgs,
    HuggingFaceBitsAndBytesQuantizerArgs,
    HuggingFaceQuarkQuantizerArgs,
    HuggingFaceGGUFMultimodalConverterArgs,
)
from sinapsis_framework_converter.schemas.pytorch import (
    TorchONNXConverterArgs,
    TorchTRTConverterArgs,
    TorchOpenVINOConverterArgs,
)
from sinapsis_framework_converter.schemas.onnx import (
    ONNXTRTConverterArgs,
    ONNXModelAutoCasterArgs,
    ONNXModelOptQuantizerArgs,
    ONNXModelOptimizerArgs,
    ONNXModelQuantizerArgs,
    ONNXORTConverterArgs,
    ONNXOpenVINOConverterArgs,
)
from sinapsis_framework_converter.schemas.mobile import (
    TorchCoreMLConverterArgs,
    CoreMLModelOptimizerArgs,
    TorchLiteRTConverterArgs,
    TorchExecuTorchConverterArgs,
    LiteRTModelOptimizerArgs,
)
from sinapsis_framework_converter.schemas.tensorflow import (
    KerasTensorFlowConverterArgs,
    TensorFlowLiteRTConverterArgs,
)

from sinapsis_framework_converter.schemas.apple import (
    TorchCoreAIConverterArgs,
    HuggingFaceCoreMLConverterArgs,
    HuggingFaceCoreAIConverterArgs,
    CoreAIModelOptimizerArgs,
)

__all__ = [
    "TorchCoreAIConverterArgs",
    "HuggingFaceCoreMLConverterArgs",
    "HuggingFaceCoreAIConverterArgs",
    "CoreAIModelOptimizerArgs",

    'BackendOptions',
    'ConversionArtifact',
    'ConversionPolicy',
    'CoreMLModelOptimizerArgs',
    'GGUFModelQuantizerArgs',
    'HuggingFaceBitsAndBytesQuantizerArgs',
    'HuggingFaceExecuTorchConverterArgs',
    'HuggingFaceGGUFConverterArgs',
    'HuggingFaceGGUFMultimodalConverterArgs',
    'HuggingFaceLiteRTConverterArgs',
    'HuggingFaceMLXConverterArgs',
    'HuggingFaceModelMergerArgs',
    'HuggingFaceModelOptimizerArgs',
    'HuggingFaceModelQuantizerArgs',
    'HuggingFaceONNXConverterArgs',
    'HuggingFaceORTGenAIConverterArgs',
    'HuggingFaceOpenVINOConverterArgs',
    'HuggingFaceQuarkQuantizerArgs',
    'KerasTensorFlowConverterArgs',
    'LiteRTModelOptimizerArgs',
    'MLXModelQuantizerArgs',
    'ONNXModelAutoCasterArgs',
    'ONNXModelOptQuantizerArgs',
    'ONNXModelOptimizerArgs',
    'ONNXModelQuantizerArgs',
    'ONNXORTConverterArgs',
    'ONNXOpenVINOConverterArgs',
    'ONNXTRTConverterArgs',
    'ShapeProfile',
    'TensorFlowLiteRTConverterArgs',
    'TorchCoreMLConverterArgs',
    'TorchExecuTorchConverterArgs',
    'TorchLiteRTConverterArgs',
    'TorchONNXConverterArgs',
    'TorchOpenVINOConverterArgs',
    'TorchTRTConverterArgs',
]
