"""Lazy conversion dispatch; does not implement Sinapsis Template discovery."""
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from collections.abc import Callable

from sinapsis_framework_converter import schemas
from sinapsis_framework_converter.schemas import BackendOptions


@dataclass(frozen=True, slots=True)
class Route:
    """Backend information for the standalone API and CLI."""

    extra: str
    module: str
    function: str
    options: type[BackendOptions]
    suffix: str | None
    directory: bool

    def load(self) -> Callable[[Path, Path, BackendOptions], None]:
        return getattr(import_module(f"sinapsis_framework_converter.backends.{self.module}"), self.function)


ROUTES = {
    'hf-compressed': Route('llm-compressor', 'llm_compression', 'compress', schemas.HuggingFaceModelQuantizerArgs, None, True),
    'hf-gguf': Route('gguf', 'llm', 'gguf', schemas.HuggingFaceGGUFConverterArgs, '.gguf', False),
    'gguf-quantize': Route('gguf-quantize', 'llm', 'quantize_gguf', schemas.GGUFModelQuantizerArgs, '.gguf', False),
    'hf-modelopt': Route('modelopt', 'llm_compression', 'modelopt', schemas.HuggingFaceModelOptimizerArgs, None, True),
    'hf-merge': Route('peft', 'llm_compression', 'merge', schemas.HuggingFaceModelMergerArgs, None, True),
    'hf-mlx': Route('mlx', 'llm', 'mlx', schemas.HuggingFaceMLXConverterArgs, None, True),
    'mlx-quantize': Route('mlx', 'llm', 'mlx_quantize', schemas.MLXModelQuantizerArgs, None, True),
    'hf-executorch': Route('llm-executorch', 'llm', 'hf_executorch', schemas.HuggingFaceExecuTorchConverterArgs, None, True),
    'hf-litert': Route('torch-litert', 'llm', 'hf_litert', schemas.HuggingFaceLiteRTConverterArgs, None, True),
    'hf-onnx': Route('llm-onnx', 'llm', 'hf_onnx', schemas.HuggingFaceONNXConverterArgs, None, True),
    'hf-ort-genai': Route('llm-ort-genai', 'llm', 'hf_genai', schemas.HuggingFaceORTGenAIConverterArgs, None, True),
    'hf-openvino': Route('llm-openvino', 'llm', 'hf_openvino', schemas.HuggingFaceOpenVINOConverterArgs, None, True),
    'torch-onnx': Route('torch-onnx', 'pytorch', 'torch_onnx', schemas.TorchONNXConverterArgs, '.onnx', False),
    'torch-tensorrt': Route('torch-tensorrt', 'pytorch', 'torch_trt', schemas.TorchTRTConverterArgs, '.pt2', False),
    'onnx-autocast': Route('modelopt-onnx', 'onnx_modelopt', 'autocast', schemas.ONNXModelAutoCasterArgs, '.onnx', False),
    'onnx-modelopt-quantize': Route('modelopt-onnx', 'onnx_modelopt', 'quantize', schemas.ONNXModelOptQuantizerArgs, '.onnx', False),
    'onnx-tensorrt': Route('tensorrt', 'onnx', 'tensorrt', schemas.ONNXTRTConverterArgs, '.engine', False),
    'torch-coreml': Route('torch-coreml', 'pytorch', 'coreml', schemas.TorchCoreMLConverterArgs, '.mlpackage', True),
    'coreml-optimize': Route('coreml', 'mobile', 'coreml_optimize', schemas.CoreMLModelOptimizerArgs, '.mlpackage', True),
    'torch-litert': Route('torch-litert', 'pytorch', 'litert', schemas.TorchLiteRTConverterArgs, '.tflite', False),
    'torch-executorch': Route('executorch', 'pytorch', 'executorch', schemas.TorchExecuTorchConverterArgs, '.pte', False),
    'keras-savedmodel': Route('tensorflow', 'mobile', 'keras_savedmodel', schemas.KerasTensorFlowConverterArgs, None, True),
    'tensorflow-litert': Route('tensorflow', 'mobile', 'tf_litert', schemas.TensorFlowLiteRTConverterArgs, '.tflite', False),
    'litert-optimize': Route('tensorflow', 'mobile', 'litert_int8', schemas.LiteRTModelOptimizerArgs, '.tflite', False),
    'onnx-optimize': Route('onnxruntime', 'onnx', 'optimize', schemas.ONNXModelOptimizerArgs, '.onnx', False),
    'onnx-quantize': Route('onnxruntime', 'onnx', 'quantize', schemas.ONNXModelQuantizerArgs, '.onnx', False),
    'onnx-ort': Route('onnxruntime', 'onnx', 'ort', schemas.ONNXORTConverterArgs, None, True),
    'onnx-openvino': Route('openvino', 'onnx', 'openvino', schemas.ONNXOpenVINOConverterArgs, None, True),
    'torch-openvino': Route('torch-openvino', 'pytorch', 'openvino', schemas.TorchOpenVINOConverterArgs, None, True),
    'hf-bitsandbytes': Route('bitsandbytes', 'llm_compression', 'bitsandbytes', schemas.HuggingFaceBitsAndBytesQuantizerArgs, None, True),
    'hf-quark': Route('quark', 'llm_compression', 'quark', schemas.HuggingFaceQuarkQuantizerArgs, None, True),
    'hf-gguf-mmproj': Route('gguf', "llm", 'gguf_multimodal', schemas.HuggingFaceGGUFMultimodalConverterArgs, None, True),
    'torch-coreai': Route('coreai', "apple", 'torch_coreai', schemas.TorchCoreAIConverterArgs, '.aimodel', True),
    'hf-coreml': Route('hf-coreml', "apple", 'hf_coreml', schemas.HuggingFaceCoreMLConverterArgs, '.mlpackage', True),
    'hf-coreai': Route('hf-coreai', "apple", 'hf_coreai', schemas.HuggingFaceCoreAIConverterArgs, '.aimodel', True),
    'coreai-optimize': Route('coreai-opt', "apple", 'optimize_coreai', schemas.CoreAIModelOptimizerArgs, '.aimodel', True),
}
