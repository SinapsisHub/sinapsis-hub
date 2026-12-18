"""Lazy discovery of all public static Templates."""
import importlib
from collections.abc import Callable

_root_lib_path = "sinapsis_framework_converter.templates"
_template_lookup = {
    'TorchCoreAIConverter': f"{_root_lib_path}.mobile.torch_coreai",
    'HuggingFaceCoreMLConverter': f"{_root_lib_path}.mobile.hf_coreml",
    'HuggingFaceCoreAIConverter': f"{_root_lib_path}.mobile.hf_coreai",
    'CoreAIModelOptimizer': f"{_root_lib_path}.mobile.coreai_optimize",

    'HuggingFaceGGUFMultimodalConverter': f"{_root_lib_path}.llm.hf_gguf_mmproj",
    'HuggingFaceQuarkQuantizer': f"{_root_lib_path}.llm.hf_quark",
    'HuggingFaceBitsAndBytesQuantizer': f"{_root_lib_path}.llm.hf_bitsandbytes",
    'CoreMLModelOptimizer': f"{_root_lib_path}.mobile.coreml_optimize",
    'GGUFModelQuantizer': f"{_root_lib_path}.llm.gguf_quantize",
    'HuggingFaceExecuTorchConverter': f"{_root_lib_path}.llm.hf_executorch",
    'HuggingFaceGGUFConverter': f"{_root_lib_path}.llm.hf_gguf",
    'HuggingFaceLiteRTConverter': f"{_root_lib_path}.llm.hf_litert",
    'HuggingFaceMLXConverter': f"{_root_lib_path}.llm.hf_mlx",
    'HuggingFaceModelMerger': f"{_root_lib_path}.llm.hf_merge",
    'HuggingFaceModelOptimizer': f"{_root_lib_path}.llm.hf_modelopt",
    'HuggingFaceModelQuantizer': f"{_root_lib_path}.llm.hf_compressed",
    'HuggingFaceONNXConverter': f"{_root_lib_path}.llm.hf_onnx",
    'HuggingFaceORTGenAIConverter': f"{_root_lib_path}.llm.hf_ort_genai",
    'HuggingFaceOpenVINOConverter': f"{_root_lib_path}.llm.hf_openvino",
    'KerasTensorFlowConverter': f"{_root_lib_path}.tensorflow.keras_savedmodel",
    'LiteRTModelOptimizer': f"{_root_lib_path}.mobile.litert_optimize",
    'MLXModelQuantizer': f"{_root_lib_path}.llm.mlx_quantize",
    'ONNXModelAutoCaster': f"{_root_lib_path}.onnx.onnx_autocast",
    'ONNXModelOptQuantizer': f"{_root_lib_path}.onnx.onnx_modelopt_quantize",
    'ONNXModelOptimizer': f"{_root_lib_path}.onnx.onnx_optimize",
    'ONNXModelQuantizer': f"{_root_lib_path}.onnx.onnx_quantize",
    'ONNXORTConverter': f"{_root_lib_path}.onnx.onnx_ort",
    'ONNXOpenVINOConverter': f"{_root_lib_path}.onnx.onnx_openvino",
    'ONNXTRTConverter': f"{_root_lib_path}.onnx.onnx_tensorrt",
    'TensorFlowLiteRTConverter': f"{_root_lib_path}.tensorflow.tensorflow_litert",
    'TorchCoreMLConverter': f"{_root_lib_path}.mobile.torch_coreml",
    'TorchExecuTorchConverter': f"{_root_lib_path}.mobile.torch_executorch",
    'TorchLiteRTConverter': f"{_root_lib_path}.mobile.torch_litert",
    'TorchONNXConverter': f"{_root_lib_path}.pytorch.torch_onnx",
    'TorchOpenVINOConverter': f"{_root_lib_path}.pytorch.torch_openvino",
    'TorchTRTConverter': f"{_root_lib_path}.pytorch.torch_tensorrt",
}


def __getattr__(name: str) -> Callable:
    if name in _template_lookup:
        return getattr(importlib.import_module(_template_lookup[name]), name)
    raise AttributeError(f"template `{name}` not found in {_root_lib_path}")


__all__ = list(_template_lookup.keys())
