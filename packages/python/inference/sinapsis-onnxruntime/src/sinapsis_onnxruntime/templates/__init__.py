"""Lazy lookup of public Templates."""
from importlib import import_module
from typing import Any

_template_lookup = {'ONNXRuntimeInference': 'sinapsis_onnxruntime.templates.onnxruntime_inference', 'ONNXRuntimeImageInference': 'sinapsis_onnxruntime.templates.onnxruntime_inference'}
_template_lookup.update({
    "ORTGenAITextGeneration": "sinapsis_onnxruntime.templates.genai_text_generation",
    "ORTGenAIStreamingTextGeneration": "sinapsis_onnxruntime.templates.genai_text_generation",
    "ONNXOptimumTextGeneration": "sinapsis_onnxruntime.templates.optimum_text_generation",
})
__all__ = list(_template_lookup)


def __getattr__(name: str) -> Any:
    if name not in _template_lookup:
        raise AttributeError(name)
    return getattr(import_module(_template_lookup[name]), name)
