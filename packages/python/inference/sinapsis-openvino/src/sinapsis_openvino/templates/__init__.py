"""Lazy lookup of public Templates."""
from importlib import import_module
from typing import Any

_template_lookup = {'OpenVINOInference': 'sinapsis_openvino.templates.openvino_inference', 'OpenVINOImageInference': 'sinapsis_openvino.templates.openvino_inference'}
_template_lookup.update({
    "OpenVINOGenAITextGeneration": "sinapsis_openvino.templates.genai_text_generation",
    "OpenVINOGenAIStreamingTextGeneration": "sinapsis_openvino.templates.genai_text_generation",
})
__all__ = list(_template_lookup)


def __getattr__(name: str) -> Any:
    if name not in _template_lookup:
        raise AttributeError(name)
    return getattr(import_module(_template_lookup[name]), name)
