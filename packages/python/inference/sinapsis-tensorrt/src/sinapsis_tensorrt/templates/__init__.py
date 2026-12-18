"""Lazy lookup of public Templates."""
from importlib import import_module
from typing import Any

_template_lookup = {'TensorRTInference': 'sinapsis_tensorrt.templates.tensorrt_inference', 'TensorRTImageInference': 'sinapsis_tensorrt.templates.tensorrt_inference'}
_template_lookup["TorchTensorRTInference"] = "sinapsis_tensorrt.templates.torch_tensorrt_inference"
__all__ = list(_template_lookup)


def __getattr__(name: str) -> Any:
    if name not in _template_lookup:
        raise AttributeError(name)
    return getattr(import_module(_template_lookup[name]), name)
