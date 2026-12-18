"""Lazy discovery of public Templates."""
from importlib import import_module
from typing import Any

_template_lookup = {name: "sinapsis_tensor_tools.templates.transforms" for name in ['DLPackToTorch', 'DLPackToNumPy', 'NumPyToTorch', 'TorchToNumPy', 'TensorToDevice', 'TensorCast', 'TensorPermute', 'TensorReshape', 'TensorNormalize', 'ImageResize']}
__all__ = list(_template_lookup)


def __getattr__(name: str) -> Any:
    if name not in _template_lookup:
        raise AttributeError(name)
    return getattr(import_module(_template_lookup[name]), name)
