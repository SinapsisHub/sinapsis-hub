"""Lazy lookup of public Templates."""
from importlib import import_module
from typing import Any

_template_lookup = {'ExecuTorchInference': 'sinapsis_executorch.templates.executorch_inference', 'ExecuTorchImageInference': 'sinapsis_executorch.templates.executorch_inference'}
_template_lookup.update({
    "ExecuTorchTextGeneration": "sinapsis_executorch.templates.text_generation",
})
__all__ = list(_template_lookup)


def __getattr__(name: str) -> Any:
    if name not in _template_lookup:
        raise AttributeError(name)
    return getattr(import_module(_template_lookup[name]), name)
