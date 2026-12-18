"""Lazy lookup of public Templates."""
from importlib import import_module
from typing import Any

_template_lookup = {'CoreMLInference': 'sinapsis_coreml.templates.coreml_inference', 'CoreMLImageInference': 'sinapsis_coreml.templates.coreml_inference'}
__all__ = list(_template_lookup)


def __getattr__(name: str) -> Any:
    if name not in _template_lookup:
        raise AttributeError(name)
    return getattr(import_module(_template_lookup[name]), name)
