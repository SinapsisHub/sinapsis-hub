"""Lazy lookup of public Templates."""
from importlib import import_module
from typing import Any

_template_lookup = {'CoreAIInference': 'sinapsis_coreai.templates.coreai_inference', 'CoreAIImageInference': 'sinapsis_coreai.templates.coreai_inference'}
__all__ = list(_template_lookup)


def __getattr__(name: str) -> Any:
    if name not in _template_lookup:
        raise AttributeError(name)
    return getattr(import_module(_template_lookup[name]), name)
