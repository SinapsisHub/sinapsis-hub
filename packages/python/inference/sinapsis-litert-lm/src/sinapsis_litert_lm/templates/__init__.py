"""Lazy lookup of public Templates."""
from importlib import import_module
from typing import Any

_template_lookup = {'LiteRTLMTextGeneration': 'sinapsis_litert_lm.templates.text_completion', 'LiteRTLMStreamingTextGeneration': 'sinapsis_litert_lm.templates.text_completion'}
__all__ = list(_template_lookup)


def __getattr__(name: str) -> Any:
    if name not in _template_lookup:
        raise AttributeError(name)
    return getattr(import_module(_template_lookup[name]), name)
