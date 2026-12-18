"""Discoverable evaluation Templates; no model backend imported at discovery time."""

import importlib
from collections.abc import Callable

_root_lib_path = "sinapsis_lm_eval.templates"
_template_lookup = {
    "LMEvalGGUF": f"{_root_lib_path}.gguf_evaluation",
    "LMEvalVLLM": f"{_root_lib_path}.vllm_evaluation",
    "LMEvalComparison": f"{_root_lib_path}.comparison",
}


def __getattr__(name: str) -> Callable:
    """Resolve a Template lazily."""
    if name in _template_lookup:
        return getattr(importlib.import_module(_template_lookup[name]), name)
    raise AttributeError(f"template `{name}` not found in {_root_lib_path}")


__all__ = list(_template_lookup)
