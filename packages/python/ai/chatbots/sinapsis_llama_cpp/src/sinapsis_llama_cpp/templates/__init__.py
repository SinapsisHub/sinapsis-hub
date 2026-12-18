import importlib
from collections.abc import Callable

_root_lib_path = "sinapsis_llama_cpp.templates"

_template_lookup = {
    "LLaMACPPMultiModal": f"{_root_lib_path}.llama_cpp_multimodal",
    "LLaMACPPStreamingTextCompletion": f"{_root_lib_path}.llama_cpp_streaming_text_completion",
    "LLaMACPPTextCompletion": f"{_root_lib_path}.llama_cpp_text_completion",
    "LLaMACPPTextCompletionWithMCP": f"{_root_lib_path}.llama_cpp_text_completion_mcp",
}


def __getattr__(name: str) -> Callable:
    if name in _template_lookup:
        module = importlib.import_module(_template_lookup[name])
        return getattr(module, name)
    raise AttributeError(f"template `{name}` not found in {_root_lib_path}")


__all__ = list(_template_lookup.keys())
