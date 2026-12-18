"""Discover benchmark templates without importing backend SDKs."""
import importlib

_ROOT = "sinapsis_benchmarking.templates"
_LOOKUP = {
    "LlamaCppBenchmark": "native",
    "VLLMNativeBenchmark": "native",
    "NativeBenchmarkComparison": "native",
    "BenchmarkStart": "timing",
    "BenchmarkEnd": "timing",
    "BenchmarkComparison": "comparison",
    "NumpyArrayPacketInput": "arrays",
    "PacketArraySnapshot": "arrays",
    "LLMConversationSnapshot": "conversations",
    "PacketArrayComparison": "comparison",
}
__all__ = list(_LOOKUP)


def __getattr__(name: str):
    if name not in _LOOKUP:
        raise AttributeError(f"Template {name!r} not found in {_ROOT}")
    return getattr(importlib.import_module(f"{_ROOT}.{_LOOKUP[name]}"), name)
