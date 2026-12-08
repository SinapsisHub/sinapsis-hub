"""Discoverable, lazily imported Sinapsis Templates."""

import importlib
from collections.abc import Callable

_root_lib_path = "sinapsis_glassbox_yolo.templates"

_template_lookup = {
    "GlassboxYOLOTrain": f"{_root_lib_path}.glassbox_yolo_train",
    "GlassboxYOLOVal": f"{_root_lib_path}.glassbox_yolo_val",
    "GlassboxYOLOInference": f"{_root_lib_path}.glassbox_yolo_inference",
    "GlassboxYOLOExport": f"{_root_lib_path}.glassbox_yolo_export",
}


def __getattr__(name: str) -> Callable:
    """Resolve a Template only when requested by the framework."""
    if name in _template_lookup:
        module = importlib.import_module(_template_lookup[name])
        return getattr(module, name)
    raise AttributeError(f"template `{name}` not found in {_root_lib_path}")


__all__ = list(_template_lookup.keys())
