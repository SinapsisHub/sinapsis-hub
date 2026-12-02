import importlib
from collections.abc import Callable

_root_lib_path = "sinapsis_mem0.templates"

_template_lookup = {
    "Mem0OSSAdd": f"{_root_lib_path}.oss.add",
    "Mem0OSSDeleteAll": f"{_root_lib_path}.oss.delete_all",
    "Mem0OSSDeleteMemory": f"{_root_lib_path}.oss.delete_memory",
    "Mem0OSSGetAll": f"{_root_lib_path}.oss.get_all",
    "Mem0OSSGetMemory": f"{_root_lib_path}.oss.get_memory",
    "Mem0OSSReset": f"{_root_lib_path}.oss.reset",
    "Mem0OSSSearch": f"{_root_lib_path}.oss.search",
    "Mem0ManagedAdd": f"{_root_lib_path}.managed.add",
    "Mem0ManagedDeleteAll": f"{_root_lib_path}.managed.delete_all",
    "Mem0ManagedDeleteMemory": f"{_root_lib_path}.managed.delete_memory",
    "Mem0ManagedGetAll": f"{_root_lib_path}.managed.get_all",
    "Mem0ManagedGetMemory": f"{_root_lib_path}.managed.get_memory",
    "Mem0ManagedReset": f"{_root_lib_path}.managed.reset",
    "Mem0ManagedSearch": f"{_root_lib_path}.managed.search",
}


def __getattr__(name: str) -> Callable:
    if name in _template_lookup:
        module = importlib.import_module(_template_lookup[name])
        return getattr(module, name)
    raise AttributeError(f"template `{name}` not found in {_root_lib_path}")


__all__ = list(_template_lookup.keys())
