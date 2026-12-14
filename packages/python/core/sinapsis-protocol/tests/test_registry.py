import numpy as np
import pytest

pytest.importorskip("sinapsis.data_transport")
from sinapsis.data_transport import DataContainer

from sinapsis_protocol import default_registry, serialize
from sinapsis_protocol.artifacts.base import ArtifactStore
from sinapsis_protocol.types import Adapter


def test_default_registry_loads_numpy_adapter():
    registry = default_registry()
    assert serialize(np.arange(12, dtype=np.float32), registry=registry)


def test_runtime_interfaces_are_abstract_base_classes():
    assert hasattr(ArtifactStore, "__abstractmethods__")
    assert hasattr(Adapter, "__abstractmethods__")
    with pytest.raises(TypeError):
        ArtifactStore()
    with pytest.raises(TypeError):
        Adapter()


def test_default_registry_registers_sinapsis_dataclasses():
    registry = default_registry()
    container = DataContainer()
    spec = registry.dataclasses.find_for_value(container)
    assert spec is not None
    assert spec.cls is DataContainer
    assert spec.type_name == f"{DataContainer.__module__}.{DataContainer.__qualname__}"
