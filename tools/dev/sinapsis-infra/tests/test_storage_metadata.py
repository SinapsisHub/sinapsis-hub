import json
from dataclasses import asdict
from pathlib import Path

import pytest

from sinapsis_infra.core.errors import MetadataError, StateError
from sinapsis_infra.projects.metadata import load_metadata
from sinapsis_infra.core.models import (
    Acceleration,
    Backend,
    Capability,
    Environment,
    ProvisionPlan,
    Target,
    Verification,
)
from sinapsis_infra.provisioning.storage import Store, atomic_json, read_plan, safe_name


@pytest.mark.parametrize("name", ["../bad", "a/b", "UPPER", "", "con", "x y"])
def test_safe_names(name: str) -> None:
    with pytest.raises(StateError):
        safe_name(name)


def test_lock_released(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with pytest.raises(RuntimeError), store.locked():
        with pytest.raises(StateError, match="locked"), store.locked():
            pytest.fail("Lock should not be acquired twice")
        raise RuntimeError("test failure")
    with store.locked():
        assert (tmp_path / ".provision.lock").exists()
    assert not (tmp_path / ".provision.lock").exists()


def test_manifest_roundtrip_and_tamper(tmp_path: Path) -> None:
    store = Store(tmp_path)
    target = Target("linux", "amd64")
    plan = ProvisionPlan(Backend.VENV, Acceleration.CPU, target, "3.13.5", "uv 0.10.0", "recipe")
    environment = Environment(
        plan.fingerprint,
        Backend.VENV,
        "path",
        plan.fingerprint,
        plan,
        Verification("3.13.5", target, "uv 0.10.0", True),
    )
    store.register("demo", environment)
    assert store.inspect("demo") == environment
    atomic_json(store.alias_path("demo"), {**asdict(environment), "fingerprint": "bad"})
    with pytest.raises(StateError, match="identity mismatch"):
        store.inspect("demo")


METADATA = """[project]
name = "sinapsis-example"
version = "1.0.0"
requires-python = ">=3.13"
[project.optional-dependencies]
tensorrt = ["tensorrt"]
[tool.sinapsis.release]
registry = "pypi"
[tool.sinapsis.infra]
schema_version = 1
enabled = true
accelerators = ["any"]
dependencies = ["torch"]
[tool.sinapsis.infra.extras.tensorrt]
accelerators = ["cuda"]
dependencies = ["trt"]
"""


def test_local_metadata(tmp_path: Path) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(METADATA, encoding="utf-8")
    result = load_metadata(path)
    assert result.enabled
    assert result.requirements.dependencies == (Capability.TORCH,)
    assert result.extras[0][1].dependencies == (Capability.TRT,)


@pytest.mark.parametrize(
    "old,new",
    [
        ("schema_version = 1", "schema_version = 99"),
        ('["torch"]', '["missing"]'),
        ('["any"]', '["any", "cuda"]'),
        ("infra.extras.tensorrt", "infra.extras.nonexistent"),
    ],
)
def test_invalid_metadata(tmp_path: Path, old: str, new: str) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(METADATA.replace(old, new), encoding="utf-8")
    with pytest.raises(MetadataError):
        load_metadata(path)


def test_obsolete_index_binding_profile_is_not_reused() -> None:
    plan = ProvisionPlan(Backend.VENV, Acceleration.CPU, Target("linux", "amd64"), "3.13.5", "uv 0.10.0", "recipe")
    record = json.loads(json.dumps(asdict(plan)))
    assert read_plan({**record, "uv_sources": None}).fingerprint == plan.fingerprint
    with pytest.raises(StateError, match="Obsolete source-binding profile"):
        read_plan({**record, "uv_sources": "obsolete project"})
