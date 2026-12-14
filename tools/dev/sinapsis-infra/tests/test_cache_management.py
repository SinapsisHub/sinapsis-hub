"""Regression coverage for cache layout, stale state and conservative cleanup."""

from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from sinapsis_infra.cli import parse_args, execute
from sinapsis_infra.core.constants import default_root, MANIFEST_FILE
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import Acceleration, Backend, Environment, ProvisionPlan, Target, Verification
from sinapsis_infra.provisioning.cache import clean, prune
from sinapsis_infra.provisioning.manager import InfrastructureManager
from sinapsis_infra.provisioning.storage import Store, atomic_json
from sinapsis_infra.runtimes.llama_cpp.cache import cache_root, identity_digest, runtime_identity, MANIFEST


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    return tmp_path


def plan() -> ProvisionPlan:
    return ProvisionPlan(Backend.VENV, Acceleration.CPU, Target("linux", "amd64"), "3.13", "0.10", "recipe")


def register(store: Store, profile: ProvisionPlan, name: str = "demo", *, exists: bool = True) -> Environment:
    path = store.venv_path(profile.fingerprint)
    if exists:
        atomic_json(path / MANIFEST_FILE, asdict(profile))
    env = Environment(
        profile.fingerprint,
        Backend.VENV,
        str(path),
        profile.fingerprint,
        profile,
        Verification(profile.python, profile.target, profile.uv, True),
    )
    store.register(name, env)
    return env


def native() -> Path:
    identity = runtime_identity(plan(), "v1.0.0")
    path = cache_root() / identity_digest(identity)
    atomic_json(path / MANIFEST, {"identity": identity, "executable_sha256": "a" * 64})
    executable = path / "bin" / "llama-server"
    executable.parent.mkdir()
    executable.touch()
    return executable


def test_default_layout(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_args(["cache", "info"]).root == home / ".cache/sinapsis/infra"
    assert cache_root() == home / ".cache/sinapsis/runtimes/llama-cpp"
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "custom"))
    assert default_root() == home / "custom/sinapsis/infra"
    monkeypatch.setenv("XDG_CACHE_HOME", "relative")
    assert default_root() == home / ".cache/sinapsis/infra"


def test_root_override(home: Path) -> None:
    for args in (
        ["--root", str(home), "cache", "info"],
        ["cache", "--root", str(home), "info"],
        ["cache", "info", "--root", str(home)],
    ):
        assert execute(parse_args(args))["state_root"] == str(home)


def test_prune_missing_keeps_other_artifacts(home: Path) -> None:
    store = Store(default_root())
    missing = register(store, plan(), exists=False)
    store.register("another", missing)
    valid = register(store, replace(plan(), python="3.14"), "valid")
    server = native()
    assert prune(store, dry_run=True)["entries"]
    assert store.alias_path("demo").exists()
    prune(store)
    assert not store.profile_path(missing.fingerprint).exists()
    assert not store.alias_path("another").exists()
    assert Path(valid.artifact).exists() and server.exists()


def test_recover_missing_without_verification(home: Path) -> None:
    store = Store(default_root())
    env = register(store, plan(), exists=False)
    manager = InfrastructureManager(Mock(), store)
    with store.locked():
        assert manager.reusable_environment(env.fingerprint) is None
    assert not store.alias_path("demo").exists()


def test_malformed_missing_record_recovers(home: Path) -> None:
    store = Store(default_root())
    profile = plan()
    atomic_json(store.profile_path(profile.fingerprint), {"invalid": True})
    with store.locked():
        assert InfrastructureManager(Mock(), store).reusable_environment(profile.fingerprint) is None
    assert not store.profile_path(profile.fingerprint).exists()


def test_existing_unverified_venv_is_not_deleted(home: Path) -> None:
    store = Store(default_root())
    env = register(store, plan())
    with store.locked(), pytest.raises(StateError, match="failed verification"):
        InfrastructureManager(Mock(), store).reusable_environment(env.fingerprint)
    assert Path(env.artifact).exists()


def test_clean_preview_and_confirm(home: Path) -> None:
    store = Store(default_root())
    env = register(store, plan())
    server = native()
    unrelated = home / ".cache/sinapsis/other/keep"
    unrelated.parent.mkdir(parents=True)
    unrelated.touch()
    assert clean(store, venvs=True, runtimes=False, yes=False)["entries"]
    assert Path(env.artifact).exists()
    clean(store, venvs=True, runtimes=False, yes=True)
    assert not Path(env.artifact).exists()
    assert not store.alias_path("demo").exists()
    assert server.exists() and unrelated.exists()


def test_shared_runtime_reference_and_active_lease(home: Path) -> None:
    store = Store(default_root())
    server = native()
    env = register(store, replace(plan(), native_server=str(server)))
    with store.in_use(env.fingerprint):
        assert not clean(store, venvs=True, runtimes=True, yes=True)["entries"]
    assert Path(env.artifact).exists() and server.exists()
    assert not clean(store, venvs=False, runtimes=True, yes=True)["entries"]
    with Store(cache_root()).in_use(server.parent.parent.name):
        clean(store, venvs=True, runtimes=True, yes=True)
        assert server.exists()
    clean(store, venvs=False, runtimes=True, yes=True)
    assert not server.exists()


def test_all_preview_includes_newly_unreferenced_runtime(home: Path) -> None:
    store = Store(default_root())
    server = native()
    env = register(store, replace(plan(), native_server=str(server)))
    result = clean(store, venvs=True, runtimes=True, yes=False)
    assert len(result["entries"]) == 2
    assert server.exists() and Path(env.artifact).exists()


def test_legacy_references_preserved(home: Path) -> None:
    server = native()
    register(Store(home / ".sinx-infra"), replace(plan(), native_server=str(server)))
    clean(Store(default_root()), venvs=False, runtimes=True, yes=True)
    assert server.exists()


def test_unregistered_and_external_files_preserved(home: Path) -> None:
    store = Store(default_root())
    unrelated = store.venv_path("unregistered")
    unrelated.mkdir(parents=True)
    external = home / ".local/bin/llama-server"
    external.parent.mkdir(parents=True)
    external.touch()
    clean(store, venvs=True, runtimes=True, yes=True)
    assert unrelated.exists() and external.exists()
