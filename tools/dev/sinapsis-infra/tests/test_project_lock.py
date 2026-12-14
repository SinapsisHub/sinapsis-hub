"""Exercise the real uv resolver and sync with offline wheel artifacts."""

import shutil
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from sinapsis_infra.core.commands import SubprocessRunner, checked
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import Acceleration, Backend, ProvisionPlan, ProvisionRequest, Target
from sinapsis_infra.provisioning.project_lock import (
    file_digest,
    project_sync_options,
    resolve_project_lock,
    write_project,
)
from sinapsis_infra.provisioning.resolution import locked_versions
from sinapsis_infra.runtimes.spec import ProviderSpec


def wheel(root: Path, name: str, requirements: tuple[str, ...] = (), *, extra: str | None = None) -> str:
    """Make a minimal wheel, including real dependency metadata."""
    filename = f"{name}-1.0.0-py3-none-any.whl"
    path = root / filename
    info = f"{name}-1.0.0.dist-info"
    metadata = f"Metadata-Version: 2.3\nName: {name}\nVersion: 1.0.0\n"
    if extra:
        metadata += f"Provides-Extra: {extra}\n"
    metadata += "".join(f"Requires-Dist: {item}\n" for item in requirements)
    with ZipFile(path, "w") as archive:
        archive.writestr(f"{info}/METADATA", metadata)
        archive.writestr(
            f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(f"{info}/RECORD", "")
        archive.writestr(f"{name}/__init__.py", "VALUE = 42\n")
    destination = root / "wheels" / file_digest(path) / filename
    destination.parent.mkdir(parents=True)
    path.replace(destination)
    return str(destination)


@pytest.mark.skipif(shutil.which("uv") is None or sys.platform != "linux", reason="real uv, Linux fixture")
def test_real_lock_and_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a selected extra and runtime dependencies without source overlays."""
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    app = wheel(tmp_path, "demo", ("dependency>=1; extra == 'demo'",), extra="demo")
    dependency = wheel(tmp_path, "dependency")
    runtime = wheel(tmp_path, "runtime", ("dependency>=1",))
    manifest = tmp_path / "pyproject.toml"
    original = '[project]\nname="demo"\nversion="1.0.0"\nrequires-python=">=3.13"\n[project.optional-dependencies]\ndemo=["dependency>=1"]\n'
    manifest.write_text(original)
    import platform

    target = Target("linux", "amd64" if platform.machine() == "x86_64" else "arm64")
    plan = ProvisionPlan(Backend.VENV, Acceleration.CPU, target, "3.13", "uv", "recipe")
    request = ProvisionRequest(project_file=str(manifest), local_wheels=(app, dependency, runtime))
    runner = SubprocessRunner()
    document, lock, exported = resolve_project_lock(runner, plan, request, ProviderSpec(), ("demo[demo]", "runtime"))
    assert locked_versions(exported) == {"demo": "1.0.0", "dependency": "1.0.0", "runtime": "1.0.0"}
    assert manifest.read_text() == original
    plan = replace(plan, project_manifest=document, project_lock=lock, lock=exported)
    workspace = tmp_path / "install"
    workspace.mkdir()
    project = write_project(workspace, plan, tmp_path)
    environment = workspace / "venv"
    checked(
        runner,
        (
            "uv",
            "--directory",
            str(project),
            "sync",
            "--frozen",
            "--no-dev",
            "--no-install-project",
            "--python",
            sys.executable,
            *project_sync_options(plan),
        ),
        environment={"UV_PROJECT_ENVIRONMENT": str(environment), "UV_CONSTRAINT": None},
    )
    assert (
        checked(
            runner,
            (
                str(environment / "bin/python"),
                "-I",
                "-c",
                "import demo, dependency, runtime; assert demo.VALUE == dependency.VALUE == runtime.VALUE",
            ),
        )
        == ""
    )
    assert tomllib.loads((project / "uv.lock").read_text()) == tomllib.loads(lock)
    # No source overlay or unverified mutable wheel is accepted.
    Path(dependency).write_bytes(b"corrupted")
    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(StateError, match="Cached wheel"):
        write_project(second, plan, tmp_path)


def test_registry_configuration_is_derived_without_dependency_duplication(tmp_path: Path) -> None:
    """A legacy explicit registry must not hide transitive patched dependencies."""
    from sinapsis_infra.provisioning.indexes import REGISTRY
    from sinapsis_infra.provisioning.project_lock import derived_manifest

    project = tmp_path / "pyproject.toml"
    project.write_text(
        '[project]\nname="demo"\nversion="1.0.0"\nrequires-python=">=3.13"\n'
        'dependencies=["sinapsis-polyfuzz>=1.1.0"]\n'
        '[[tool.uv.index]]\nname="sinapsis-private"\nurl="https://pypi.sinapsis.tech/"\nexplicit=true\n'
        '[[tool.uv.index]]\nname="sinapsis-protected"\nurl="https://private.pypi.sinapsis.tech/"\nexplicit=true\n'
    )
    plan = ProvisionPlan(Backend.VENV, Acceleration.CPU, Target("linux", "amd64"), "3.13", "uv", "recipe")
    request = ProvisionRequest(project_file=str(project), extra_index_urls=("https://example.org/simple",))
    result = tomllib.loads(derived_manifest(plan, request, ProviderSpec(), ("demo==1.0.0",), project, tmp_path))
    assert result["project"]["dependencies"] == ["sinapsis-polyfuzz>=1.1.0", "demo==1.0.0"]
    uv = result["tool"]["uv"]
    assert uv["index-strategy"] == "first-index"
    assert [entry["name"] for entry in uv["index"]] == [
        REGISTRY.dependencies,
        REGISTRY.pypi,
        REGISTRY.community,
        "user-1",
    ]
    assert uv["index"][0]["url"] == "https://pypi.sinapsis.tech/simple/"
