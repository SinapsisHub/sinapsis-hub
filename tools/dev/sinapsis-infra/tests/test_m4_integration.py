"""Exercise real uv resolution, installation and metadata discovery without network access."""

import base64
import hashlib
import shutil
import zipfile
from pathlib import Path

import pytest

from sinapsis_infra.core.commands import SubprocessRunner
from sinapsis_infra.provisioning.manager import InfrastructureManager
from sinapsis_infra.core.models import Acceleration, Backend, Capability, ProvisionRequest
from sinapsis_infra.provisioning.storage import Store
from sinapsis_infra.provisioning.resolution import locked_versions


def wheel(directory: Path, name: str, requirements: tuple[str, ...] = (), *, extras: tuple[str, ...] = ()) -> Path:
    normalized = name.replace("-", "_")
    version = "1.0.0"
    dist = f"{normalized}-{version}.dist-info"
    entries = {
        f"{normalized}/__init__.py": b"VALUE = 42\n",
        f"{dist}/METADATA": (
            f"Metadata-Version: 2.3\nName: {name}\nVersion: {version}\nRequires-Python: >=3.13\n"
            + "".join(f"Provides-Extra: {extra}\n" for extra in extras)
            + "".join(f"Requires-Dist: {item}\n" for item in requirements)
        ).encode(),
        f"{dist}/WHEEL": b"Wheel-Version: 1.0\nGenerator: sinx-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = []
    for filename, value in entries.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).decode().rstrip("=")
        record.append(f"{filename},sha256={digest},{len(value)}")
    record.append(f"{dist}/RECORD,,")
    entries[f"{dist}/RECORD"] = ("\n".join(record) + "\n").encode()
    path = directory / f"{normalized}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for filename, value in entries.items():
            archive.writestr(filename, value)
    return path


def local_metadata(directory: Path, name: str, deps: tuple[str, ...] = ()) -> Path:
    path = directory / name / "pyproject.toml"
    path.parent.mkdir()
    path.write_text(
        f'''[project]
name = "{name}"
version = "1.0.0"
requires-python = ">=3.13"
[tool.sinapsis.infra]
schema_version = 1
enabled = true
dependencies = {list(deps)!r}
''',
        encoding="utf-8",
    )
    return path


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required")
def test_real_application_lock_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    wheel(wheels, "sinapsis-test-root", ("sinapsis-test-leaf==1.0.0",))
    wheel(wheels, "sinapsis-test-leaf")
    paths = (local_metadata(tmp_path, "sinapsis-test-root"), local_metadata(tmp_path, "sinapsis-test-leaf"))
    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    manager = InfrastructureManager(SubprocessRunner(), Store(tmp_path / "state"))
    request = ProvisionRequest(
        backend=Backend.VENV,
        acceleration=Acceleration.CPU,
        packages=("sinapsis-test-root",),
        metadata_paths=tuple(map(str, paths)),
        name="app",
    )
    first = manager.provision(request)
    second = manager.provision(request)
    assert not first.reused and second.reused
    assert locked_versions(first.environment.plan.lock) == {
        "sinapsis-test-root": "1.0.0",
        "sinapsis-test-leaf": "1.0.0",
    }
    assert "sha256:" in first.environment.plan.lock
    assert not first.environment.plan.base_lock
    assert manager.store.inspect("app") == first.environment
    shutil.rmtree(first.environment.artifact)
    third = manager.provision(request)
    assert not third.reused
    assert third.environment.fingerprint == first.environment.fingerprint
    assert Path(third.environment.artifact).is_dir()


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required")
def test_example_accepts_third_party_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    wheel(wheels, "third-party-demo")
    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    manager = InfrastructureManager(SubprocessRunner(), Store(tmp_path / "state"))
    request = ProvisionRequest(
        backend=Backend.VENV,
        acceleration=Acceleration.CPU,
        example_requirements=("third-party-demo>=1",),
        name="third-party-example",
    )
    result = manager.provision(request)
    assert locked_versions(result.environment.plan.lock) == {"third-party-demo": "1.0.0"}
    assert manager.provision(request).reused


BANK_EXTRAS = """[project]
name = "sinapsis-bank-reconciliation"
version = "1.0.0"
requires-python = ">=3.13"
[project.optional-dependencies]
demo = ["demo-leaf"]
endpoint = ["endpoint-leaf"]
inplace = ["inplace-leaf"]
[tool.sinapsis.infra]
schema_version = 2
enabled = true
backends = ["venv"]
accelerators = ["cpu"]
[tool.sinapsis.infra.services.llama-server]
provider = "llama-cpp"
version = "v1.0.0"
[tool.sinapsis.examples.bank-reconciliation]
default_variant = "local"
acceleration = "cpu"
dependencies = ["sinapsis-bank-reconciliation[demo]"]
[tool.sinapsis.examples.bank-reconciliation.variants.local]
dependencies = ["sinapsis-bank-reconciliation[endpoint]"]
services = ["llama-server"]
[tool.sinapsis.examples.bank-reconciliation.variants.openai]
dependencies = ["sinapsis-bank-reconciliation[endpoint]"]
[tool.sinapsis.examples.bank-reconciliation.variants.inplace]
dependencies = ["sinapsis-bank-reconciliation[inplace]"]
"""


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required")
@pytest.mark.parametrize("variant,extra", [("local", "endpoint"), ("openai", "endpoint"), ("inplace", "inplace")])
def test_all_variants_install_shared_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str, extra: str
) -> None:
    from sinapsis_infra import cli
    from sinapsis_infra.provisioning.resolution import lock_entries

    (tmp_path / "pyproject.toml").write_text(BANK_EXTRAS, encoding="utf-8")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    extras = ("demo", "endpoint", "inplace")
    wheel(
        wheels,
        "sinapsis-bank-reconciliation",
        tuple(f'{name}-leaf; extra == "{name}"' for name in extras),
        extras=extras,
    )
    for name in extras:
        wheel(wheels, f"{name}-leaf")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    args = cli.parse_args(["provision", "bank-reconciliation", variant])
    app = cli.selected_application(args, cli.make_request(args))
    assert app is not None
    assert app.request.example_requirements == (
        "sinapsis-bank-reconciliation[demo]",
        f"sinapsis-bank-reconciliation[{extra}]",
    )
    manager = InfrastructureManager(SubprocessRunner(), Store(tmp_path / "state"))
    # The standalone service is deliberately independent; test the Python app only.
    result = manager.provision(app.request)
    plan = result.environment.plan
    assert plan.packages == (f"sinapsis-bank-reconciliation[demo,{extra}]==1.0.0",)
    assert locked_versions(plan.lock) == {
        "sinapsis-bank-reconciliation": "1.0.0",
        "demo-leaf": "1.0.0",
        f"{extra}-leaf": "1.0.0",
    }
    entry = next(item for item in lock_entries(plan.lock) if item.name == "sinapsis-bank-reconciliation")
    assert entry.extras == {"demo", extra}
    assert manager.provision(app.request).reused


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required")
def test_missing_published_extra_is_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sinapsis_infra import cli
    from sinapsis_infra.core.errors import MetadataError

    (tmp_path / "pyproject.toml").write_text(BANK_EXTRAS, encoding="utf-8")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    # Simulate a previously published wheel that predates the demo extra.
    wheel(wheels, "sinapsis-bank-reconciliation", ('endpoint-leaf; extra == "endpoint"',), extras=("endpoint",))
    wheel(wheels, "endpoint-leaf")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    args = cli.parse_args(["provision", "bank-reconciliation", "openai"])
    app = cli.selected_application(args, cli.make_request(args))
    assert app is not None
    manager = InfrastructureManager(SubprocessRunner(), Store(tmp_path / "state"))
    with pytest.raises(MetadataError, match="omitted requested extras.*demo"):
        manager.provision(app.request)
    assert not tuple((tmp_path / "state" / "venvs").glob("*"))


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required")
def test_editable_default_variant_uses_unpublished_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sinapsis_infra import cli
    from sinapsis_infra.core.errors import StateError
    from sinapsis_infra.provisioning.backends.venv import venv_python, verify_venv

    source = tmp_path / "local checkout"
    source.mkdir()
    metadata = source / "pyproject.toml"
    metadata.write_text(
        BANK_EXTRAS
        + """
[build-system]
requires = []
build-backend = "editable_backend"
backend-path = ["."]
""",
        encoding="utf-8",
    )
    shutil.copyfile(Path(__file__).parent / "fixtures/editable_backend.py", source / "editable_backend.py")
    module = source / "src/sinapsis_bank_reconciliation.py"
    module.parent.mkdir()
    module.write_text('VALUE = "local"\n', encoding="utf-8")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    # Published release has neither local extra. It must not be selected.
    wheel(wheels, "sinapsis-bank-reconciliation")
    for name in ("demo", "endpoint", "inplace", "new"):
        wheel(wheels, f"{name}-leaf")
    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(source)
    runner = SubprocessRunner()
    manager = InfrastructureManager(runner, Store(tmp_path / "state"))

    def selected(arguments: list[str]) -> ProvisionRequest:
        args = cli.parse_args(arguments)
        app = cli.selected_application(args, cli.make_request(args))
        assert app is not None
        assert app.example.variant == "local"
        assert app.services[0][1].editable_path is None
        return app.request

    request = selected(["provision", "bank-reconciliation", "--editable"])
    assert request.name == "bank-reconciliation-local-editable"
    result = manager.provision(request)
    environment = result.environment
    plan = environment.plan
    assert plan.editable is not None
    assert plan.editable.extras == ("demo", "endpoint")
    assert plan.editable.path == str(source)
    assert locked_versions(plan.lock) == {"demo-leaf": "1.0.0", "endpoint-leaf": "1.0.0"}
    assert manager.store.inspect(result.name) == environment
    assert manager.provision(request).reused
    python = str(venv_python(Path(environment.artifact), plan))
    args = (python, "-I", "-c", "import sinapsis_bank_reconciliation as m; print(m.VALUE)")
    assert runner.run(args).stdout.strip() == "local"
    module.write_text('VALUE = "updated local"\n', encoding="utf-8")
    assert runner.run(args).stdout.strip() == "updated local"
    assert manager.provision(request).reused

    # Changing packaging metadata forces a new lock and leaves source code live.
    metadata.write_text(metadata.read_text().replace('demo = ["demo-leaf"]', 'demo = ["new-leaf"]'))
    with pytest.raises(StateError, match="Editable metadata changed"):
        verify_venv(runner, Path(environment.artifact), plan)
    monkeypatch.chdir(tmp_path)
    explicit = selected(["provision", "bank-reconciliation", "--source", str(source), "--editable"])
    changed = manager.provision(explicit)
    assert not changed.reused
    assert changed.environment.fingerprint != environment.fingerprint
    assert locked_versions(changed.environment.plan.lock) == {"new-leaf": "1.0.0", "endpoint-leaf": "1.0.0"}

    # An editable project can also have no external dependency lock at all.
    metadata.write_text(metadata.read_text().replace('["new-leaf"]', "[]").replace('["endpoint-leaf"]', "[]"))
    empty = manager.provision(explicit)
    assert locked_versions(empty.environment.plan.lock) == {}
    assert manager.provision(explicit).reused


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required")
@pytest.mark.parametrize(
    "selection,expected",
    [
        ("pandas", {"protocol-pandas-leaf", "protocol-arrow-leaf"}),
        ("none", set()),
        ("all", {"protocol-pandas-leaf", "protocol-arrow-leaf", "protocol-torch-leaf"}),
    ],
)
def test_protocol_extras_resolve_using_wheel_metadata(tmp_path: Path, selection: str, expected: set[str]) -> None:
    """uv, not infra, expands optional dependencies from the wheel's metadata."""
    import subprocess
    import tomllib

    from sinapsis_infra.core.protocol import protocol_extras, protocol_requirement

    wheels = tmp_path / "wheels"
    wheels.mkdir()
    wheel(
        wheels,
        "sinapsis-protocol",
        (
            'protocol-pandas-leaf; extra == "pandas" or extra == "all"',
            'protocol-arrow-leaf; extra == "pandas" or extra == "all"',
            'protocol-torch-leaf; extra == "torch" or extra == "all"',
        ),
        extras=("pandas", "torch", "all"),
    )
    for name in ("protocol-pandas-leaf", "protocol-arrow-leaf", "protocol-torch-leaf"):
        wheel(wheels, name)
    requirement = protocol_requirement(protocol_extras((selection,)))
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "test-runtime"\nversion = "0"\nrequires-python = ">=3.13"\n'
        f'dependencies = ["{requirement}"]\n',
        encoding="utf-8",
    )
    subprocess.run(
        [
            "uv",
            "--no-config",
            "lock",
            "--offline",
            "--no-index",
            "--find-links",
            str(wheels),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--python",
            "3.13",
            "--no-python-downloads",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    lock = tomllib.loads((tmp_path / "uv.lock").read_text(encoding="utf-8"))
    names = {package["name"] for package in lock["package"]}
    assert names == {"test-runtime", "sinapsis-protocol", *expected}
