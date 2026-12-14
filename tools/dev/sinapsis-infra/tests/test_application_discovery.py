"""Regression coverage for configuration-first provisioning, without external I/O."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from sinapsis_infra import cli
from sinapsis_infra.projects import discovery
from sinapsis_infra.projects.application import application_request, application_result
from sinapsis_infra.core.errors import CompatibilityError, InfraError, MetadataError
from sinapsis_infra.projects.examples import load_examples, select_example
from sinapsis_infra.projects.metadata import load_metadata
from sinapsis_infra.core.models import Acceleration, Backend, Capability, ProvisionPlan, ProvisionRequest, Target
from sinapsis_infra.provisioning.resolution import combine_requirements

HUB = Path(__file__).resolve().parents[1] / "examples/schema2"
BANK = HUB / "applications/bank-reconciliation/pyproject.toml"
CHATBOT = HUB / "packages/python/sinapsis-chatbots/pyproject.toml"
NAME = "bank-reconciliation"
SHA = "a" * 40


def test_schema_two_default_and_inheritance() -> None:
    local = select_example(BANK, NAME, None)
    remote = select_example(BANK, NAME, "openai")
    assert local.variant == "local"
    assert local.entrypoint == remote.entrypoint
    assert local.acceleration == remote.acceleration == Acceleration.CPU
    assert local.packages[-1] == "sinapsis-llama-cpp[server]"
    assert local.dependencies == ()
    assert remote.services == ()
    assert len(local.services) == 1
    assert "sinapsis-llama-cpp[server]" not in remote.packages
    assert load_metadata(BANK).requirements.dependencies == ()


def test_package_extra_stays_a_requirement() -> None:
    example = select_example(CHATBOT, "chatbot", "torch")
    assert example.packages == ("sinapsis-chatbots[torch]",)
    assert example.dependencies == ()


@pytest.mark.parametrize(
    "old,new",
    [
        ('default_variant = "local"', 'default_variant = "unknown"'),
        ('services = ["llama-server"]', 'services = ["missing"]'),
        ('config = "configs/local.yml"', 'config = "../escape"'),
        ('path = "app.py"', 'path = "C:/escape"'),
        ('type = "streamlit"', 'type = "unknown"'),
        ('dependencies = ["sinapsis-openai"]', 'packages = ["sinapsis-openai"]'),
        ("enabled = true", "enabled = false"),
        ("enabled = true", 'enabled = true\ndependencies = ["torch"]'),
        ("schema_version = 2", "schema_version = 99"),
    ],
)
def test_invalid_schema_two(tmp_path: Path, old: str, new: str) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(BANK.read_text().replace(old, new), encoding="utf-8")
    with pytest.raises(MetadataError):
        load_examples(path)


def test_discovery_from_root_and_package() -> None:
    assert discovery.discover(NAME, cwd=HUB).kind == "application"
    assert discovery.discover("chatbot", cwd=CHATBOT.parent).kind == "package"
    assert discovery.discover(NAME, cwd=BANK.parent / "configs").path == str(BANK)


def test_local_source_never_falls_back_on_invalid_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text("invalid [", encoding="utf-8")
    remote = Mock()
    monkeypatch.setattr(discovery, "remote_project", remote)
    with pytest.raises(MetadataError):
        discovery.discover(NAME, cwd=tmp_path)
    remote.assert_not_called()


def test_ambiguous_catalog_and_repository(tmp_path: Path) -> None:
    for directory in ("a", "b"):
        path = tmp_path / "applications" / directory / "pyproject.toml"
        path.parent.mkdir(parents=True)
        path.write_text(BANK.read_text(), encoding="utf-8")
    with pytest.raises(MetadataError, match="Ambiguous"):
        discovery.discover(NAME, cwd=tmp_path)
    with pytest.raises(MetadataError, match="duplicate"):
        discovery.generate_catalog(tmp_path)


def test_remote_revision_is_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    def fetch(url: str) -> bytes:
        urls.append(url)
        if "/commits/" in url:
            return json.dumps({"sha": SHA}).encode()
        if url.endswith("catalog.json"):
            return json.dumps(discovery.generate_catalog(HUB)).encode()
        return BANK.read_bytes()

    monkeypatch.setattr(discovery, "fetch", fetch)
    result = discovery.remote_project(NAME, "release-tag")
    assert result.revision == SHA
    assert all(f"/{SHA}/" in url for url in urls[1:])
    assert len(urls) == 3


@pytest.mark.parametrize(
    "path", ["../../escape", "applications/../bad", "applications/%2e%2e", "packages/python/x/extra"]
)
def test_remote_paths_are_validated(path: str) -> None:
    content = {"schema_version": 1, "entries": [{"name": NAME, "kind": "application", "path": path}]}
    with pytest.raises(MetadataError):
        discovery.catalog_entries(json.dumps(content).encode())


def test_simple_cli_and_service_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(BANK.parent)
    args = cli.parse_args(["provision", NAME, "local", "--service-accelerator", "llama-server=metal"])
    app = cli.selected_application(args, cli.make_request(args))
    assert app is not None
    assert app.request.acceleration == Acceleration.CPU
    assert app.request.backend == Backend.VENV
    assert app.request.name == "bank-reconciliation-local"
    assert app.services[0][1].acceleration == Acceleration.METAL
    assert app.services[0][1].dependencies == (Capability.LLAMA_SERVER,)
    assert app.services[0][1].packages == ()
    assert app.services[0][1].llama_version == "v1.0.0"


def test_legacy_flags_still_parse() -> None:
    args = cli.parse_args(["provision", "--backend=docker", "--deps=torch", "--name=old", "--no-build"])
    request = cli.make_request(args)
    assert request.backend == Backend.DOCKER
    assert request.dependencies == (Capability.TORCH,)
    assert request.name == "old"
    assert request.no_build
    assert cli.selected_application(args, request) is None
    assert cli.parse_args(["run", "--env", "old", "--", "python", "--version"]).env == "old"


@pytest.mark.parametrize("help_flag,visible", [("--help", False), ("--help-all", True)])
def test_progressive_help(help_flag: str, visible: bool, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(["provision", help_flag])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert ("--cuda-version" in output) is visible
    assert "--help-all" in output


def test_explicit_auto_overrides_variant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(BANK.parent)
    args = cli.parse_args(["plan", NAME, "--acceleration=auto"])
    app = cli.selected_application(args, cli.make_request(args))
    assert app is not None
    assert app.request.acceleration == Acceleration.AUTO


def test_invalid_service_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(BANK.parent)
    args = cli.parse_args(["provision", NAME, "openai", "--service-accelerator", "llama-server=cpu"])
    with pytest.raises(MetadataError):
        cli.selected_application(args, cli.make_request(args))


def test_project_constraints_are_enforced() -> None:
    request = ProvisionRequest(supported_backends=(Backend.VENV,), supported_accelerators=("cpu",))
    with pytest.raises(CompatibilityError):
        combine_requirements(request, (), Backend.DOCKER)
    _, allowed = combine_requirements(request, (), Backend.VENV)
    assert allowed == {Acceleration.CPU}


def test_application_dry_run_reuses_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    project = discovery.project_at(BANK)
    example = select_example(BANK, NAME, None)
    app = application_request(project, example, ProvisionRequest())
    requests: list[ProvisionRequest] = []

    def resolve(_runner: object, request: ProvisionRequest) -> ProvisionPlan:
        requests.append(request)
        return ProvisionPlan(Backend.VENV, request.acceleration, Target("linux", "amd64"), "3.13", "uv", "recipe")

    monkeypatch.setattr("sinapsis_infra.projects.application.resolve", resolve)
    result = application_result(app, Mock())
    assert requests == [app.request, app.services[0][1]]
    assert result["variant"] == "local"
    assert result["services"]


def test_cli_rejects_conflicting_selection() -> None:
    args = cli.parse_args(["provision", NAME, "--example", "different"])
    with pytest.raises(InfraError, match="Conflicting"):
        cli.selected_application(args, cli.make_request(args))


def test_example_dependencies_are_not_legacy_cli_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sinapsis_infra.provisioning.resolution import metadata_catalog, package_requirements

    path = tmp_path / "applications/sinapsis-bank-reconciliation/pyproject.toml"
    path.parent.mkdir(parents=True)
    path.write_text(
        BANK.read_text().replace(
            '"sinapsis-llama-cpp[server]"', '"sinapsis-llama-cpp[server]", "llama-cpp-python>=0.3.16,<0.4"'
        )
    )
    sibling = tmp_path / "packages/python/readers/pyproject.toml"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("""[project]
name = "sinapsis-data-readers"
version = "1.2.3"
[tool.sinapsis.infra]
schema_version = 2
enabled = true
""")
    monkeypatch.chdir(path.parent)
    args = cli.parse_args(["provision", NAME, "local", "--service-accelerator", "llama-server=cpu"])
    app = cli.selected_application(args, cli.make_request(args))
    assert app is not None
    assert not app.request.packages
    assert set(app.request.metadata_paths) == {str(path), str(sibling)}
    packages = package_requirements(app.request, metadata_catalog(app.request.metadata_paths))
    assert "llama-cpp-python<0.4,>=0.3.16" in packages
    assert "sinapsis-bank-reconciliation[webapp]==1.0.1" in packages
    assert "sinapsis-data-readers==1.2.3" in packages
    assert app.services[0][1].acceleration == Acceleration.CPU
    assert not app.services[0][1].example_requirements
    assert not app.services[0][1].metadata_paths


def test_legacy_flag_still_rejects_third_party_requirements() -> None:
    from sinapsis_infra.provisioning.resolution import package_requirements

    request = ProvisionRequest(packages=("llama-cpp-python",), packages_auto=False)
    with pytest.raises(MetadataError, match="--sinapsis-packages accepts Sinapsis distributions only"):
        package_requirements(request, {})


def test_no_discovery_retains_manual_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(BANK.parent)
    args = cli.parse_args(["provision", NAME, "local", "--no-discovery"])
    app = cli.selected_application(args, cli.make_request(args))
    assert app is not None
    assert not app.request.metadata_paths
    assert not app.request.packages_auto


def test_binding_requirement_selects_provider_before_first_uv_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    from sinapsis_infra.core.models import Host
    from sinapsis_infra.provisioning import planner
    from sinapsis_infra.runtimes.llama_cpp.provider import LLAMA_INDEX
    from sinapsis_infra.runtimes.spec import ProviderSpec

    target = Target("linux", "amd64")
    host = Host(target, "amd64", "3.13.5", (), "0.10.0", False)
    plan = ProvisionPlan(Backend.VENV, Acceleration.CPU, target, "3.13.5", "uv", "recipe")
    requirements = ("llama-cpp-python>=0.3.16",)
    request = ProvisionRequest(backend=Backend.VENV, acceleration=Acceleration.CPU, example_requirements=requirements)
    calls: list[ProviderSpec] = []

    def compile_profile(
        _runner: object, _plan: ProvisionPlan, _request: ProvisionRequest, spec: ProviderSpec, packages: tuple[str, ...]
    ) -> tuple[ProvisionPlan, ProviderSpec, str]:
        calls.append(spec)
        assert packages == requirements
        assert Capability.LLAMA_CPP in spec.capabilities
        assert f"{LLAMA_INDEX}/cpu" in spec.uv_options
        return _plan, spec, "llama-cpp-python==0.3.16 --hash=sha256:" + "a" * 64 + "\n"

    monkeypatch.setattr(planner, "compile_profile", compile_profile)
    _, spec, _ = planner.resolve_dependencies(Mock(), plan, request, host, {}, requirements)
    assert len(calls) == 1
    assert spec.capabilities == (Capability.LLAMA_CPP,)


def test_explicit_metadata_takes_precedence(tmp_path: Path) -> None:
    override = tmp_path / "pyproject.toml"
    override.write_text(BANK.read_text().replace('version = "1.0.1"', 'version = "1.0.2"'))
    project = discovery.project_at(BANK)
    example = select_example(BANK, NAME, "openai")
    app = application_request(project, example, ProvisionRequest(metadata_paths=(str(override),)))
    assert app.request.metadata_paths == (str(override),)
    assert not app.services
    assert not any("llama-cpp" in item for item in app.request.example_requirements)


def test_requirement_merging_preserves_constraints_and_extras() -> None:
    from sinapsis_infra.provisioning.resolution import merge_package_requirements

    assert merge_package_requirements(
        (
            "Sinapsis_Bank_Reconciliation[Demo]>=1",
            "sinapsis-bank-reconciliation[Endpoint]<2",
            "sinapsis-bank-reconciliation>=1.1",
            "other-package",
        )
    ) == ("other-package", "sinapsis-bank-reconciliation[demo,endpoint]<2,>=1,>=1.1")


def test_editable_rejects_remote_before_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    remote = Mock()
    monkeypatch.setattr(discovery, "remote_project", remote)
    args = cli.parse_args(["provision", NAME, "--ref", "main", "--editable"])
    with pytest.raises(MetadataError, match="remote"):
        cli.selected_application(args, cli.make_request(args))
    remote.assert_not_called()


@pytest.mark.parametrize("flags", [("--backend", "docker"), ("--base-only",), ("--no-discovery",)])
def test_editable_rejects_incompatible_modes(flags: tuple[str, ...]) -> None:
    args = cli.parse_args(["provision", NAME, "--source", str(BANK), "--editable", *flags])
    with pytest.raises(MetadataError, match="--editable"):
        cli.selected_application(args, cli.make_request(args))


def test_editable_without_local_checkout_never_fetches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    remote = Mock()
    monkeypatch.setattr(discovery, "remote_project", remote)
    args = cli.parse_args(["provision", NAME, "--editable"])
    with pytest.raises(MetadataError, match="requires a local example"):
        cli.selected_application(args, cli.make_request(args))
    remote.assert_not_called()


def test_editable_requires_local_package_and_declared_extras(tmp_path: Path) -> None:
    from sinapsis_infra.projects.editable import resolve_editable

    path = tmp_path / "pyproject.toml"
    path.write_text('[project]\nname = "sinapsis-demo"\nversion = "1.0.0"\n')
    with pytest.raises(MetadataError, match="own package"):
        resolve_editable(str(tmp_path), ("sinapsis-other",))
    with pytest.raises(MetadataError, match="does not declare extras: demo"):
        resolve_editable(str(tmp_path), ("sinapsis-demo[demo]",))
    with pytest.raises(MetadataError, match="does not satisfy"):
        resolve_editable(str(tmp_path), ("sinapsis-demo==2.0.0",))


def test_nested_package_projects_and_catalog(tmp_path: Path) -> None:
    root = tmp_path / "packages/python"
    package = root / "ai/chatbots/sinapsis-chatbots"
    package.mkdir(parents=True)
    manifest = package / "pyproject.toml"
    manifest.write_bytes(CHATBOT.read_bytes())
    for ignored in (package / "examples/nested", root / ".venv/site-packages", root / "build/copied"):
        ignored.mkdir(parents=True)
        (ignored / "pyproject.toml").write_bytes(CHATBOT.read_bytes())
    assert discovery.hub_projects(tmp_path) == (manifest,)
    project = discovery.discover("chatbot", cwd=tmp_path)
    assert project.kind == "package"
    assert project.path == str(manifest)
    catalog = discovery.generate_catalog(tmp_path)
    entries = discovery.catalog_entries(json.dumps(catalog).encode())
    assert entries[0]["path"] == "packages/python/ai/chatbots/sinapsis-chatbots"
