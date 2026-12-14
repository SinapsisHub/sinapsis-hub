"""The protocol selection is ordinary package metadata, not another dependency installer."""

from pathlib import Path
from unittest.mock import patch

import pytest

from sinapsis_infra import cli
from sinapsis_infra.core.errors import MetadataError
from sinapsis_infra.core.models import DockerTarget, Target
from sinapsis_infra.core.protocol import ProtocolExtra, protocol_extras, protocol_requirement
from sinapsis_infra.projects.application import Application
from sinapsis_infra.projects.examples import load_examples
from sinapsis_infra.provisioning.request_cache import request_key
from sinapsis_infra.provisioning.resolution import package_requirements

PROJECT = """[project]
name = "sinapsis-demo"
version = "1.0.0"
requires-python = ">=3.13"

[tool.sinapsis.infra]
schema_version = 2
enabled = true
backends = ["venv", "docker"]
accelerators = ["cpu"]

[tool.sinapsis.infra.services.llama-server]
provider = "llama-cpp"
version = "v1.0.0"

[tool.sinapsis.examples.demo]
default_variant = "local"
dependencies = ["sinapsis-demo"]

[tool.sinapsis.examples.demo.entrypoint]
type = "agent"

[tool.sinapsis.examples.demo.variants.local]
services = ["llama-server"]
config = "local.yaml"

[tool.sinapsis.examples.demo.variants.remote]
config = "remote.yaml"
protocol = ["numpy"]
"""


def manifest(tmp_path: Path, protocol: str = "") -> Path:
    """Write synthetic demo metadata; no runtime packages are imported."""
    path = tmp_path / "pyproject.toml"
    path.write_text(PROJECT.replace('default_variant = "local"', f'default_variant = "local"\n{protocol}'))
    return path


def selected(path: Path, command: str, *options: str) -> tuple[str, ...]:
    """Resolve a CLI selection down to its real planner requirements."""
    args = cli.parse_args([command, "demo", "--source", str(path), "--backend", "venv", *options])
    application = cli.selected_application(args, cli.make_request(args))
    assert application is not None
    return package_requirements(application.request, {})


@pytest.mark.parametrize("command", ["plan", "provision", "launch"])
def test_cli_precedence(tmp_path: Path, command: str) -> None:
    """All provisioning commands honor the same catalog and explicit overrides."""
    path = manifest(tmp_path, 'protocol = ["pandas"]')
    assert "sinapsis-protocol[pandas]<2,>=1" in selected(path, command)
    assert "sinapsis-protocol[all]<2,>=1" in selected(path, command, "--protocol", "all")
    assert "sinapsis-protocol<2,>=1" in selected(path, command, "--protocol", "none")
    assert "sinapsis-protocol[cv2,numpy]<2,>=1" in selected(
        path, command, "--protocol", "numpy", "--protocol", "cv2,numpy"
    )


def test_catalog_default_and_variant_override(tmp_path: Path) -> None:
    """An undeclared agent defaults to all; variant metadata replaces the common selection."""
    path = manifest(tmp_path)
    assert "sinapsis-protocol[all]<2,>=1" in selected(path, "plan")
    path = manifest(tmp_path, 'protocol = ["pandas"]')
    examples = load_examples(path)
    assert examples[0].protocol == (ProtocolExtra.PANDAS,)
    assert examples[1].protocol == (ProtocolExtra.NUMPY,)
    args = cli.parse_args(["plan", "demo", "remote", "--source", str(path)])
    application = cli.selected_application(args, cli.make_request(args))
    assert application is not None
    assert "sinapsis-protocol[numpy]<2,>=1" in package_requirements(application.request, {})


@pytest.mark.parametrize("values", [(), ("dev",), ("bogus",), ("all", "pandas"), ("none", "numpy"), ("",)])
def test_invalid_selection(values: tuple[str, ...]) -> None:
    """Reject misspelled extras and combine neither special selection with another."""
    with pytest.raises(MetadataError):
        protocol_extras(values)


@pytest.mark.parametrize("declaration", ["protocol = []", 'protocol = "pandas"', 'protocol = ["none", "torch"]'])
def test_invalid_catalog(tmp_path: Path, declaration: str) -> None:
    """Malformed metadata fails before provisioning."""
    with pytest.raises(MetadataError):
        load_examples(manifest(tmp_path, declaration))


def test_cache_identity_and_service_isolation(tmp_path: Path) -> None:
    """Only the application changes when selecting different protocol extras."""
    path = manifest(tmp_path, 'protocol = ["pandas"]')

    def application(*flags: str) -> Application:
        args = cli.parse_args(["plan", "demo", "--source", str(path), "--backend", "docker", *flags])
        result = cli.selected_application(args, cli.make_request(args))
        assert result is not None
        return result

    default = application()
    explicit = application("--protocol", "pandas,pandas")
    changed = application("--protocol", "all")
    daemon = DockerTarget(Target("linux", "amd64"), "daemon", "context")
    assert request_key(default.request, daemon) == request_key(explicit.request, daemon)
    assert request_key(default.request, daemon) != request_key(changed.request, daemon)
    assert default.services == changed.services
    assert not default.services[0][1].example_requirements


def test_no_example_does_not_implicitly_add_protocol(tmp_path: Path) -> None:
    """Bare infrastructure commands remain lean unless explicitly requested."""
    with patch.object(cli, "selected_application", return_value=None), patch.object(cli, "resolve") as resolve:
        with patch.object(cli, "DockerSDKRunner"):
            # Stop at the actual planner boundary rather than provisioning anything.
            resolve.side_effect = RuntimeError("planner")
            for flags, expected in (
                ([], ()),
                (["--protocol", "pandas"], (protocol_requirement((ProtocolExtra.PANDAS,)),)),
            ):
                args = cli.parse_args(["plan", "--root", str(tmp_path), *flags])
                with pytest.raises(RuntimeError, match="planner"):
                    cli.execute(args)
                assert resolve.call_args.args[1].example_requirements == expected
