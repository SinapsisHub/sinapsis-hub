"""Regression tests for runtime return types and installed example paths."""

import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import Path as ZipPath
from zipfile import ZipFile

import pytest

from sinapsis_mcp import validation
from sinapsis_mcp.providers import examples, summaries


@pytest.mark.parametrize(
    ("mode", "output", "expected_count"),
    [("single", None, 1), ("single", "container", 1), ("generator", iter(range(12)), 12)],
)
def test_agent_return_types(monkeypatch: pytest.MonkeyPatch, mode: str, output: object, expected_count: int) -> None:
    """Call the Agent once and summarize outputs according to its execution mode."""
    agent = Mock(return_value=output, agent_attributes=SimpleNamespace(agent_mode=mode))
    builder = Mock(return_value=agent)
    monkeypatch.setitem(
        sys.modules, "sinapsis.agent", SimpleNamespace(AgentMode=SimpleNamespace(GENERATOR="generator"))
    )
    monkeypatch.setitem(sys.modules, "sinapsis.cli", SimpleNamespace(generic_agent_builder=builder))
    monkeypatch.setattr(summaries, "container_summary", Mock(side_effect=lambda container: container))

    response = validation.run_definition({"agent": {}})

    assert isinstance(builder.call_args.args[0], str)
    agent.assert_called_once_with(container=None)
    expected_outputs = list(range(2, 12)) if mode == "generator" else [output]
    assert response.data == {
        "output_count": expected_count,
        "outputs": expected_outputs,
        "truncated": expected_count > 10,
    }


@pytest.mark.parametrize(("mode", "output"), [("generator", None), ("single", iter(()))])
def test_agent_mode_mismatch(monkeypatch: pytest.MonkeyPatch, mode: str, output: object) -> None:
    """Reject a result that violates the selected execution mode."""
    agent = Mock(return_value=output, agent_attributes=SimpleNamespace(agent_mode=mode))
    monkeypatch.setitem(
        sys.modules, "sinapsis.agent", SimpleNamespace(AgentMode=SimpleNamespace(GENERATOR="generator"))
    )
    monkeypatch.setitem(sys.modules, "sinapsis.cli", SimpleNamespace(generic_agent_builder=Mock(return_value=agent)))
    with pytest.raises(TypeError, match="iterator"):
        validation.run_definition({"agent": {}})


def test_zip_distribution_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject non-filesystem metadata paths instead of interpreting them as disk paths."""
    example = "sample/configs/agent.yaml"
    with ZipFile(tmp_path / "package.zip", "w") as archive:
        archive.writestr(example, "agent: {}")
        root = ZipPath(archive)
        distribution = SimpleNamespace(
            files=[metadata.PackagePath(example)],
            version="1.0.0",
            locate_file=lambda path: root / str(path) if path else root,
        )
        monkeypatch.setattr(metadata, "distribution", lambda _: distribution)
        with pytest.raises(ValueError, match="filesystem-backed"):
            examples.get_example("sample", example)


def test_example_symlink_escape_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep symlink targets outside the distribution root inaccessible."""
    root = tmp_path / "site-packages"
    example = "sample/configs/agent.yaml"
    path = root / example
    path.parent.mkdir(parents=True)
    outside = tmp_path / "outside.yaml"
    outside.write_text("agent: {}", encoding="utf-8")
    path.symlink_to(outside)
    distribution = SimpleNamespace(
        files=[metadata.PackagePath(example)], version="1.0.0", locate_file=lambda path: root / path
    )
    monkeypatch.setattr(metadata, "distribution", lambda _: distribution)
    with pytest.raises(ValueError, match="distribution root"):
        examples.get_example("sample", example)
