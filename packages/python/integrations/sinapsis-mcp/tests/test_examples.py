"""Example retrieval and output summaries without model dependencies."""

from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

from sinapsis_mcp.providers import examples
from sinapsis_mcp.providers.summaries import container_summary


def test_recorded_configs_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read files outside the distribution's recorded example paths."""
    config = tmp_path / "sample/configs/agent.yml"
    config.parent.mkdir(parents=True)
    config.write_text("agent: {}", encoding="utf-8")
    dist = SimpleNamespace(
        files=[
            metadata.PackagePath("sample/configs/agent.yml"),
            metadata.PackagePath("../configs/other.yml"),
            metadata.PackagePath("sample/private.yml"),
        ],
        version="1.0.0",
        locate_file=lambda path: tmp_path / path,
    )
    monkeypatch.setattr(metadata, "distribution", lambda _: dist)
    assert examples.list_examples("sample").data["examples"] == ["sample/configs/agent.yml"]
    assert examples.get_example("sample", "sample/configs/agent.yml").data["yaml"] == "agent: {}"
    with pytest.raises(ValueError):
        examples.get_example("sample", "../configs/other.yml")


def test_container_summary() -> None:
    """Preserve bounded text and counts without serializing binary packets."""
    container = SimpleNamespace(
        container_id="test",
        images=[object()],
        audios=[],
        texts=[SimpleNamespace(content="x" * 3000)],
        llm_conversations=[],
        files=[],
        time_series=[],
        data_frames=[],
        binary_data=[],
        generic_data={},
    )
    summary = container_summary(container)
    assert summary["packet_counts"]["images"] == 1
    assert len(summary["texts"][0]) == 2000
    assert summary["text_truncated"] is True


def test_cloud_message_summary() -> None:
    """Keep the actual decoded SSE message field names used by the CLI."""
    from sinapsis_mcp.providers.cloud import summarize_message

    message = SimpleNamespace(
        agent_id="agent",
        agent_status="done",
        agent_error=None,
        timestamp="test",
        template_data=[SimpleNamespace(template_name="example", status="done", error=None, output=None)],
    )
    assert summarize_message(message)["templates"] == [
        {"template_name": "example", "status": "done", "error": None, "output": None}
    ]
