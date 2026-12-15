"""Offline tests of the provider boundaries; no real service or runtime required."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from sinapsis_mcp.models import result
from sinapsis_mcp.providers import local
from sinapsis_mcp.providers.documentation import DocumentationProvider, path_segment
from sinapsis_mcp.settings import DEFAULTS, Settings


@pytest.mark.parametrize("flags", [{"cloud": True}, {"local": True}, {"local_api": True}, {"execution": True}])
def test_http_cannot_expose_privileged_tools(flags: dict[str, bool]) -> None:
    """Reject every privileged option in HTTP mode."""
    with pytest.raises(ValidationError):
        Settings.model_validate({"transport": "streamable-http", **flags})


def test_execution_requires_backend() -> None:
    """Do not register execution implicitly."""
    with pytest.raises(ValidationError):
        Settings(execution=True)


@pytest.mark.parametrize("value", ["", "..", ".", "a/b", "a\\b", "%2f", "../jobs"])
def test_path_segment_rejects_traversal(value: str) -> None:
    """Only allow single path segments for resource identifiers."""
    with pytest.raises(ValueError):
        path_segment(value)


def test_public_search_preserves_metadata() -> None:
    """Send documented filters and retain pagination without guessing item fields."""
    payload = {"items": [{"id": "test", "class_name": "Example"}], "total": 1}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/documentation/releases/latest/templates"
        assert dict(request.url.params) == {"q": "ocr", "package": "test", "limit": "4", "offset": "2"}
        assert "authorization" not in request.headers
        return httpx.Response(200, json=payload)

    async def check() -> None:
        async with httpx.AsyncClient(base_url=DEFAULTS.api_url, transport=httpx.MockTransport(handler)) as client:
            response = await DocumentationProvider(client).search_templates("latest", "ocr", "test", None, None, 4, 2)
            assert response.data == payload
            assert response.source == "documentation:latest"

    asyncio.run(check())


@pytest.mark.parametrize("status", [401, 403, 404, 429, 503])
def test_http_error_does_not_expose_body(status: int) -> None:
    """Keep upstream errors actionable without exposing potentially private response bodies."""

    async def check() -> None:
        transport = httpx.MockTransport(lambda _: httpx.Response(status, text="private response"))
        async with httpx.AsyncClient(base_url=DEFAULTS.api_url, transport=transport) as client:
            with pytest.raises(ValueError, match=f"HTTP {status}") as error:
                await DocumentationProvider(client).get_template("latest", "test")
            assert "private response" not in str(error.value)

    asyncio.run(check())


def test_large_response_rejected() -> None:
    """Refuse oversized results rather than silently truncate structured data."""
    with pytest.raises(ValueError, match="exceeds"):
        result("test", "x" * DEFAULTS.max_response_bytes)


def test_child_output_captured(tmp_path: Path) -> None:
    """Keep subprocess stdout separate from the MCP protocol."""
    response = asyncio.run(
        local.run_command(Settings(project_dir=tmp_path), sys.executable, "-c", "import sys; sys.stdout.write('ok')")
    )
    assert response.data == {"returncode": 0, "stdout": "ok", "stderr": "", "truncated": False}


def test_child_timeout(tmp_path: Path) -> None:
    """Terminate a long-running subprocess on timeout."""
    with pytest.raises(ValueError, match="time limit"):
        asyncio.run(
            local.run_command(
                Settings(project_dir=tmp_path, local_timeout=0.1), sys.executable, "-c", "import time; time.sleep(10)"
            )
        )


def test_result_can_be_serialized() -> None:
    """Return structured JSON without an alternative domain schema."""
    response = result("test", {"items": [{"version": "1.0.0"}]})
    assert json.loads(response.model_dump_json())["data"] == {"items": [{"version": "1.0.0"}]}
