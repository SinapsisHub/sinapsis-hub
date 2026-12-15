"""Exercise the v2 SDK contract and both transport paths without live API calls."""

import asyncio
import socket
import sys
from importlib.util import find_spec
from typing import Literal
from unittest.mock import AsyncMock

import httpx
import pytest

from sinapsis_mcp.models import Result

pytestmark = [pytest.mark.integration, pytest.mark.skipif(find_spec("mcp") is None, reason="MCP SDK unavailable")]


def test_structured_result_and_annotations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check real v2 schema registration and structured output with a mocked upstream."""
    from mcp import Client

    from sinapsis_mcp.providers.documentation import DocumentationProvider
    from sinapsis_mcp.server import create_server
    from sinapsis_mcp.settings import Settings

    get_template = AsyncMock(return_value=Result(source="documentation:latest", data={"id": "Example"}))
    monkeypatch.setattr(DocumentationProvider, "get_template", get_template)

    async def check() -> None:
        async with Client(create_server(Settings()), raise_exceptions=True) as client:
            tools = await client.list_tools()
            tool = next(tool for tool in tools.tools if tool.name == "get_template")
            assert tool.annotations is not None
            assert tool.annotations.read_only_hint is True
            assert tool.annotations.destructive_hint is False
            assert tool.annotations.open_world_hint is True
            assert "template_id" in tool.input_schema["properties"]
            assert tool.output_schema is not None
            response = await client.call_tool("get_template", {"template_id": "Example"})
            assert not response.is_error
            assert response.structured_content == {"source": "documentation:latest", "data": {"id": "Example"}}

    asyncio.run(check())
    get_template.assert_awaited_once_with("latest", "Example")


async def wait_for_http(process: asyncio.subprocess.Process, url: str) -> None:
    """Wait for the finite readiness response without opening an MCP event stream."""
    try:
        async with asyncio.timeout(10), httpx.AsyncClient(timeout=1, trust_env=False) as client:
            while process.returncode is None:
                try:
                    response = await client.get(url)
                    assert response.status_code == 200, f"Unexpected MCP probe status: {response.status_code}"
                    return
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    await asyncio.sleep(0.05)
    except TimeoutError as error:
        raise AssertionError("MCP HTTP server did not become ready within 10 seconds.") from error
    raise AssertionError(f"MCP HTTP process exited with code {process.returncode}")


@pytest.mark.skipif(find_spec("sinapsis") is None, reason="HTTP extra unavailable")
@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize("path", ["/mcp", "/custom/mcp"])
def test_http_protocol(mode: Literal["auto", "legacy"], path: str) -> None:
    """Exercise the real HTTP CLI and ensure its public surface remains read-only."""
    from mcp import Client

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    url = f"{base_url}{path}"

    async def check() -> None:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "sinapsis_mcp.server",
            "--transport",
            "streamable-http",
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "--path",
            path,
            "--allowed-hosts",
            f"127.0.0.1:{port}",
            "--allowed-origins",
            "",
        )
        try:
            await wait_for_http(process, f"{base_url}/readyz")
            async with asyncio.timeout(30), Client(url, mode=mode) as client:
                if mode == "auto":
                    assert client.protocol_version >= "2026-07-28"
                else:
                    assert client.protocol_version <= "2025-11-25"
                tools = await client.list_tools()
                assert {tool.name for tool in tools.tools} == {
                    "search_templates",
                    "get_template",
                    "list_packages",
                    "search_documentation",
                    "get_documentation",
                }
                response = await client.call_tool("get_template", {"template_id": "../jobs"})
                assert response.is_error
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except TimeoutError:
                    process.kill()
                    await process.wait()

    asyncio.run(check())
