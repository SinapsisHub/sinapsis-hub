"""MCP integration checks; require the real protocol SDK."""

import asyncio
from importlib.util import find_spec
from typing import Literal

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.skipif(find_spec("mcp") is None, reason="MCP SDK unavailable")
def test_default_tool_surface() -> None:
    """Confirm that public servers expose no privileged operations."""
    from sinapsis_mcp.server import create_server
    from sinapsis_mcp.settings import Settings

    async def check() -> None:
        server = create_server(Settings(transport="streamable-http"))
        tools = await server.list_tools()
        assert {tool.name for tool in tools} == {
            "search_templates",
            "get_template",
            "list_packages",
            "search_documentation",
            "get_documentation",
        }

    asyncio.run(check())


@pytest.mark.skipif(find_spec("mcp") is None, reason="MCP SDK unavailable")
@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_stdio_protocol(mode: Literal["auto", "legacy"]) -> None:
    """Exercise real stdio with current and pre-2026 protocol negotiation."""
    import sys

    from mcp import Client, StdioServerParameters

    async def check() -> None:
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "sinapsis_mcp.server"])
        async with asyncio.timeout(20), Client(parameters, mode=mode) as client:
            if mode == "auto":
                assert client.protocol_version >= "2026-07-28"
            else:
                assert client.protocol_version <= "2025-11-25"
            tools = await client.list_tools()
            assert "get_template" in {tool.name for tool in tools.tools}
            response = await client.call_tool("get_template", {"template_id": "../jobs"})
            assert response.is_error

    asyncio.run(check())
