"""Actual-runtime checks; enable with the optional local dependencies installed."""

import asyncio
from importlib.util import find_spec

import pytest

from sinapsis_mcp.providers import local
from sinapsis_mcp.settings import Settings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        find_spec("sinapsis") is None or find_spec("sinapsis_contracts") is None,
        reason="Sinapsis runtime or contracts unavailable",
    ),
]


def test_native_hello_world() -> None:
    """Discover, inspect, validate and execute the runtime's built-in example."""
    settings = Settings(local=True, execution=True)
    definition = {
        "agent": {"name": "hello_world"},
        "templates": [
            {"template_name": "InputTemplate", "class_name": "InputTemplate", "attributes": {}},
            {
                "template_name": "HelloWorld",
                "class_name": "HelloWorld",
                "template_input": "InputTemplate",
                "attributes": {"display_text": "MCP runtime test"},
            },
            {
                "template_name": "DisplayHelloWorld",
                "class_name": "DisplayHelloWorld",
                "template_input": "HelloWorld",
                "attributes": {},
            },
        ],
    }

    async def check() -> None:
        assert "HelloWorld" in (await local.list_templates(settings)).data["names"]
        assert (
            "display_text"
            in (await local.inspect_template(settings, "HelloWorld")).data["attributes_schema"]["properties"]
        )
        assert (await local.validate_agent(settings, definition)).data["valid"] is True
        assert "MCP runtime test" in str((await local.run_agent(settings, definition)).data)

    asyncio.run(check())
