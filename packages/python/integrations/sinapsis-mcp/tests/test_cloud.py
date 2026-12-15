"""Unit tests for source-audited SDK adapter calls using recording fakes."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sinapsis_mcp.providers import cloud, local_api


def test_sdk_adapter_preserves_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forward filters, definitions and pagination to the public SDK methods."""
    templates = SimpleNamespace(
        search=AsyncMock(return_value={"items": []}),
        get=AsyncMock(return_value={"id": "t"}),
        search_registry=AsyncMock(return_value={"items": []}),
        packages=AsyncMock(return_value={"items": []}),
    )
    jobs = SimpleNamespace(
        submit=AsyncMock(return_value={"job_id": "j"}),
        get_status=AsyncMock(return_value={"state": "test"}),
        cancel=AsyncMock(return_value={"job_id": "j"}),
    )

    monkeypatch.setattr(cloud, "cloud_client", lambda: nullcontext(SimpleNamespace(templates=templates, jobs=jobs)))
    definition = {"agent": {"name": "test"}, "templates": []}
    filters = {"test_filter": True}  # Opaque test payload, not a claimed upstream filter name.

    async def check() -> None:
        assert (await cloud.search_registry("ocr", 5, 2, package="test")).data == {"items": []}
        assert (await cloud.get_registry_template("t")).data == {"id": "t"}
        await cloud.search_registry_filters(filters, 3, 1)
        await cloud.list_registry_packages(4, 2)
        assert (await cloud.submit_agent(definition)).data == {"job_id": "j"}
        await cloud.get_job_status("j")
        await cloud.cancel_job("j")

    asyncio.run(check())
    templates.search.assert_awaited_once_with("ocr", limit=5, offset=2, category=None, package="test", tag=None)
    templates.search_registry.assert_awaited_once_with(filters, limit=3, offset=1)
    templates.packages.assert_awaited_once_with(limit=4, offset=2)
    templates.get.assert_awaited_once_with("t")
    jobs.submit.assert_awaited_once_with(definition)
    jobs.get_status.assert_awaited_once_with("j")
    jobs.cancel.assert_awaited_once_with("j")


def test_local_api_validates_before_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the Local API's canonical validation before submitting its typed schema."""
    import json

    definition = {"agent": {"name": "test"}, "templates": []}
    schema = {"validated": True}
    agents = SimpleNamespace(validate=AsyncMock(return_value=schema))
    jobs = SimpleNamespace(submit=AsyncMock(return_value={"job_id": "j"}))

    monkeypatch.setattr(local_api, "api_client", lambda: nullcontext(SimpleNamespace(agents=agents, jobs=jobs)))
    assert asyncio.run(local_api.submit_agent(definition)).data == {"job_id": "j"}
    agents.validate.assert_awaited_once_with(json.dumps(definition))
    jobs.submit.assert_awaited_once_with(schema)
