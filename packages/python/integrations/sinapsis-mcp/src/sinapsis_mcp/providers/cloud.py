"""Authenticated operations through documented Sinapsis SDK resources."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

from sinapsis_mcp.models import AgentDefinition, Identifier, Offset, PageSize, Query, Result, result
from sinapsis_mcp.providers.summaries import container_summary

if TYPE_CHECKING:
    from sinapsis_sdk.cloud_api.client import CloudSinapsisAPIClient


@asynccontextmanager
async def cloud_client() -> AsyncGenerator[CloudSinapsisAPIClient]:
    """Use the SDK's configured identity for this trusted stdio process."""
    from sinapsis_sdk.cloud_api.client import CloudSinapsisAPIClient

    client = CloudSinapsisAPIClient()
    async with client:
        yield client


async def search_registry(
    query: Query,
    limit: PageSize = 10,
    offset: Offset = 0,
    category: Identifier | None = None,
    package: Identifier | None = None,
    tag: Identifier | None = None,
) -> Result:
    """Search Templates accessible to the configured Cloud identity."""
    async with cloud_client() as client:
        return result(
            "cloud-registry",
            await client.templates.search(
                query, limit=limit, offset=offset, category=category, package=package, tag=tag
            ),
        )


async def search_registry_filters(filters: AgentDefinition, limit: PageSize = 10, offset: Offset = 0) -> Result:
    """Forward the management API's typed filters without changing their meaning."""
    async with cloud_client() as client:
        return result("cloud-registry", await client.templates.search_registry(filters, limit=limit, offset=offset))


async def list_registry_packages(limit: PageSize = 20, offset: Offset = 0) -> Result:
    """List packages visible to the configured account."""
    async with cloud_client() as client:
        return result("cloud-registry", await client.templates.packages(limit=limit, offset=offset))


async def get_registry_template(template_id: Identifier) -> Result:
    """Retrieve a Cloud registry Template by identifier."""
    async with cloud_client() as client:
        return result("cloud-registry", await client.templates.get(template_id))


async def submit_agent(definition: AgentDefinition) -> Result:
    """Submit a Cloud Agent without altering its definition."""
    async with cloud_client() as client:
        return result("cloud-job", await client.jobs.submit(definition))


async def get_job_status(job_id: Identifier) -> Result:
    """Retrieve the SDK's Cloud job state."""
    async with cloud_client() as client:
        return result("cloud-job", await client.jobs.get_status(job_id))


async def get_job_result(job_id: Identifier) -> Result:
    """Summarize current or recent archived Cloud output using actual SSE messages."""
    from sinapsis_sdk.common.exceptions import APIError, NotFoundError

    async with cloud_client() as client:
        try:
            messages = [await client.jobs.get_result(job_id)]
            source = "live"
        except (NotFoundError, APIError) as error:
            if isinstance(error, APIError) and error.status_code not in (404, 410):
                raise
            messages = await client.jobs.archived_recent_results(job_id)
            source = "archive"
    # SDK 1.1 annotates this as JobResult but the deserializer returns SSE messages.
    # The existing CLI uses the same decoded fields. Keep that mismatch at this boundary.
    return result("cloud-job-summary", {"origin": source, "messages": [summarize_message(m) for m in messages]})


def summarize_message(decoded: object) -> dict[str, object]:
    """Project the existing decoded SSE message without serializing binary packet data."""
    message = cast(Any, decoded)
    return {
        "agent_id": message.agent_id,
        "agent_status": message.agent_status,
        "agent_error": message.agent_error,
        "timestamp": message.timestamp,
        "templates": [
            {
                "template_name": entry.template_name,
                "status": entry.status,
                "error": entry.error,
                "output": container_summary(entry.output),
            }
            for entry in message.template_data[:20]
        ],
        "templates_truncated": len(message.template_data) > 20,
    }


async def cancel_job(job_id: Identifier) -> Result:
    """Request cancellation using the configured Cloud permissions."""
    async with cloud_client() as client:
        return result("cloud-job", await client.jobs.cancel(job_id))
