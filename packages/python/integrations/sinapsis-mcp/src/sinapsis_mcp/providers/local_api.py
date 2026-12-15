"""Local API operations via the existing SDK; never select a Cloud profile implicitly."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from sinapsis_mcp.models import AgentDefinition, Identifier, Result, result
from sinapsis_mcp.providers.summaries import container_summary

if TYPE_CHECKING:
    from sinapsis_sdk.local_api.client import SinapsisAPIClient


@asynccontextmanager
async def api_client() -> AsyncGenerator[SinapsisAPIClient]:
    """Use the SDK's configured local endpoint and access token."""
    from sinapsis_sdk.common.base_config import BaseAPIConfig
    from sinapsis_sdk.local_api.client import SinapsisAPIClient

    client = SinapsisAPIClient(config=BaseAPIConfig())
    async with client:
        yield client


async def validate_agent(definition: AgentDefinition) -> Result:
    """Validate on the Local API runtime rather than the client's interpreter."""
    async with api_client() as client:
        return result("local-api-validator", await client.agents.validate(json.dumps(definition)))


async def submit_agent(definition: AgentDefinition) -> Result:
    """Validate and submit an Agent to the explicitly configured Local API."""
    async with api_client() as client:
        schema = await client.agents.validate(json.dumps(definition))
        return result("local-api-job", await client.jobs.submit(schema))


async def get_job_status(job_id: Identifier) -> Result:
    """Retrieve the current Local API job state."""
    async with api_client() as client:
        return result("local-api-job", await client.jobs.get_status(job_id))


async def get_job_result(job_id: Identifier) -> Result:
    """Summarize retained events without serializing arbitrary binary packets."""
    async with api_client() as client:
        events = await client.jobs.get_result(job_id)
    return result(
        "local-api-job-summary",
        {
            "total_events": len(events),
            "events": [
                {
                    "metadata": event.metadata,
                    "agent_id": event.envelope.agent_id,
                    "agent_status": event.envelope.agent_status,
                    "event_type": event.envelope.event_type,
                    "errors": event.envelope.errors,
                    "output": container_summary(event.envelope.data),
                }
                for event in events[-20:]
            ],
            "truncated": len(events) > 20,
        },
    )


async def cancel_job(job_id: Identifier) -> Result:
    """Request cancellation of a Local API job."""
    async with api_client() as client:
        return result("local-api-job", await client.jobs.cancel(job_id))
