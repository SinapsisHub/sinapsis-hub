"""Explicitly enabled execution tools; no profile-dependent dispatch."""

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from sinapsis_mcp.models import AgentDefinition, JobIdentifier, Result
from sinapsis_mcp.providers import local
from sinapsis_mcp.settings import Settings


def register_execution(server: MCPServer, settings: Settings) -> None:
    """Register job inspection and, when enabled, mutating execution operations."""
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=True)
    mutation = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=True)
    if settings.cloud:

        @server.tool(annotations=read_only)
        async def get_cloud_job_status(job_id: JobIdentifier) -> Result:
            """Retrieve current Cloud job state and error information."""
            return await local.invoke_worker(settings, "get_cloud_job_status", job_id=job_id)

        @server.tool(annotations=read_only)
        async def get_cloud_job_result(job_id: JobIdentifier) -> Result:
            """Get bounded Cloud output summaries; use SDK/CLI for full binary artifacts."""
            return await local.invoke_worker(settings, "get_cloud_job_result", job_id=job_id)

        if settings.execution:

            @server.tool(annotations=mutation)
            async def run_cloud_agent(definition: AgentDefinition) -> Result:
                """Submit a potentially billable Cloud job after explicit user approval."""
                return await local.invoke_worker(settings, "run_cloud_agent", definition=definition)

            @server.tool(annotations=mutation)
            async def cancel_cloud_job(job_id: JobIdentifier) -> Result:
                """Cancel an authorized Cloud job after explicit user approval."""
                return await local.invoke_worker(settings, "cancel_cloud_job", job_id=job_id)

    if settings.local_api:

        @server.tool(annotations=read_only)
        async def get_api_job_status(job_id: JobIdentifier) -> Result:
            """Retrieve the configured Local API job status."""
            return await local.invoke_worker(settings, "get_api_job_status", job_id=job_id)

        @server.tool(annotations=read_only)
        async def get_api_job_result(job_id: JobIdentifier) -> Result:
            """Retrieve bounded summaries of retained Local API events."""
            return await local.invoke_worker(settings, "get_api_job_result", job_id=job_id)

        if settings.execution:

            @server.tool(annotations=mutation)
            async def run_api_agent(definition: AgentDefinition) -> Result:
                """Validate and submit to the configured Local API after user approval."""
                return await local.invoke_worker(settings, "run_api_agent", definition=definition)

            @server.tool(annotations=mutation)
            async def cancel_api_job(job_id: JobIdentifier) -> Result:
                """Cancel a Local API job after user approval."""
                return await local.invoke_worker(settings, "cancel_api_job", job_id=job_id)

    if settings.local and settings.execution:

        @server.tool(annotations=mutation)
        async def run_local_agent(definition: AgentDefinition) -> Result:
            """Execute directly in the project interpreter; may read/write files or call services."""
            return await local.run_agent(settings, definition)
