"""Register read-only catalogue and documentation tools."""

import httpx
from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from sinapsis_mcp.models import AgentDefinition, Identifier, Offset, PageSize, Query, Result
from sinapsis_mcp.providers import local
from sinapsis_mcp.providers.documentation import DocumentationProvider, path_segment
from sinapsis_mcp.settings import DEFAULTS, Settings


def register_discovery(server: MCPServer, settings: Settings) -> None:
    """Register public discovery and optional configured-account tools.

    Args:
        server: MCP server receiving the tools.
        settings: Server configuration controlling authenticated access.
    """
    annotations = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=True)

    @server.tool(annotations=annotations)
    async def search_templates(
        query: Query | None = None,
        package: Identifier | None = None,
        category: Identifier | None = None,
        tag: Identifier | None = None,
        release: Identifier = DEFAULTS.release,
        limit: PageSize = 10,
        offset: Offset = 0,
    ) -> Result:
        """Search public Templates before installing packages; returns catalogue metadata and pagination."""
        async with public_client() as client:
            return await DocumentationProvider(client).search_templates(
                release, query, package, category, tag, limit, offset
            )

    @server.tool(annotations=annotations)
    async def get_template(template_id: Identifier, release: Identifier = DEFAULTS.release) -> Result:
        """Get a public Template document, including the attributes exposed by the catalogue."""
        async with public_client() as client:
            return await DocumentationProvider(client).get_template(release, template_id)

    @server.tool(annotations=annotations)
    async def list_packages(release: Identifier = DEFAULTS.release, limit: PageSize = 20, offset: Offset = 0) -> Result:
        """List packages with publicly visible Templates; use offsets to retrieve more pages."""
        async with public_client() as client:
            return await DocumentationProvider(client).list_packages(release, limit, offset)

    @server.tool(annotations=annotations)
    async def search_documentation(
        query: Query, release: Identifier = DEFAULTS.release, limit: PageSize = 10, offset: Offset = 0
    ) -> Result:
        """Search public Sinapsis articles and Templates for a technical question."""
        async with public_client() as client:
            return await DocumentationProvider(client).search_documentation(release, query, limit, offset)

    @server.tool(annotations=annotations)
    async def get_documentation(slug: Identifier, release: Identifier = DEFAULTS.release) -> Result:
        """Get the Markdown article at a slug returned by documentation search."""
        async with public_client() as client:
            return await DocumentationProvider(client).get_documentation(release, slug)

    if settings.cloud:

        @server.tool(annotations=annotations)
        async def search_registry(
            query: Query,
            limit: PageSize = 10,
            offset: Offset = 0,
            category: Identifier | None = None,
            package: Identifier | None = None,
            tag: Identifier | None = None,
        ) -> Result:
            """Search the authenticated catalogue, including entitled private Templates."""
            return await local.invoke_worker(
                settings,
                "search_registry",
                query=query,
                limit=limit,
                offset=offset,
                category=category,
                package=package,
                tag=tag,
            )

        @server.tool(annotations=annotations)
        async def search_registry_filters(filters: AgentDefinition, limit: PageSize = 10, offset: Offset = 0) -> Result:
            """Apply the exact management templates/search API filters; consult the REST reference for its schema."""
            return await local.invoke_worker(
                settings, "search_registry_filters", filters=filters, limit=limit, offset=offset
            )

        @server.tool(annotations=annotations)
        async def get_registry_template(template_id: Identifier) -> Result:
            """Get the authorized catalogue record by ID returned by registry search."""
            for segment in template_id.split("/"):
                path_segment(segment)
            return await local.invoke_worker(settings, "get_registry_template", template_id=template_id)

        @server.tool(annotations=annotations)
        async def list_registry_packages(limit: PageSize = 20, offset: Offset = 0) -> Result:
            """List packages visible to the configured Cloud account."""
            return await local.invoke_worker(settings, "list_registry_packages", limit=limit, offset=offset)


def public_client() -> httpx.AsyncClient:
    """Construct a credential-free HTTP client limited to the public API."""
    return httpx.AsyncClient(
        base_url=DEFAULTS.api_url, timeout=DEFAULTS.timeout, follow_redirects=False, trust_env=False
    )
