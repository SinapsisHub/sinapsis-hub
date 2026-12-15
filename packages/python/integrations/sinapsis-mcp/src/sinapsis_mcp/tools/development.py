"""Register development tools for a trusted local Python environment."""

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from sinapsis_mcp.models import AgentDefinition, Identifier, Result
from sinapsis_mcp.providers import examples, local
from sinapsis_mcp.settings import Settings


def register_development(server: MCPServer, settings: Settings) -> None:
    """Expose development operations only for the opted-in project interpreter."""
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
    # Importing user Templates may run arbitrary Python. Do not label those tools read-only.
    imports_code = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)
    if settings.local:
        server.tool(name="get_runtime_environment", annotations=read_only)(local.installed_packages)

        @server.tool(annotations=read_only)
        def list_installed_examples(package: Identifier) -> Result:
            """List packaged example YAML files in an installed distribution."""
            return examples.list_examples(package)

        @server.tool(annotations=read_only)
        def get_installed_example(package: Identifier, example: Identifier) -> Result:
            """Read a recorded example YAML returned by list_installed_examples."""
            return examples.get_example(package, example)

        @server.tool(annotations=imports_code)
        async def list_installed_templates() -> Result:
            """List locally discoverable Template names; may import installed Python code."""
            return await local.list_templates(settings)

        @server.tool(annotations=imports_code)
        async def inspect_local_template(class_name: Identifier) -> Result:
            """Retrieve a local Template configuration example; may import installed Python code."""
            return await local.inspect_template(settings, class_name)

        @server.tool(annotations=imports_code)
        async def validate_agent(definition: AgentDefinition) -> Result:
            """Validate a definition with the installed canonical builder, not a duplicate schema."""
            return await local.validate_agent(settings, definition)

    if settings.local_api:

        @server.tool(annotations=imports_code)
        async def validate_api_agent(definition: AgentDefinition) -> Result:
            """Validate using the configured Local API runtime, not the MCP interpreter."""
            return await local.invoke_worker(settings, "validate_api_agent", definition=definition)
