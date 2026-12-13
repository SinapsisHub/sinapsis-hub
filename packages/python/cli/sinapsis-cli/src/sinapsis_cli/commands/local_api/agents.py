"""Local runtime health and agent lifecycle commands."""

import asyncio
from pathlib import Path

import typer

from sinapsis_cli.execution import ExecutionContext, create_local_api_client


def register(app: typer.Typer, execution: ExecutionContext) -> None:
    """Bind these commands only to a local API profile."""
    agents = typer.Typer(no_args_is_help=True, help="Manage local agent processes.")
    app.add_typer(agents, name="agents")

    @app.command()
    def health() -> None:
        """Check API and router connectivity."""
        asyncio.run(check_health(execution))

    @agents.command()
    def start(config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True)) -> None:
        """Start a worker from YAML without submitting a job."""
        asyncio.run(start_agent(execution, config))

    @agents.command("list")
    def list_agents() -> None:
        """List registered agents."""
        asyncio.run(list_registered_agents(execution))

    @agents.command()
    def inspect(agent_id: str) -> None:
        """Inspect agent status without exposing its configuration."""
        asyncio.run(inspect_agent(execution, agent_id))

    @agents.command()
    def stop(agent_id: str) -> None:
        """Stop a registered worker."""
        asyncio.run(stop_agent(execution, agent_id))


async def check_health(execution: ExecutionContext) -> None:
    """Report the runtime health response."""
    async with create_local_api_client(execution) as client:
        result = await client.health()
    typer.echo(result.model_dump_json(indent=2))


async def start_agent(execution: ExecutionContext, config: Path) -> None:
    """Validate YAML on the runtime and start the resulting agent definition."""
    async with create_local_api_client(execution) as client:
        definition = await client.agents.validate(config.read_text(encoding="utf-8"))
        result = await client.agents.start(definition)
    typer.echo(result.model_dump_json(indent=2))


async def list_registered_agents(execution: ExecutionContext) -> None:
    """Report the registered agent IDs."""
    async with create_local_api_client(execution) as client:
        result = await client.agents.list()
    typer.echo(result.model_dump_json(indent=2))


async def inspect_agent(execution: ExecutionContext, agent_id: str) -> None:
    """Report agent status, excluding definitions that may contain secrets."""
    async with create_local_api_client(execution) as client:
        result = await client.agents.inspect(agent_id)
    typer.echo(result.model_dump_json(exclude={"definition"}, indent=2))


async def stop_agent(execution: ExecutionContext, agent_id: str) -> None:
    """Stop exactly the requested agent."""
    async with create_local_api_client(execution) as client:
        result = await client.agents.stop(agent_id)
    typer.echo(result.model_dump_json(indent=2))
