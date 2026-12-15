"""Target-environment inspection and isolated native operations."""

import asyncio
import json
import os
import signal
import sys
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from sinapsis_mcp.models import AgentDefinition, Result, result
from sinapsis_mcp.settings import DEFAULTS, Settings

_CLOUD_LOCK = asyncio.Lock()


def installed_packages() -> Result:
    """Report installed Sinapsis distributions in this interpreter."""
    packages = sorted(
        (name, distribution.version)
        for distribution in metadata.distributions()
        if (name := distribution.metadata.get("Name"))
        and (name.lower().replace("_", "-") == "sinapsis" or name.lower().replace("_", "-").startswith("sinapsis-"))
    )
    return result(
        "local-environment", {"python": sys.version, "executable": sys.executable, "packages": dict(packages)}
    )


async def _terminate(process: asyncio.subprocess.Process) -> None:
    """Terminate the child process group on POSIX and reap the process."""
    if process.returncode is None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
    await process.wait()


async def run_command(settings: Settings, *arguments: str) -> Result:
    """Run a fixed command with captured output, a deadline and no shell.

    Args:
        settings: Trusted local process configuration.
        arguments: Fixed executable and argument vector supplied by the adapter.

    Returns:
        Exit code and bounded output from the child process.
    """
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        process = await asyncio.create_subprocess_exec(
            *arguments,
            cwd=settings.project_dir.resolve(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=os.name == "posix",
        )
        try:
            await asyncio.wait_for(process.wait(), timeout=settings.local_timeout)
        except TimeoutError:
            await _terminate(process)
            raise ValueError("Local command exceeded the configured time limit.") from None
        except asyncio.CancelledError:
            await _terminate(process)
            raise
        limit = DEFAULTS.max_response_bytes // 16
        stdout.seek(0)
        stderr.seek(0)
        output = stdout.read(limit + 1)
        errors = stderr.read(limit + 1)
    return result(
        "local-command",
        {
            "returncode": process.returncode,
            "stdout": output[:limit].decode(errors="replace"),
            "stderr": errors[:limit].decode(errors="replace"),
            "truncated": len(output) > limit or len(errors) > limit,
        },
    )


async def invoke_worker(settings: Settings, operation: str, **arguments: object) -> Result:
    """Invoke a fixed native operation without importing Sinapsis in the MCP process."""
    with TemporaryDirectory(prefix="sinapsis-mcp-") as directory:
        input_path = Path(directory) / "request.json"
        output_path = Path(directory) / "response.json"
        payload = json.dumps({"operation": operation, "arguments": arguments})
        if len(payload.encode("utf-8")) > DEFAULTS.max_response_bytes:
            raise ValueError("Request exceeds the MCP size limit.")
        input_path.write_text(payload, encoding="utf-8")
        command = (sys.executable, "-m", "sinapsis_mcp.worker", str(input_path), str(output_path))
        # A rotating SDK session is shared by workers in this process. Avoid concurrent refreshes.
        if operation in {
            "search_registry",
            "search_registry_filters",
            "get_registry_template",
            "list_registry_packages",
            "run_cloud_agent",
            "get_cloud_job_status",
            "get_cloud_job_result",
            "cancel_cloud_job",
        }:
            async with _CLOUD_LOCK:
                await run_command(settings, *command)
        else:
            await run_command(settings, *command)
        if not output_path.is_file():
            # Do not return SDK tracebacks or raw logs that can contain credentials.
            raise ValueError(
                "Worker failed before producing a result; check installed dependencies and project environment."
            )
        if output_path.stat().st_size > DEFAULTS.max_response_bytes * 2:
            raise ValueError("Worker response exceeds the MCP size limit.")
        response = json.loads(output_path.read_text(encoding="utf-8"))
        if "error" in response:
            raise ValueError(f"Sinapsis operation failed ({response['error']}); check the backend and permissions.")
        return Result.model_validate(response["result"])


async def list_templates(settings: Settings) -> Result:
    """List discoverable Template names using the target interpreter."""
    return await invoke_worker(settings, "list_templates")


async def inspect_template(settings: Settings, class_name: str) -> Result:
    """Inspect a local Template, including schema and example configuration."""
    return await invoke_worker(settings, "inspect_template", class_name=class_name)


async def validate_agent(settings: Settings, definition: AgentDefinition) -> Result:
    """Validate in an isolated child so Template stdout cannot corrupt MCP."""
    return await invoke_worker(settings, "validate_agent", definition=definition)


async def run_agent(settings: Settings, definition: AgentDefinition) -> Result:
    """Execute an Agent directly in the project interpreter."""
    return await invoke_worker(settings, "run_local_agent", definition=definition)
