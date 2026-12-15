"""Private subprocess entry point for operations that may import Sinapsis."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from sinapsis_mcp.models import Result
from sinapsis_mcp.providers import cloud, local_api
from sinapsis_mcp.validation import inspect_template, list_templates, run_definition, validate_definition


def dispatch(operation: str, arguments: dict[str, Any]) -> Result:
    """Run one explicitly allowlisted operation in the project interpreter.

    Args:
        operation: Internal operation identifier selected by the server.
        arguments: Validated tool arguments.

    Returns:
        Structured operation result.
    """
    match operation:
        case "list_templates":
            return list_templates()
        case "inspect_template":
            return inspect_template(**arguments)
        case "run_local_agent":
            return run_definition(**arguments)
        case "validate_agent":
            return validate_definition(**arguments)
        case _:
            operations = {
                "search_registry": cloud.search_registry,
                "search_registry_filters": cloud.search_registry_filters,
                "get_registry_template": cloud.get_registry_template,
                "list_registry_packages": cloud.list_registry_packages,
                "run_cloud_agent": cloud.submit_agent,
                "get_cloud_job_status": cloud.get_job_status,
                "get_cloud_job_result": cloud.get_job_result,
                "cancel_cloud_job": cloud.cancel_job,
                "validate_api_agent": local_api.validate_agent,
                "run_api_agent": local_api.submit_agent,
                "get_api_job_status": local_api.get_job_status,
                "get_api_job_result": local_api.get_job_result,
                "cancel_api_job": local_api.cancel_job,
            }
            if operation not in operations:
                raise ValueError("Unknown internal operation.")
            return asyncio.run(operations[operation](**arguments))


def main() -> None:
    """Read a private request file and write a structured result, not protocol stdout."""
    request_path, response_path = map(Path, sys.argv[1:])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    try:
        response = dispatch(request["operation"], request["arguments"])
    except Exception as error:  # noqa: BLE001 - process boundary; do not leak credentials or inputs
        from sinapsis.logging import sinapsis_logger

        sinapsis_logger.error("MCP worker operation failed: {}", type(error).__name__)
        # SDK adapters expose only sanitized messages; arbitrary runtime exceptions may include secrets.
        response_path.write_text(json.dumps({"error": type(error).__name__}), encoding="utf-8")
    else:
        response_path.write_text(json.dumps({"result": response.model_dump(mode="json")}), encoding="utf-8")


if __name__ == "__main__":
    main()
