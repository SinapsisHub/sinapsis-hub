"""Readiness and SDK execution shared across runtime backends."""

import http.client
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel
from sinapsis_contracts.common.constants import ApiConstants
from sinapsis_contracts.common.paths import API_HEALTH_PATHS
from sinapsis_contracts.local_api.diagnostics import REGISTRATION_FAILURE_PREFIX, RegistrationFailure
from sinapsis_contracts.local_api.env_vars import LOCAL_RUNTIME
from sinapsis_contracts.local_api.models import AgentResponse, AgentStatus, HealthResponse

from sinapsis_infra.core.errors import InfraError
from sinapsis_infra.core.models import Acceleration
from sinapsis_infra.launch.config import LAUNCH, RuntimeSettings
from sinapsis_infra.projects.examples import Service

Poll = Callable[[], int | None]
Model = TypeVar("Model", bound=BaseModel)


def origin(port: int) -> str:
    """HTTP origin for a loopback-bound runtime."""
    return f"http://{LOCAL_RUNTIME.host}:{port}"


def check_running(active: dict[str, Poll]) -> None:
    """Fail promptly if any owned process exits during startup or supervision."""
    for name, poll in active.items():
        if (status := poll()) is not None:
            raise InfraError(f"{name} stopped unexpectedly (exit {status})")


def wait_record(path: Path, model: type[Model], active: dict[str, Poll], timeout: float) -> Model:
    """Wait for an atomic socket-bind handshake from an owned process."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        check_running(active)
        if path.is_file():
            return model.model_validate_json(path.read_text(encoding="utf-8"))
        time.sleep(LAUNCH.poll_interval)
    raise InfraError(f"Timed out waiting for {path.name}")


def health(api_url: str, token: str) -> HealthResponse | None:
    """Bound, authenticated probe with no proxies, redirects or raw response logging."""
    address = urlsplit(api_url)
    if address.scheme != "http" or address.hostname != LOCAL_RUNTIME.host or not address.port:
        raise InfraError("Unexpected local API endpoint")
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=LAUNCH.probe_timeout)
    try:
        connection.request("GET", API_HEALTH_PATHS.base, headers={ApiConstants.headers.local_token: token})
        response = connection.getresponse()
        if response.status in (401, 403):
            raise InfraError("Local API authentication failed; refusing to attach to another runtime")
        if response.status != 200:
            return None
        result = HealthResponse.model_validate_json(response.read(65536))
        return result if result.status == "ready" else None
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        connection.close()


def wait_health(api_url: str, token: str, active: dict[str, Poll], timeout: float) -> HealthResponse:
    """Wait until the authenticated API can reach its own router."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        check_running(active)
        if result := health(api_url, token):
            return result
        time.sleep(LAUNCH.poll_interval)
    raise InfraError("Timed out waiting for the local API and router")


def server_command(
    service: Service, acceleration: Acceleration, port: int, settings: RuntimeSettings
) -> tuple[str, ...]:
    """Use provider-managed llama-server with validated catalog inputs."""
    if service.name != LAUNCH.llama_server or not service.model or not service.alias:
        raise InfraError("Launch supports a llama-server with a model and alias")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+(:[\w.-]+)?", service.model) or not re.fullmatch(r"[\w.-]+", service.alias):
        raise InfraError("Invalid model reference or alias")
    args = (
        LAUNCH.llama_server,
        "-hf",
        service.model,
        "--alias",
        service.alias,
        "--host",
        LOCAL_RUNTIME.host,
        "--port",
        str(port),
        "-c",
        str(settings.model_context),
    )
    return (
        (*args, "-ngl", str(settings.gpu_layers))
        if acceleration != Acceleration.CPU
        else (*args, "--device", "none", "-ngl", "0")
    )


def registration_command(stream_id: str, timeout: float) -> tuple[str, ...]:
    """Execute an installed SDK module, not copied or interpolated Python code."""
    return (
        "python",
        "-m",
        LAUNCH.registration_module,
        LAUNCH.registration_file,
        "--stream-id",
        stream_id,
        "--timeout",
        str(timeout),
    )


def registration_result(status: int, stdout: bytes, stderr: bytes) -> AgentResponse:
    """Parse only the intentional result or allowlisted diagnostic content."""
    if status:
        detail = ""
        for line in reversed(stderr.decode(errors="replace").splitlines()):
            if REGISTRATION_FAILURE_PREFIX in line:
                value = line.split(REGISTRATION_FAILURE_PREFIX, 1)[1]
                try:
                    detail = f" | {RegistrationFailure.model_validate_json(value).summary()}"
                    break
                except ValueError:
                    pass
                # Compatibility with previously published SDK versions.
                if re.fullmatch(r"[A-Za-z0-9_. /:<>|\-]{1,768}", value):
                    detail = f" | {value}"
                    break
        raise InfraError(f"Agent registration exited with code {status}{detail}")
    for line in reversed(stdout.decode(errors="replace").splitlines()):
        try:
            result = AgentResponse.model_validate_json(line)
        except ValueError:
            continue
        if result.status == AgentStatus.RUNNING and result.stream_id:
            return result
    raise InfraError("SDK did not return a running agent registration result")
