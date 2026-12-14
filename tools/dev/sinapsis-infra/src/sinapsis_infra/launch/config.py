"""Validated deployment settings, separate from provisioning identity."""

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sinapsis.env_vars import EnvVarEntry
from sinapsis_contracts.local_api.env_vars import (
    LOCAL_AGENT_START_TIMEOUT_SECONDS,
    LOCAL_ALLOWED_HOSTS,
    LOCAL_ALLOWED_ORIGINS,
    LOCAL_HOST_PORT,
    LOCAL_ROUTER_AGENT_ENDPOINT,
    LOCAL_ROUTER_API_ENDPOINT,
    LOCAL_ROUTER_STREAM_ENDPOINT,
    LOCAL_RUNTIME,
)

from sinapsis_infra.core.errors import InfraError
from sinapsis_infra.core.models import Backend


@dataclass(frozen=True, slots=True)
class LaunchConstants:
    """Resource names and executable interfaces used by both backends."""

    router: str = "router"
    api: str = "api"
    llama_server: str = "llama-server"
    model_volume: str = "sinx-demo-models"
    container_project: str = "/app"
    container_staging: str = "/tmp/sinapsis-staging"
    container_cache: str = "/home/sinx/.cache"
    runtime_directory: str = "launches"
    project_directory: str = "project"
    registration_file: str = ".sinx-registration.json"
    ready_file: str = "runtime.json"
    token_file: str = "token"
    stop_file: str = "stop.json"
    container_prefix: str = "sinx"
    owner_label: str = "tech.sinapsis.infra.owner"
    runtime_label: str = "tech.sinapsis.infra.runtime"
    role_label: str = "tech.sinapsis.infra.role"
    router_ready: str = "router.json"
    api_ready: str = "api.json"
    router_module: str = "sinapsis_api.agent_router"
    api_module: str = "sinapsis_api.runtime"
    registration_module: str = "sinapsis_sdk.local_api.runtime"
    service_health_path: str = "/health"
    probe_timeout: float = 4.0
    poll_interval: float = 0.5
    token_bytes: int = 32


LAUNCH = LaunchConstants()
ROUTER_ENTRIES = (LOCAL_ROUTER_API_ENDPOINT, LOCAL_ROUTER_AGENT_ENDPOINT, LOCAL_ROUTER_STREAM_ENDPOINT)


@dataclass(frozen=True, slots=True)
class LaunchEnvVars:
    """Defaults specific to managed demo execution, not API server defaults."""

    ready_timeout: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_READY_TIMEOUT_SECONDS",
            default_value=90.0,
            return_type=float,
            description="Maximum time for local service socket and API readiness.",
        )
    )
    stop_timeout: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_STOP_TIMEOUT_SECONDS",
            default_value=120.0,
            return_type=float,
            description="Maximum time to wait for a managed runtime to finish stopping.",
        )
    )
    agent_timeout: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_AGENT_TIMEOUT_SECONDS",
            default_value=1800.0,
            return_type=float,
            description="Maximum startup time for a demo agent or model.",
        )
    )
    inference_port: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_INFERENCE_PORT",
            default_value=8080,
            return_type=int,
            description="Optional explicit llama-server port; native launch otherwise allocates a port.",
        )
    )
    model_context: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_MODEL_CONTEXT",
            default_value=4096,
            return_type=int,
            description="Context length for a managed llama-server.",
        )
    )
    gpu_layers: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_GPU_LAYERS",
            default_value=99,
            return_type=int,
            description="GPU offload layers for a managed accelerated llama-server.",
        )
    )
    studio_url: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_STUDIO_URL",
            default_value="https://studio.sinapsis.tech/studio",
            return_type=str,
            description="Optional browser client URL for connection instructions and allowed origin.",
        )
    )


# EnvVarEntry is already the canonical environment definition. Do not add a
# second parser for its names or values.
ENV = LaunchEnvVars()


def explicit(entry: EnvVarEntry, default: object) -> object:
    """Distinguish an explicitly requested bind from an automatic allocation."""
    return entry.value if entry.var_name in os.environ else default


def tcp_endpoint(port: int) -> str:
    """Construct a private IPv4 loopback router endpoint."""
    return f"tcp://{LOCAL_RUNTIME.host}:{port}"


class RuntimeSettings(BaseModel):
    """Non-secret deployment inputs; a different explicit setting is not reusable."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    api_port: int = Field(ge=0, le=65535)
    internal_api_port: int = Field(ge=1, le=65535)
    router_endpoints: tuple[str, str, str]
    inference_port: int = Field(ge=0, le=65535)
    model_context: int = Field(gt=0)
    gpu_layers: int = Field(ge=0)
    ready_timeout: float = Field(gt=0)
    agent_timeout: float = Field(gt=0)
    studio_url: str
    allowed_origins: str
    allowed_hosts: str

    @field_validator("router_endpoints")
    @classmethod
    def private_endpoints(cls, endpoints: tuple[str, str, str]) -> tuple[str, str, str]:
        """Managed router sockets must never be exposed beyond loopback."""
        ports = []
        for endpoint in endpoints:
            value = urlsplit(endpoint)
            if (
                value.scheme != "tcp"
                or value.hostname != LOCAL_RUNTIME.host
                or value.port is None
                or value.path
                or value.query
                or value.fragment
                or value.username
            ):
                raise ValueError("Router endpoints must be private loopback TCP addresses")
            if value.port:
                ports.append(value.port)
        if len(ports) != len(set(ports)):
            raise ValueError("Router ports must be distinct")
        return endpoints

    @field_validator("studio_url")
    @classmethod
    def trusted_client(cls, value: str) -> str:
        """Accept a configured HTTPS client or explicitly local HTTP client."""
        if not value:
            return value
        url = urlsplit(value)
        if (
            not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or (
                url.scheme != "https"
                and not (url.scheme == "http" and url.hostname in {LOCAL_RUNTIME.host, "localhost"})
            )
        ):
            raise ValueError("Browser client URL must be HTTPS or loopback HTTP, without credentials")
        return value

    @classmethod
    def from_env(cls, backend: Backend) -> "RuntimeSettings":
        """Use OS allocation on native hosts and isolated internal Docker defaults."""
        docker = backend == Backend.DOCKER
        try:
            result = cls(
                api_port=explicit(LOCAL_HOST_PORT, 0),
                internal_api_port=LOCAL_RUNTIME.port,
                router_endpoints=tuple(
                    str(explicit(entry, entry.value if docker else tcp_endpoint(0))) for entry in ROUTER_ENTRIES
                ),
                inference_port=explicit(ENV.inference_port, ENV.inference_port.value if docker else 0),
                model_context=ENV.model_context.value,
                gpu_layers=ENV.gpu_layers.value,
                ready_timeout=ENV.ready_timeout.value,
                agent_timeout=explicit(LOCAL_AGENT_START_TIMEOUT_SECONDS, ENV.agent_timeout.value),
                studio_url=ENV.studio_url.value,
                allowed_origins=LOCAL_ALLOWED_ORIGINS.value,
                allowed_hosts=LOCAL_ALLOWED_HOSTS.value,
            )
        except (ValueError, TypeError):
            raise InfraError(
                "Invalid local runtime environment configuration; check ports, origins and timeouts"
            ) from None
        if docker and (
            not result.inference_port or any(urlsplit(endpoint).port == 0 for endpoint in result.router_endpoints)
        ):
            raise InfraError("Docker internal service ports must be nonzero; host HTTP port may be automatic")
        router_ports = {urlsplit(endpoint).port for endpoint in result.router_endpoints} - {0}
        api_port = result.internal_api_port if docker else result.api_port
        if api_port and api_port in router_ports:
            raise InfraError("API and router ports must be distinct")
        return result

    def router_env(self, endpoints: tuple[str, str, str] | None = None) -> dict[str, str]:
        """Propagate the same bound endpoints to router and API."""
        return {
            entry.var_name: value
            for entry, value in zip(ROUTER_ENTRIES, endpoints or self.router_endpoints, strict=True)
        }

    @property
    def origins(self) -> str:
        """Combine explicit trusted origins with the configured browser client."""
        if not self.studio_url:
            return self.allowed_origins
        url = urlsplit(self.studio_url)
        return ",".join(
            dict.fromkeys(
                filter(None, (*map(str.strip, self.allowed_origins.split(",")), f"{url.scheme}://{url.netloc}"))
            )
        )
