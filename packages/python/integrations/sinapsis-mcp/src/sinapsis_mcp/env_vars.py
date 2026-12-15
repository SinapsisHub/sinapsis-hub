"""Environment defaults for the optional HTTP transport."""

from pydantic import BaseModel
from sinapsis.env_vars import EnvVarEntry

from sinapsis_mcp.settings import DEFAULTS, Settings, split_allowlist


class MCPEnvVars(BaseModel):
    """Declare HTTP configuration through the shared Sinapsis environment interface."""

    host: EnvVarEntry = EnvVarEntry(
        var_name="SINAPSIS_MCP_HOST", default_value=DEFAULTS.host, description="HTTP bind IP.", return_type=str
    )
    port: EnvVarEntry = EnvVarEntry(
        var_name="SINAPSIS_MCP_PORT", default_value=DEFAULTS.port, description="HTTP port.", return_type=int
    )
    path: EnvVarEntry = EnvVarEntry(
        var_name="SINAPSIS_MCP_PATH", default_value=DEFAULTS.path, description="Exact MCP route.", return_type=str
    )
    allowed_hosts: EnvVarEntry = EnvVarEntry(
        var_name="SINAPSIS_MCP_ALLOWED_HOSTS",
        default_value=None,
        description="Comma-separated exact HTTP Host values.",
        return_type=str,
        required=False,
    )
    allowed_origins: EnvVarEntry = EnvVarEntry(
        var_name="SINAPSIS_MCP_ALLOWED_ORIGINS",
        default_value=None,
        description="Comma-separated exact browser origins.",
        return_type=str,
        required=False,
    )
    concurrency: EnvVarEntry = EnvVarEntry(
        var_name="SINAPSIS_MCP_CONCURRENCY",
        default_value=DEFAULTS.concurrency,
        description="Maximum concurrent ASGI connections or tasks.",
        return_type=int,
    )
    shutdown_timeout: EnvVarEntry = EnvVarEntry(
        var_name="SINAPSIS_MCP_SHUTDOWN_TIMEOUT",
        default_value=DEFAULTS.shutdown_timeout,
        description="Graceful shutdown deadline in seconds.",
        return_type=int,
    )


def load_http_settings(overrides: dict[str, object]) -> Settings:
    """Load declared HTTP defaults, with explicit CLI values taking precedence.

    Args:
        overrides: Explicitly provided command-line options.

    Returns:
        One validated server configuration.
    """
    entries = MCPEnvVars()
    environment_entries = {
        "host": entries.host,
        "port": entries.port,
        "path": entries.path,
        "allowed_hosts": entries.allowed_hosts,
        "allowed_origins": entries.allowed_origins,
        "concurrency": entries.concurrency,
        "shutdown_timeout": entries.shutdown_timeout,
    }
    values = dict(overrides)
    for name, entry in environment_entries.items():
        if name not in values:
            value = entry.value
            values[name] = split_allowlist(str(value or "")) if name in {"allowed_hosts", "allowed_origins"} else value
    return Settings.model_validate(values)
