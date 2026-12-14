"""Shared provider contract and compatibility diagnostics."""

from dataclasses import dataclass

from sinapsis_infra.core.constants import MANAGED_PLATFORM_HINT
from sinapsis_infra.core.errors import CompatibilityError
from sinapsis_infra.core.models import Capability


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """Resolved provider inputs, independent of installation mechanism."""

    capabilities: tuple[Capability, ...] = ()
    requirements: tuple[str, ...] = ()
    uv_options: tuple[str, ...] = ()
    system_packages: tuple[str, ...] = ()
    build_packages: tuple[str, ...] = ()
    cuda_toolkit: bool = False
    llama_source: bool = False


def incompatible(reason: str) -> CompatibilityError:
    """Attach the local-support boundary to a compatibility diagnostic."""
    return CompatibilityError(f"{reason} {MANAGED_PLATFORM_HINT}")
