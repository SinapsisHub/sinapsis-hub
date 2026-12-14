"""Configurable infrastructure package registries."""

from dataclasses import dataclass, field

from sinapsis.env_vars import EnvVarEntry


@dataclass(frozen=True, slots=True)
class RegistryDefaults:
    """Canonical public and restricted service URLs."""

    dependencies: str = "https://pypi.sinapsis.tech/simple/"
    community: str = "https://community.pypi.sinapsis.tech/simple/"
    internal: str = "https://internal.pypi.sinapsis.tech/simple/"
    private: str = "https://private.pypi.sinapsis.tech/"


REGISTRY_DEFAULTS = RegistryDefaults()


@dataclass(frozen=True, slots=True)
class RegistryEnvVars:
    """Deployment settings for the Sinapsis package registries."""

    dependencies: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_DEPENDENCIES_INDEX",
            default_value=REGISTRY_DEFAULTS.dependencies,
            return_type=str,
            description="Curated patched dependency registry.",
        )
    )
    community: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_COMMUNITY_INDEX",
            default_value=REGISTRY_DEFAULTS.community,
            return_type=str,
            description="Public and restricted community registry.",
        )
    )
    internal: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_INTERNAL_INDEX",
            default_value=REGISTRY_DEFAULTS.internal,
            return_type=str,
            description="Restricted internal registry.",
        )
    )
    private: EnvVarEntry = field(
        default_factory=lambda: EnvVarEntry(
            var_name="SINAPSIS_INFRA_PRIVATE_INDEX",
            default_value=REGISTRY_DEFAULTS.private,
            return_type=str,
            description="Restricted legacy registry.",
        )
    )


REGISTRY_ENV = RegistryEnvVars()
