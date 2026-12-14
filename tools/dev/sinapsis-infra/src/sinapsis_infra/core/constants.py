"""Shared domain and operational constants."""

import os
from pathlib import Path

SCHEMA_VERSION = 2
STATE_SCHEMA_VERSION = 3
MIN_PYTHON = (3, 13)
AUTO = "auto"
NVIDIA_SMI = "nvidia-smi"
NVCC = "nvcc"
DEFAULT_PYTHON = "3.13"
LEGACY_ROOT_NAME = ".sinx-infra"
SINAPSIS_CACHE_NAME = "sinapsis"
INFRA_CACHE_NAME = "infra"
UV = "uv"
DOCKER = "docker"
UV_IMAGE = "ghcr.io/astral-sh/uv:0.10.0"
PYTHON_IMAGE = "docker.io/library/python"
IMAGE_REPOSITORY = "sinapsis/base"
PROFILE_LABEL = "tech.sinapsis.infra.profile"
CONTAINER_ROOT = "/opt/sinx"
CONTAINER_VENV = f"{CONTAINER_ROOT}/venv"
MANIFEST_FILE = "infrastructure.json"
PROBE_TIMEOUT = 30
RESOLVE_TIMEOUT = 600
BUILD_TIMEOUT = 7200
MANAGED_PLATFORM_HINT = "Choose a supported local configuration or use the Sinapsis managed platform."

PYPI_INDEX = "https://pypi.org/simple"


def sinapsis_cache_root() -> Path:
    """Return the shared per-user cache, respecting an absolute XDG_CACHE_HOME."""
    configured = Path(os.environ.get("XDG_CACHE_HOME", ""))
    base = configured if configured.is_absolute() else Path.home() / ".cache"
    return base / SINAPSIS_CACHE_NAME


def default_root() -> Path:
    """Return the infrastructure namespace within the Sinapsis cache."""
    return sinapsis_cache_root() / INFRA_CACHE_NAME


def legacy_root() -> Path:
    """Return the pre-cache-layout infrastructure location."""
    return Path.home() / LEGACY_ROOT_NAME


# Retain the module-level constant for existing Python consumers.
DEFAULT_ROOT = default_root()
