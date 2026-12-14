"""Protect environments from unsafe in-place runtime installation."""

import sys
from pathlib import Path

from sinapsis_infra.core.constants import CONTAINER_ROOT, MANIFEST_FILE
from sinapsis_infra.core.errors import CompatibilityError


def ensure_unmanaged_environment() -> None:
    """Protect system Python and immutable sinx-infra profiles from in-place changes."""
    prefix = Path(sys.prefix).resolve()
    if sys.prefix == sys.base_prefix:
        raise CompatibilityError("Run inside the virtual environment that will use the bindings.")
    if (
        (prefix / MANIFEST_FILE).exists()
        or (prefix.parent / MANIFEST_FILE).exists()
        or (Path(CONTAINER_ROOT) / MANIFEST_FILE).exists()
    ):
        raise CompatibilityError("Managed profiles are immutable; provision a new profile instead.")
