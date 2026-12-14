"""User-facing infrastructure failures."""

import re
import traceback
from pathlib import Path


class InfraError(Exception):
    """Base class for expected provisioning errors."""


class CommandError(InfraError):
    """An external command could not complete successfully."""


class CompatibilityError(InfraError):
    """Requested infrastructure is not supported."""


class StateError(InfraError):
    """Managed state is missing, inconsistent or locked."""


class MetadataError(InfraError):
    """A local infrastructure declaration is invalid."""


class RegistryAuthenticationError(InfraError):
    """Package registry credentials or permissions are unavailable."""


_MODULE_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_.]*")
_IMPORT_SYMBOL = re.compile(r"cannot import name '([a-zA-Z_][a-zA-Z0-9_]*)' from '([a-zA-Z_][a-zA-Z0-9_.]*)'")


def exception_summary(exc: BaseException) -> str:
    """Describe unexpected failures without interpolating untrusted exception data."""
    name = type(exc).__name__
    if isinstance(exc, ModuleNotFoundError) and exc.name and _MODULE_NAME.fullmatch(exc.name):
        return f"{name}: No module named {exc.name!r}"
    if isinstance(exc, ImportError):
        if match := _IMPORT_SYMBOL.search(str(exc)):
            return f"{name}: Cannot import {match[1]!r} from {match[2]!r}"
        if exc.name and _MODULE_NAME.fullmatch(exc.name):
            return f"{name}: Could not import {exc.name!r}"
    frames = traceback.extract_tb(exc.__traceback__)
    if frames:
        frame = frames[-1]
        return f"{name} at {Path(frame.filename).name}:{frame.lineno} in {frame.name}"
    return name


def exception_frames(exc: BaseException) -> tuple[str, ...]:
    """Return stack locations and exception chains without local values or source text."""
    result: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        result.append(exception_summary(current))
        result.extend(
            f"  {frame.filename}:{frame.lineno} in {frame.name}"
            for frame in traceback.extract_tb(current.__traceback__)
        )
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return tuple(result)
