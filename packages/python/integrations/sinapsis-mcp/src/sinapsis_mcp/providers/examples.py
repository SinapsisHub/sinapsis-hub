"""Retrieve configuration examples already packaged in installed distributions."""

from importlib import metadata
from pathlib import Path

from sinapsis_mcp.models import Result, result
from sinapsis_mcp.settings import DEFAULTS


def example_paths(distribution: metadata.Distribution) -> dict[str, metadata.PackagePath]:
    """Index only recorded YAML files within a packaged configs directory."""
    return {
        str(path): path
        for path in distribution.files or ()
        if "configs" in path.parts
        and path.suffix.lower() in {".yaml", ".yml"}
        and not path.is_absolute()
        and ".." not in path.parts
    }


def list_examples(package: str) -> Result:
    """List example configurations of an installed distribution without importing it."""
    distribution = metadata.distribution(package)
    return result(
        "installed-package",
        {"package": package, "version": distribution.version, "examples": sorted(example_paths(distribution))},
    )


def get_example(package: str, example: str) -> Result:
    """Read only a configuration file recorded by the selected distribution."""
    distribution = metadata.distribution(package)
    recorded = example_paths(distribution).get(example)
    if recorded is None:
        raise ValueError("Choose an example from list_installed_examples.")
    base_location = distribution.locate_file("")
    example_location = distribution.locate_file(recorded)
    if not isinstance(base_location, Path) or not isinstance(example_location, Path):
        raise ValueError("Example retrieval requires a filesystem-backed distribution.")
    base = base_location.resolve()
    path = example_location.resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("Example is not a regular installed file under the distribution root.")
    with path.open("rb") as handle:
        data = handle.read(DEFAULTS.max_response_bytes // 8 + 1)
    if len(data) > DEFAULTS.max_response_bytes // 8:
        raise ValueError("Example exceeds the MCP size limit.")
    return result(
        "installed-package",
        {"package": package, "version": distribution.version, "path": example, "yaml": data.decode("utf-8")},
    )
