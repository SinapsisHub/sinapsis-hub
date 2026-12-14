"""Build explicitly selected local projects and cache immutable wheel artifacts."""

import shutil
import tempfile
from pathlib import Path

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from sinapsis_infra.core.commands import Runner, checked
from sinapsis_infra.core.constants import BUILD_TIMEOUT, UV
from sinapsis_infra.core.errors import MetadataError, StateError
from sinapsis_infra.projects.examples import read_document
from sinapsis_infra.projects.metadata import PYPROJECT
from sinapsis_infra.provisioning.project_lock import WHEEL_DIRECTORY, file_digest


def runtime_sources(sdk: Path) -> tuple[Path, ...]:
    """Keep the existing --sdk-source checkout convenience; never traverse dependencies."""
    sdk = sdk.resolve()
    if sdk.parent.name != "sdk" or sdk.parent.parent.name != "python":
        return (sdk,)
    python = sdk.parent.parent
    paths = (
        sdk,
        sdk.parent / "sinapsis-contracts",
        python / "api/sinapsis-api",
        python / "cli/sinapsis-cli",
        python / "core/sinapsis-protocol",
    )
    return tuple(path for path in paths if (path / PYPROJECT).is_file())


def build_wheels(runner: Runner, projects: tuple[Path, ...], cache: Path) -> tuple[str, ...]:
    """Build trusted, portable local wheels; uv resolves their metadata and extras."""
    result: dict[str, str] = {}
    for project in dict.fromkeys(path.resolve() for path in projects):
        metadata = read_document(project / PYPROJECT)["project"]
        name = canonicalize_name(metadata["name"])
        if name in result:
            raise MetadataError(f"Multiple local sources supplied for {name}")
        with tempfile.TemporaryDirectory(prefix="sinx-wheel-") as tmp:
            directory = Path(tmp)
            checked(
                runner,
                (UV, "build", "--wheel", "--out-dir", str(directory), str(project)),
                timeout=BUILD_TIMEOUT,
                live=True,
            )
            wheels = list(directory.glob("*.whl"))
            if len(wheels) != 1:
                raise MetadataError(f"Expected one wheel for {name}")
            wheel = wheels[0]
            distribution, version, _, tags = parse_wheel_filename(wheel.name)
            if (
                distribution != name
                or version != Version(metadata["version"])
                or not any(str(tag) == "py3-none-any" for tag in tags)
            ):
                raise MetadataError(f"Local source {name} must build its declared pure-Python wheel")
            digest = file_digest(wheel)
            target = cache / WHEEL_DIRECTORY / digest / wheel.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                # Atomic publication also permits simultaneous identical builds.
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    pending = Path(stream.name)
                try:
                    shutil.copyfile(wheel, pending)
                    pending.replace(target)
                finally:
                    pending.unlink(missing_ok=True)
            if target.is_symlink() or file_digest(target) != digest:
                raise StateError(f"Invalid cached wheel for {name}")
            result[name] = str(target)
    return tuple(result.values())
