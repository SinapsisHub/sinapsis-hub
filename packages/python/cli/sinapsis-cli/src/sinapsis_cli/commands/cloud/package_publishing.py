"""Single-command Sinapsis package publication and official-PyPI reconciliation.

This command deliberately reuses the inspected CI release helpers. The same
Cloud authorization, immutable version constraints, AWS staging and signed
artifact commit apply to interactive publication. No local profile grants
publishing permissions by itself.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer


@dataclass(frozen=True, slots=True)
class PublicationConfiguration:
    """Paths and options for a single, verified local publication."""

    project: Path
    root: Path
    register_only: bool
    dry_run: bool
    pypi_wheel: str | None


def _repo_root(project: Path) -> Path:
    """Locate the release-tooling root without trusting the current directory."""
    resolved = project.expanduser().resolve()
    for parent in (resolved, *resolved.parents):
        if (parent / "tools/release/models.py").is_file() and (parent / "packages/python").is_dir():
            return parent
    raise ValueError("Run this command within a sinapsis-hub checkout containing tools/release")


def _run(args: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    """Execute a dependency tool without echoing secrets or its environment."""
    try:
        child_env = dict(env)
        # Build backends and third-party packaging tools execute arbitrary code.
        # Do not expose the Sinapsis write key to subprocesses; only the trusted
        # in-process Cloud publisher requires it.
        child_env.pop("SINAPSIS_PACKAGES_WRITE_KEY", None)
        if args[:2] != ["uv", "publish"]:
            for secret_name in ("UV_PUBLISH_TOKEN", "UV_PUBLISH_PASSWORD", "TWINE_PASSWORD"):
                child_env.pop(secret_name, None)
        subprocess.run(args, cwd=cwd, env=child_env, check=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"Required executable not found: {args[0]}") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{args[0]} failed with exit code {error.returncode}") from error


def _read_release(config: PublicationConfiguration) -> Any:
    """Parse the existing declarative release policy exactly as CI does."""
    if str(config.root) not in sys.path:
        sys.path.insert(0, str(config.root))
    from tools.release.models import parse_project

    try:
        relative = config.project.relative_to(config.root)
    except ValueError as error:
        raise ValueError("The selected project must be inside this monorepo") from error
    metadata = config.project / "pyproject.toml"
    if not metadata.is_file():
        raise ValueError(f"Missing pyproject.toml: {metadata}")
    package = parse_project(metadata.read_bytes(), relative / "pyproject.toml")
    if package is None:
        raise ValueError("The selected package has no [tool.sinapsis.release] configuration")
    if config.register_only and package.registry.value != "pypi":
        raise ValueError("--register-only is for distributions already published to official PyPI")
    if config.pypi_wheel is not None and package.registry.value != "pypi":
        raise ValueError("--pypi-wheel is only valid for official PyPI")
    return package


def _terraform_value(root: Path, name: str) -> Any:
    """Read the actual deployed AWS configuration; never infer bucket IDs."""
    configured = os.getenv("TERRAFORM_DIR")
    if configured:
        infra = Path(configured).expanduser().resolve()
    else:
        candidates = (
            root / "platform/backend/sinapsis-pypi/infra",
            root / "platform/deployment/sinapsis-pypi/infra",
        )
        infra = next((candidate for candidate in candidates if candidate.is_dir()), candidates[0])
    if not infra.is_dir():
        raise ValueError(
            "Cannot locate the applied PyPI Terraform checkout; set TERRAFORM_DIR "
            "or provide both PRIVATE_ARTIFACT_BUCKET and SINAPSIS_ARTIFACT_VERIFIER_FUNCTION"
        )
    try:
        result = subprocess.run(
            ["terraform", f"-chdir={infra}", "output", "-json", name],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as error:
        raise RuntimeError(f"Unable to read Terraform output {name}") from error


def _managed_targets(root: Path, registry: str) -> tuple[str, str]:
    """Resolve trusted registry resources without requiring Terraform in the repo.

    Manual operators may pass BOTH exact resources obtained from their applied
    Terraform outputs. Otherwise discover them from the configured checkout.
    IAM remains authoritative for actual resource access.
    """
    bucket = os.getenv("PRIVATE_ARTIFACT_BUCKET", "").strip()
    verifier = os.getenv("SINAPSIS_ARTIFACT_VERIFIER_FUNCTION", "").strip()
    if bool(bucket) != bool(verifier):
        raise ValueError(
            "Provide both PRIVATE_ARTIFACT_BUCKET and SINAPSIS_ARTIFACT_VERIFIER_FUNCTION, "
            "or neither to read the applied Terraform outputs"
        )
    if not bucket:
        buckets = _terraform_value(root, "managed_artifact_buckets")
        if not isinstance(buckets, dict) or not isinstance(buckets.get(registry), str):
            raise RuntimeError(f"Managed artifact bucket missing for registry {registry}")
        bucket = buckets[registry]
        verifier = _terraform_value(root, "artifact_verifier_name")
    if not isinstance(verifier, str) or not re.fullmatch(r"[A-Za-z0-9_/-]{1,140}", verifier):
        raise ValueError("Invalid verifier Lambda name from environment or Terraform")
    if not re.fullmatch(r"[A-Za-z0-9.-]{3,63}", bucket):
        raise ValueError("Invalid managed artifact bucket from environment or Terraform")
    return bucket, verifier


def _publishing_key() -> str:
    """Read a scoped key from environment or a secure non-echoing prompt."""
    key = os.environ.get("SINAPSIS_PACKAGES_WRITE_KEY", "")
    if not key:
        key = typer.prompt("Sinapsis packages:write API key", hide_input=True)
    if not key.startswith("sk_") or len(key) > 200:
        raise ValueError("A scoped packages:write Sinapsis API key is required")
    return key


def _cloud_operation(inspect_dir: Path, *, dry_run: bool) -> Any:
    from tools.release.catalog import publish

    return publish(inspect_dir, dry_run_only=dry_run)


def _inspect(inspect_dir: Path) -> Path:
    from tools.release.inspect import inspect

    return inspect(inspect_dir)


def _publish_pypi(config: PublicationConfiguration, package: Any, dist: Path, env: dict[str, str]) -> str:
    """Register already-published bytes or publish new bytes before registration."""
    from tools.release.artifacts import file_sha256
    from tools.release.pypi_existing import (
        attach_official_pypi_url,
        await_pypi_release,
        download_pypi_wheel,
        lookup_pypi_wheel,
    )

    existing = lookup_pypi_wheel(package, filename=config.pypi_wheel)
    if config.register_only and existing is None:
        raise ValueError(f"{package.name}=={package.version} is not published on official PyPI")

    if existing is not None:
        typer.echo(f"Found existing PyPI wheel: {existing.filename}. Skipping upload.")
        wheel = download_pypi_wheel(existing, package, dist)
        manifest = _inspect(dist)
        attach_official_pypi_url(manifest, wheel, existing)
        plan = _cloud_operation(dist, dry_run=True)
        typer.echo(f"Cloud preflight: {plan['release_action']}")
        if config.dry_run:
            return "Validated existing PyPI release (dry run)"
        result = _cloud_operation(dist, dry_run=False)
        return f"PyPI release registered ({result['release_action']})"

    typer.echo("Building and validating a new official PyPI release…")
    _run(
        ["uv", "build", "--no-sources", "--project", str(config.project), "--out-dir", str(dist)],
        cwd=config.root,
        env=env,
    )
    wheels = sorted(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Official PyPI release requires exactly one built wheel for catalog inspection")
    _run(
        [
            "uvx",
            "--from",
            "twine",
            "twine",
            "check",
            *map(str, sorted(dist.glob("*.whl")) + sorted(dist.glob("*.tar.gz"))),
        ],
        cwd=config.root,
        env=env,
    )
    _inspect(dist)
    _cloud_operation(dist, dry_run=True)
    if config.dry_run:
        return "Validated new PyPI release (dry run; nothing uploaded)"

    # uv uses the publisher's native PyPI credentials. Never put the token in argv.
    _run(
        ["uv", "publish", *map(str, sorted(dist.glob("*.whl")) + sorted(dist.glob("*.tar.gz")))],
        cwd=config.root,
        env=env,
    )
    published = await_pypi_release(package, filename=wheels[0].name)
    if published.sha256 != file_sha256(wheels[0]):
        raise ValueError("PyPI wheel SHA-256 differs from the locally published artifact")
    attach_official_pypi_url(dist / "publication.json", wheels[0], published)
    result = _cloud_operation(dist, dry_run=False)
    return f"Published on PyPI and catalogued ({result['release_action']})"


def _publish_managed(config: PublicationConfiguration, package: Any, dist: Path, env: dict[str, str]) -> str:
    """Use the same staged S3 + signed receipt workflow as protected CI."""
    _run(
        ["uv", "build", "--no-sources", "--project", str(config.project), "--out-dir", str(dist)],
        cwd=config.root,
        env=env,
    )
    wheels = sorted(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Exactly one wheel must be built for the inspected release")
    _run(
        [
            "uvx",
            "--from",
            "twine",
            "twine",
            "check",
            *map(str, sorted(dist.glob("*.whl")) + sorted(dist.glob("*.tar.gz"))),
        ],
        cwd=config.root,
        env=env,
    )
    _inspect(dist)
    plan = _cloud_operation(dist, dry_run=True)
    typer.echo(f"Cloud preflight: {plan['release_action']}")
    if config.dry_run:
        return "Validated managed release (dry run; nothing uploaded)"

    bucket, verifier = _managed_targets(config.root, package.registry.value)

    # Check AWS identity before any registration; IAM determines actual S3 access.
    _run(["aws", "sts", "get-caller-identity", "--query", "Account", "--output", "text"], cwd=config.root, env=env)
    _run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "boto3",
            "python",
            "-m",
            "tools.release.hosted_storage",
            "--wheel-dir",
            str(dist),
            "--bucket",
            bucket,
        ],
        cwd=config.root,
        env=env,
    )
    _cloud_operation(dist, dry_run=False)

    from tools.release.commit_hosted import commit

    env["SINAPSIS_ARTIFACT_VERIFIER_FUNCTION"] = verifier
    original = os.environ.get("SINAPSIS_ARTIFACT_VERIFIER_FUNCTION")
    os.environ["SINAPSIS_ARTIFACT_VERIFIER_FUNCTION"] = verifier
    try:
        count = commit(dist)
    finally:
        if original is None:
            os.environ.pop("SINAPSIS_ARTIFACT_VERIFIER_FUNCTION", None)
        else:
            os.environ["SINAPSIS_ARTIFACT_VERIFIER_FUNCTION"] = original
    return f"Committed {count} artifacts to {package.registry.value}"


def execute_publish(
    project: Path, *, register_only: bool = False, dry_run: bool = False, pypi_wheel: str | None = None
) -> str:
    """Build or reconcile a release using the authoritative CI contract."""
    selected = project.expanduser().resolve()
    if not selected.is_dir():
        raise ValueError(f"Package directory does not exist: {selected}")
    root = _repo_root(selected)
    config = PublicationConfiguration(selected, root, register_only, dry_run, pypi_wheel)
    package = _read_release(config)
    typer.echo(f"Release: {package.name}=={package.version} → {package.registry.value}")
    typer.echo(
        f"Visibility: source={package.source_visibility.value}, catalog={package.catalog_visibility.value}, "
        f"artifact={package.artifact_visibility.value}"
    )

    key = _publishing_key()
    # Existing release helpers require the scoped key as an environment value;
    # do not write it into profiles, artifacts, args or configuration files.
    env = dict(os.environ)
    env["SINAPSIS_PACKAGES_WRITE_KEY"] = key
    env["SINAPSIS_RELEASE_PACKAGE_JSON"] = json.dumps(package.to_matrix(), separators=(",", ":"))
    env.setdefault("SINAPSIS_CLOUD_API_URL", "https://api.sinapsis.tech")
    env.setdefault("AWS_REGION", "us-east-2")
    env.setdefault("AWS_DEFAULT_REGION", env["AWS_REGION"])

    previous_key = os.environ.get("SINAPSIS_PACKAGES_WRITE_KEY")
    previous_package = os.environ.get("SINAPSIS_RELEASE_PACKAGE_JSON")
    os.environ.update(
        {"SINAPSIS_PACKAGES_WRITE_KEY": key, "SINAPSIS_RELEASE_PACKAGE_JSON": env["SINAPSIS_RELEASE_PACKAGE_JSON"]}
    )
    working_dir = Path(tempfile.mkdtemp(prefix="sinapsis-release-"))
    try:
        dist = working_dir / "dist"
        dist.mkdir(mode=0o700)
        if package.registry.value == "pypi":
            result = _publish_pypi(config, package, dist, env)
        else:
            result = _publish_managed(config, package, dist, env)
        shutil.rmtree(working_dir)
        return result
    except Exception:
        # A partial hosted publication may need exact-byte retries. Do not
        # discard its wheel and staged receipts after a failed Cloud commit.
        typer.echo(f"Release artifacts retained for recovery: {working_dir}", err=True)
        raise
    finally:
        for name, previous in (
            ("SINAPSIS_PACKAGES_WRITE_KEY", previous_key),
            ("SINAPSIS_RELEASE_PACKAGE_JSON", previous_package),
        ):
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous


def execute_publish_batch(
    project: Path,
    *,
    all_packages: bool,
    changed: bool,
    base: str | None,
    head: str,
    register_only: bool,
    dry_run: bool,
    yes: bool,
) -> str:
    """Publish a reviewed plan of missing or incomplete releases.

    The same Git release planner and Cloud status API are used by CI. Release
    state is checked before any build; the final Cloud preflight still checks
    the exact wheel checksum and full immutable template manifest.
    """
    root = _repo_root(project.resolve())
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.release.catalog import lookup_release_states
    from tools.release.plan import discover_packages, plan_releases, resolve_revision

    if all_packages == changed:
        raise ValueError("Choose exactly one of --all or --changed")
    if all_packages and base is not None:
        raise ValueError("--base is only valid with --changed")
    if changed and not base:
        raise ValueError("--changed requires an explicit --base Git revision")
    # A batch release must reflect reproducible committed source, not a mix
    # of committed and unsaved files. Single-package publishing remains separate.
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    if dirty:
        raise ValueError("Batch publishing requires a clean Git worktree")

    if all_packages:
        candidates = discover_packages()
    else:
        candidates = plan_releases(resolve_revision(base), resolve_revision(head))
    if register_only:
        candidates = [item for item in candidates if item.registry.value == "pypi"]
    if not candidates:
        return "No enrolled releases selected."

    key = _publishing_key()
    previous_key = os.environ.get("SINAPSIS_PACKAGES_WRITE_KEY")
    os.environ["SINAPSIS_PACKAGES_WRITE_KEY"] = key
    try:
        states = lookup_release_states(candidates)
        ready = []
        for pkg in candidates:
            state = states[pkg.registry.value, pkg.name, pkg.version]
            action = (
                "SKIP"
                if state == "committed"
                else (
                    "RESUME"
                    if state == "registered"
                    else ("REGISTER" if register_only or pkg.registry.value == "pypi" else "PUBLISH")
                )
            )
            typer.echo(f"{action:9} {pkg.name}=={pkg.version} [{pkg.registry.value}] ({state})")
            if state != "committed":
                ready.append(pkg)
        typer.echo(f"Selected {len(candidates)}; pending {len(ready)}; up to date {len(candidates) - len(ready)}")
        if dry_run or not ready:
            return "Release plan only; no artifacts uploaded."
        if not yes and not typer.confirm(f"Publish/register {len(ready)} releases?", default=False):
            return "Publishing cancelled."
        errors: list[str] = []
        for pkg in ready:
            try:
                result = execute_publish(root / pkg.path, register_only=register_only)
                typer.echo(f"✓ {pkg.name}: {result}")
            except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
                typer.echo(f"FAILED {pkg.name}: {error}", err=True)
                errors.append(pkg.name)
        if errors:
            raise RuntimeError(f"{len(errors)} release(s) failed: {', '.join(errors)}")
        return f"Completed {len(ready)} releases."
    finally:
        if previous_key is None:
            os.environ.pop("SINAPSIS_PACKAGES_WRITE_KEY", None)
        else:
            os.environ["SINAPSIS_PACKAGES_WRITE_KEY"] = previous_key
