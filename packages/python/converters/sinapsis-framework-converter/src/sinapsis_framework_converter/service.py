"""File-oriented conversion, optional caching and safe publication of artifacts."""
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from filelock import FileLock

from sinapsis_framework_converter.helpers.fingerprint import digest as _digest, fingerprint as _fingerprint
from sinapsis_framework_converter.registry import ROUTES, Route
from sinapsis_framework_converter.schemas import BackendOptions, ConversionArtifact, ConversionPolicy


def _check_output(path: Path, route: Route) -> None:
    """Reject empty or wrong-kind artifacts; backend-specific checks happen in backends."""
    if route.suffix and path.suffix.lower() != route.suffix:
        raise ValueError(f'Output must end in {route.suffix}: {path}')
    if route.directory:
        if not path.is_dir() or not any(p.is_file() and p.stat().st_size for p in path.rglob('*')):
            raise ValueError(f'Expected a nonempty artifact directory: {path}')
    elif not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'Expected a nonempty artifact file: {path}')


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _publish(staged: Path, output: Path, manifest: Path, record: dict[str, Any]) -> None:
    """Commit under the destination lock, rolling back if publication fails."""
    old = staged.parent / '.previous-artifact'
    old_manifest = staged.parent / '.previous-manifest'
    new_manifest = staged.parent / '.new-manifest'
    new_manifest.write_text(json.dumps(record, indent=2), encoding='utf-8')
    moved_output = moved_manifest = published_output = published_manifest = False
    try:
        if output.exists():
            os.replace(output, old)
            moved_output = True
        if manifest.exists():
            os.replace(manifest, old_manifest)
            moved_manifest = True
        os.replace(staged, output)
        published_output = True
        os.replace(new_manifest, manifest)
        published_manifest = True
    finally:
        if not published_manifest:
            if published_output:
                _remove(output)
            if moved_output:
                os.replace(old, output)
            if moved_manifest:
                os.replace(old_manifest, manifest)


def ensure_converted(
    route: str,
    source: Path | str | None,
    output: Path | str,
    options: BackendOptions | dict[str, Any] | None = None,
    policy: ConversionPolicy | str = ConversionPolicy.REQUIRE_EXISTING,
) -> ConversionArtifact:
    """Return a local artifact, or perform one explicit conversion outside inference.

    require_existing checks artifact kind/existence without loading conversion SDKs; it does
    not establish compatibility with a target runtime. if_missing checks the complete cache
    identity and refuses to overwrite an unmanaged destination. force explicitly replaces it.
    Inputs must remain immutable during conversion. Consumers must not read a destination
    concurrently with replacement unless they coordinate using the same lock.
    """
    spec = ROUTES[route]
    policy = ConversionPolicy(policy)
    output = Path(output).absolute()
    if output.is_symlink():
        raise ValueError(f'Refusing symlink destination: {output}')
    output = output.resolve()
    if output == output.parent:
        raise ValueError('Refusing a filesystem root as destination')
    if output.name in {'.previous-artifact', '.previous-manifest', '.new-manifest'}:
        raise ValueError('Reserved output filename')
    if spec.suffix and output.suffix.lower() != spec.suffix:
        raise ValueError(f'Output must end in {spec.suffix}')
    if policy == ConversionPolicy.REQUIRE_EXISTING:
        _check_output(output, spec)
        return ConversionArtifact(path=output, route=route, cached=True)
    if source is None:
        raise ValueError('A source is required for conversion')
    source = Path(source).resolve(strict=True)
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Source and destination must not overlap')
    if isinstance(options, BackendOptions):
        options = spec.options.model_validate(options.model_dump())
    else:
        options = spec.options.model_validate(options or {})
    for dependency in options.dependencies():
        p = dependency.resolve(strict=True)
        if output == p or output.is_relative_to(p) or p.is_relative_to(output):
            raise ValueError(f'Destination overlaps an auxiliary input: {p}')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_name(output.name + '.conversion.json')
    lock = output.with_name(output.name + '.conversion.lock')
    if source in (manifest, lock) or manifest.is_symlink() or lock.is_symlink():
        raise ValueError('Unsafe conversion cache paths')
    with FileLock(lock):
        try:
            identity = _fingerprint(route, source, options)
        except ModuleNotFoundError as exc:
            raise RuntimeError(f'Missing dependency {exc.name}; install the {spec.extra} extra for this route') from exc
        if policy == ConversionPolicy.IF_MISSING and output.exists():
            if not manifest.is_file():
                raise FileExistsError(f'Unmanaged artifact {output}; use require_existing or force')
            try:
                record = json.loads(manifest.read_text(encoding='utf-8'))
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid cache manifest {manifest}; use force') from exc
            if isinstance(record, dict) and record.get('identity') == identity and record.get('artifact_digest') == _digest(output):
                _check_output(output, spec)
                return ConversionArtifact(path=output, route=route, cached=True, revision=record['artifact_digest'])
        with tempfile.TemporaryDirectory(prefix='.sinapsis-convert-', dir=output.parent) as directory:
            staged = Path(directory) / output.name
            try:
                spec.load()(source, staged, options)
            except ModuleNotFoundError as exc:
                raise RuntimeError(f'Backend dependency missing ({exc.name}); install '
                                   f'sinapsis-framework-converter[{spec.extra}] in a compatible Python 3.13 environment') from exc
            _check_output(staged, spec)
            # File routes may not silently discard extra output files.
            if not spec.directory and any(p != staged for p in staged.parent.iterdir()):
                raise ValueError('Backend emitted untracked sidecar files; use a directory-based export route')
            if identity != _fingerprint(route, source, options):
                raise RuntimeError('Source, options or environment changed during conversion; retry with immutable inputs')
            revision = _digest(staged)
            _publish(staged, output, manifest, {'identity': identity, 'artifact_digest': revision})
    return ConversionArtifact(path=output, route=route, revision=revision)
