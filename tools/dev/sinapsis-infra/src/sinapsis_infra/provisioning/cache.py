"""Inspect and clean owned cache records without removing external installations."""

import shutil
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.constants import default_root, legacy_root, MANIFEST_FILE
from sinapsis_infra.core.errors import InfraError, StateError
from sinapsis_infra.core.models import Backend, Environment
from sinapsis_infra.provisioning.storage import Store, read_environment, read_plan
from sinapsis_infra.hardware.detection import json_object
from sinapsis_infra.runtimes.llama_cpp.cache import cache_root, MANIFEST, read_record


@dataclass(frozen=True, slots=True)
class Cleanup:
    """A planned cleanup of a managed artifact or a stale profile."""

    path: Path
    fingerprint: str
    kind: str


def cache_info(store: Store) -> dict[str, object]:
    """Report cache locations and readable records without modifying them."""
    runtime = cache_root()
    return {
        "state_root": str(store.root),
        "runtime_root": str(runtime),
        "legacy_root": str(legacy_root()),
        "profiles": len(tuple(store.records("profiles"))),
        "aliases": len(tuple(store.records("aliases"))),
        "native_installations": len(tuple(runtime.glob(f"*/{MANIFEST}"))),
    }


def known_stores(store: Store) -> tuple[Store, ...]:
    """Include current, default and legacy roots in reference checks."""
    roots = {store.root, default_root().resolve(), legacy_root().resolve()}
    return tuple(Store(root) for root in sorted(roots))


def references(store: Store, excluded: frozenset[str] = frozenset()) -> tuple[Path, ...]:
    """Find runtime references in readable profiles and aliases of known stores."""
    paths: set[Path] = set()
    for source in known_stores(store):
        for directory in ("profiles", "aliases"):
            for record in sorted((source.root / directory).glob("*.json")):
                try:
                    env = read_environment(record)
                except (InfraError, OSError, ValueError, TypeError) as exc:
                    raise StateError(f"Cannot safely check shared runtime references in {record}: {exc}") from exc
                if source.root == store.root and env.fingerprint in excluded:
                    continue
                if env.plan.native_server and not source.missing_venv(env):
                    paths.add(Path(env.plan.native_server).resolve())
    return tuple(sorted(paths))


def owned_venv(store: Store, env: Environment) -> Path:
    """Require both registered identity and matching in-venv ownership metadata."""
    path = store.venv_path(env.fingerprint)
    if env.backend != Backend.VENV or str(path) != env.artifact:
        raise StateError(f"Unexpected managed venv location: {env.artifact}")
    if path.is_symlink() or path.parent.is_symlink() or not path.is_dir():
        raise StateError(f"Not a managed venv directory: {path}")
    manifest = path / MANIFEST_FILE
    if manifest.is_symlink():
        raise StateError(f"Unexpected symbolic link: {manifest}")
    plan = read_plan(json_object(manifest.read_text(encoding="utf-8")))
    if plan.fingerprint != env.fingerprint:
        raise StateError(f"Venv ownership manifest mismatch: {path}")
    return path


def stale_entries(store: Store) -> tuple[Cleanup, ...]:
    """Collect profiles whose native environments are absent, including alias-only state."""
    result: dict[str, Cleanup] = {}
    for directory in ("profiles", "aliases"):
        for _, env in store.records(directory):
            if store.missing_venv(env) and not store.active(env.fingerprint):
                result[env.fingerprint] = Cleanup(store.venv_path(env.fingerprint), env.fingerprint, "stale")
    return tuple(result.values())


def venv_entries(store: Store) -> tuple[Cleanup, ...]:
    """Collect registered, inactive venvs that do not supply another native runtime."""
    refs = references(store)
    result: list[Cleanup] = []
    for _, env in store.records("profiles"):
        if env.backend != Backend.VENV or store.missing_venv(env):
            continue
        try:
            path = owned_venv(store, env)
            if store.active(env.fingerprint) or any(ref.is_relative_to(path) for ref in refs):
                sinapsis_logger.warning("Keeping active or referenced venv: {}", path)
                continue
            result.append(Cleanup(path, env.fingerprint, "venv"))
        except (InfraError, OSError, ValueError, TypeError) as exc:
            sinapsis_logger.warning("Keeping unverified venv {}: {}", env.artifact, exc)
    return tuple(result)


def runtime_entries(store: Store, runtime: Store, excluded: frozenset[str] = frozenset()) -> tuple[Cleanup, ...]:
    """Collect valid managed runtimes without known references or active usage markers."""
    refs = references(store, excluded)
    result: list[Cleanup] = []
    for manifest in sorted(runtime.root.glob(f"*/{MANIFEST}")):
        path = manifest.parent
        try:
            if path.is_symlink() or manifest.is_symlink():
                raise StateError(f"Unexpected symbolic link: {path}")
            read_record(manifest)
            if runtime.active(path.name) or any(ref.is_relative_to(path) for ref in refs):
                sinapsis_logger.warning("Keeping active or referenced runtime: {}", path)
                continue
            result.append(Cleanup(path, path.name, "runtime"))
        except (InfraError, OSError, ValueError, TypeError) as exc:
            sinapsis_logger.warning("Keeping unverified runtime {}: {}", path, exc)
    return tuple(result)


def apply_cleanup(store: Store, entries: tuple[Cleanup, ...], *, yes: bool) -> list[dict[str, str]]:
    """Preview or remove owned artifacts and invalidate their records under lock."""
    result: list[dict[str, str]] = []
    for entry in entries:
        if yes:
            if entry.kind != "stale":
                shutil.rmtree(entry.path)
            if entry.kind != "runtime":
                store.invalidate(entry.fingerprint)
        result.append({"path": str(entry.path), "kind": entry.kind, "action": "removed" if yes else "would remove"})
    return result


def prune(store: Store, *, dry_run: bool = False) -> dict[str, object]:
    """Remove only stale state; never delete a runtime or a venv directory."""
    with store.locked():
        entries = apply_cleanup(store, stale_entries(store), yes=not dry_run)
    return {"dry_run": dry_run, "entries": entries}


def clean(store: Store, *, venvs: bool, runtimes: bool, yes: bool) -> dict[str, object]:
    """Clean selected owned namespaces, keeping referenced and active artifacts."""
    if not venvs and not runtimes:
        raise StateError("Select --venvs, --runtimes or --all. Without --yes this is a preview.")
    result: list[dict[str, str]] = []
    with ExitStack() as stack:
        # Lock known state roots before the runtime cache (the same ordering as
        # provisioning). Do not create legacy roots merely to inspect them.
        for source in known_stores(store):
            if source.root == store.root or source.root.exists():
                stack.enter_context(source.locked())
        runtime = Store(cache_root())
        if runtimes:
            stack.enter_context(runtime.locked())
        entries = (*stale_entries(store), *venv_entries(store)) if venvs else ()
        excluded = frozenset(entry.fingerprint for entry in entries)
        # Compute the complete plan before deleting anything, including runtimes
        # that will become unreferenced after the selected venv cleanup.
        native = runtime_entries(store, runtime, excluded) if runtimes else ()
        result.extend(apply_cleanup(store, entries, yes=yes))
        result.extend(apply_cleanup(runtime, native, yes=yes))
    return {"dry_run": not yes, "entries": result}
