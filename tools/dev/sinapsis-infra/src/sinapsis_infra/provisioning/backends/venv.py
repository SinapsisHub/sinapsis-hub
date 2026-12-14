"""Native virtual environment provisioning and verification."""

import hashlib
import shutil
from dataclasses import asdict
from pathlib import Path

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner, checked
from sinapsis_infra.core.constants import BUILD_TIMEOUT, MANIFEST_FILE, NVCC, UV
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.projects.editable import check_editable_source, editable_uri
from sinapsis_infra.core.models import Acceleration, Backend, Capability, Environment, ProvisionPlan, Verification
from sinapsis_infra.hardware.detection import parse_cuda_version
from sinapsis_infra.provisioning.planner import VENV_COMMAND
from sinapsis_infra.provisioning.indexes import plan_indexes, registry_command
from sinapsis_infra.provisioning.project_lock import project_sync_options, write_project
from sinapsis_infra.provisioning.recipes import LOCK_FILE, sync_args, write_lock_files
from sinapsis_infra.provisioning.storage import Store, atomic_json
from sinapsis_infra.provisioning.verification import cuda_driver_probe, verify_runtime
from sinapsis_infra.runtimes.llama_cpp.cache import publish_server
from sinapsis_infra.runtimes.llama_cpp.native import prepare_native
from sinapsis_infra.runtimes.spec import incompatible


def venv_python(path: Path, plan: ProvisionPlan) -> Path:
    """Find the interpreter at the platform-specific venv location."""
    return path / ("Scripts/python.exe" if plan.target.os == "windows" else "bin/python")


def check_native_interpreter(plan: ProvisionPlan) -> None:
    """Detect replacement of the original interpreter executable."""
    if plan.interpreter is None:
        raise StateError("Native plan lacks interpreter identity")
    with Path(plan.interpreter.executable).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != plan.interpreter.executable_sha256:
        raise StateError("Native interpreter has changed; resolve a new profile.")


def verify_venv(runner: Runner, path: Path, plan: ProvisionPlan) -> Verification:
    """Verify a native base without activating it or changing PATH."""
    check_native_interpreter(plan)
    return verify_runtime(runner, (), str(venv_python(path, plan)), UV, plan, native_path=path)


def preflight_native(runner: Runner, plan: ProvisionPlan) -> None:
    """Check user-managed host libraries and compilers before mutating the environment."""
    if plan.interpreter is None:
        raise StateError("Missing native interpreter")
    if plan.acceleration == Acceleration.CUDA:
        checked(runner, (plan.interpreter.executable, "-I", "-c", cuda_driver_probe(plan.cuda_version)), timeout=120)
    if Capability.FFMPEG in plan.capabilities:
        checked(runner, ("ffmpeg", "-version"))
    if plan.build_packages:
        checked(runner, ("cmake", "--version"))
    needs_cuda = Capability.CUDA_DEVEL in plan.capabilities or (
        plan.acceleration == Acceleration.CUDA and (plan.llama_source or any(a.source for a in plan.native_artifacts))
    )
    if needs_cuda:
        version = parse_cuda_version(checked(runner, (NVCC, "--version")), toolkit=True)
        if version != plan.cuda_version:
            raise incompatible(
                f"Native CUDA source/development profiles require CUDA {plan.cuda_version} nvcc on PATH; found {version}."
            )


def install_editable(runner: Runner, plan: ProvisionPlan, python: Path) -> None:
    """Install only the selected source; dependencies have already been hash-synced."""
    project = plan.editable
    if project is None:
        return
    check_editable_source(project)
    checked(
        runner,
        (
            UV,
            "--no-config",
            "pip",
            "install",
            "--python",
            str(python),
            "--no-deps",
            "--no-python-downloads",
            "--editable",
            editable_uri(project),
        ),
        timeout=BUILD_TIMEOUT,
        live=True,
    )
    check_editable_source(project)


def provision_venv(runner: Runner, store: Store, plan: ProvisionPlan) -> Environment:
    """Create a native venv at its permanent path and verify before registration."""
    path = store.venv_path(plan.fingerprint)
    if path.exists() or path.is_symlink():
        raise StateError(f"Unregistered venv already exists at {path}; inspect it manually.")
    if plan.interpreter is None:
        raise StateError("Missing interpreter in venv plan")
    preflight_native(runner, plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()  # claim ownership before cleanup can ever remove this directory
    ready = False
    try:
        checked(runner, (*VENV_COMMAND, plan.interpreter.executable, str(path)), timeout=BUILD_TIMEOUT, live=True)
        write_lock_files(path, plan)
        if plan.project_lock is not None:
            project = write_project(path, plan, store.root)
            registry_command(
                runner,
                (
                    UV,
                    "--directory",
                    str(project),
                    "sync",
                    "--frozen",
                    "--no-dev",
                    "--no-install-project",
                    "--no-python-downloads",
                    "--python",
                    str(venv_python(path, plan)),
                    *project_sync_options(plan),
                ),
                plan_indexes(plan),
                environment={"UV_PROJECT_ENVIRONMENT": str(path), "UV_CONSTRAINT": None},
                timeout=BUILD_TIMEOUT,
                live=True,
            )
        elif plan.lock:
            registry_command(
                runner,
                sync_args(plan, str(venv_python(path, plan)), str(path / LOCK_FILE)),
                plan_indexes(plan),
                timeout=BUILD_TIMEOUT,
                live=True,
            )
        if plan.project_lock is None:
            install_editable(runner, plan, venv_python(path, plan))
        if plan.native_artifacts and plan.native_server:
            publish_server(runner, plan, path)
        elif plan.native_artifacts:
            prepare_native(
                runner,
                plan.native_artifacts,
                venv_python(path, plan).parent,
                plan.target,
                plan.acceleration,
                architectures=plan.cuda_architectures,
            )
        verification = verify_venv(runner, path, plan)
        atomic_json(path / MANIFEST_FILE, asdict(plan))
        ready = True
        return Environment(plan.fingerprint, Backend.VENV, str(path), plan.fingerprint, plan, verification)
    finally:
        if not ready:
            try:
                shutil.rmtree(path)
            except OSError as exc:
                sinapsis_logger.warning("Could not clean failed venv {}: {}", path, exc)
