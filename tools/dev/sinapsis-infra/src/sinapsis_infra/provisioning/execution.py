"""Execute a command in an existing profile without owning application telemetry."""

import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from sinapsis_infra.provisioning.backends.dispatch import verify_environment
from sinapsis_infra.provisioning.backends.venv import venv_python
from sinapsis_infra.core.commands import Runner
from sinapsis_infra.core.constants import DOCKER
from sinapsis_infra.core.errors import CommandError, StateError
from sinapsis_infra.core.models import Acceleration, Backend, Environment
from sinapsis_infra.runtimes.llama_cpp.cache import cache_root, native_command
from sinapsis_infra.runtimes.llama_cpp.native import server_name
from sinapsis_infra.provisioning.storage import Store
from sinapsis_infra.provisioning.verification import NATIVE_BOOTSTRAP


def execution_args(environment: Environment, command: tuple[str, ...]) -> tuple[str, ...]:
    """Build an argv for the recorded artifact, without a shell or new installation."""
    if not command:
        raise StateError("Supply a command after --, for example: -- python --version")
    plan = environment.plan
    if environment.backend == Backend.VENV:
        if plan.native_server and command[0] in ("llama-server", server_name(plan.target)):
            args = command[1:]
            if plan.acceleration == Acceleration.CPU and not any(
                arg in ("--version", "--list-devices", "--help", "-h") for arg in args
            ):
                args = (*args, "--device", "none", "-ngl", "0")
            return native_command(Path(plan.native_server), args)
        python = str(venv_python(Path(environment.artifact), plan))
        if command[0] in ("python", "python3", "python.exe"):
            command = (python, *command[1:])
        return (python, "-I", "-c", NATIVE_BOOTSTRAP, *command)
    gpu = ("--gpus", "all") if plan.acceleration == Acceleration.CUDA else ()
    interactive = ("-it",) if sys.stdin.isatty() and sys.stdout.isatty() else ("-i",)
    return (
        DOCKER,
        "run",
        "--rm",
        "--pull=never",
        *interactive,
        "--platform",
        plan.target.platform,
        *gpu,
        environment.artifact_id,
        *command,
    )


def run_environment(runner: Runner, store: Store, environment: Environment, command: tuple[str, ...]) -> int:
    """Reverify the environment then run the command with inherited terminal streams."""
    args = execution_args(environment, command)
    with ExitStack() as stack:
        stack.enter_context(store.in_use(environment.fingerprint))
        if environment.plan.native_server:
            root = cache_root().resolve()
            executable = Path(environment.plan.native_server).resolve()
            if executable.is_relative_to(root):
                relative = executable.relative_to(root)
                if len(relative.parts) >= 3:
                    stack.enter_context(Store(root).in_use(relative.parts[0]))
        verify_environment(runner, store, environment)
        try:
            return subprocess.run(args, check=False).returncode
        except OSError as exc:
            raise CommandError(f"Could not start command in {environment.artifact}: {exc}") from exc
