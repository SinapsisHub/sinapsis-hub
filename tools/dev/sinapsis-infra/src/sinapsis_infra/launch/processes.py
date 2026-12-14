"""Scoped native processes or containers sharing one private network namespace."""

import io
import os
import re
import signal
import subprocess
import tarfile
from contextlib import ExitStack, suppress
from pathlib import Path, PurePosixPath
from collections.abc import Callable

from sinapsis_contracts.local_api.env_vars import LOCAL_ACCESS_TOKEN, LOCAL_RUNTIME, LOCAL_API_URL
from sinapsis_contracts.local_api.models import AgentResponse
from sinapsis.logging import sinapsis_logger
from sinapsis_infra.core.commands import Runner
from sinapsis_infra.launch.config import LAUNCH, RuntimeSettings
from sinapsis_infra.launch.state import ContainerRecord

from sinapsis_infra.core.errors import InfraError
from sinapsis_infra.core.models import Acceleration, Backend, Environment
from sinapsis_infra.provisioning.backends.docker_sdk import load_sdk, sdk_client
from sinapsis_infra.provisioning.execution import execution_args


def stop_process(process: subprocess.Popen) -> None:
    """Stop the bootstrap and its descendants, including worker subprocesses."""
    if os.name == "nt":
        if process.poll() is None:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class Native:
    """Use the existing managed execution bootstrap for all native commands."""

    def __init__(self, stack: ExitStack, root: Path) -> None:
        self.stack = stack
        self.root = root

    def spawn(
        self, profile: Environment, command: tuple[str, ...], env: dict[str, str], role: str
    ) -> Callable[[], int | None]:
        """Return a callable reporting None until the process exits."""
        inherited = os.environ.copy()
        inherited.pop(LOCAL_ACCESS_TOKEN.var_name, None)
        process = subprocess.Popen(
            execution_args(profile, command),
            cwd=self.root,
            env=inherited | env,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        self.stack.callback(stop_process, process)
        return process.poll


def archive(root: Path, names: tuple[str, ...]) -> bytes:
    """Transfer only the declared files, preserving their relative paths."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as tar:
        directories: set[str] = set()
        for name in names:
            path = root / name
            if not path.is_file() or path.is_symlink():
                raise InfraError(f"Missing staged application file: {name}")
            for parent in reversed(PurePosixPath(name).parents):
                if parent == PurePosixPath(".") or str(parent) in directories:
                    continue
                info = tarfile.TarInfo(str(parent))
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
                directories.add(str(parent))
            info = tarfile.TarInfo(name)
            info.mode = 0o444
            info.size = path.stat().st_size
            with path.open("rb") as stream:
                tar.addfile(info, stream)
    return data.getvalue()


def verify_container_inputs(container, root: Path, role: str, names: tuple[str, ...]) -> None:
    """Check each declared destination before starting the service."""
    for name in names:
        path = root / name
        remote = str(PurePosixPath(LAUNCH.container_project, name))
        try:
            stream, stat = container.get_archive(remote)
            for _ in stream:
                pass
        except Exception as exc:  # Docker transport boundary; avoid dumping request details.
            raise InfraError(f"Missing staged {role} input {remote} ({type(exc).__name__})") from None
        mode = stat.get("mode")
        if not isinstance(mode, int) or not mode & 0o004:
            raise InfraError(f"Staged {role} input is not readable: {remote}")
        if stat.get("size") != path.stat().st_size:
            raise InfraError(f"Staged {role} input size mismatch: {remote}")


def verify_running_inputs(container, role: str, names: tuple[str, ...]) -> None:
    """Confirm files are readable by the actual running container user."""
    for name in names:
        remote = str(PurePosixPath(LAUNCH.container_project, name))
        for flag in ("-f", "-r"):
            try:
                result = container.exec_run(["test", flag, remote], workdir=LAUNCH.container_project)
            except Exception as exc:  # Docker transport boundary.
                raise InfraError(f"Could not check {role} input {remote} ({type(exc).__name__})") from None
            if result.exit_code != 0:
                raise InfraError(f"Missing or unreadable {role} input {remote} in container {container.short_id}")
    sinapsis_logger.info("Verified staged inputs in {} container {}: {}", role, container.short_id, ", ".join(names))


def remove(container) -> None:
    """Always attempt removal even after a failed or interrupted start."""
    try:
        container.stop(timeout=20)
    except Exception as exc:  # Docker transport cleanup boundary.
        sinapsis_logger.warning("Could not stop owned container ({})", type(exc).__name__)
    try:
        container.remove(force=True, v=True)
    except Exception as exc:
        sinapsis_logger.warning("Could not remove owned container ({})", type(exc).__name__)


def failure_detail(container, role: str) -> str:
    """Read bounded diagnostic lines before cleanup. Never echo raw logs."""
    try:
        log = container.logs(tail=120, stdout=True, stderr=True).decode("utf-8", errors="replace")
    except Exception:
        return "Docker logs unavailable"
    lines = log.splitlines()
    if role == "register":
        for line in reversed(lines):
            if re.fullmatch(r"SINX-ERROR [A-Za-z0-9_. /:<>|\-]{1,768}", line):
                return line.removeprefix("SINX-ERROR ")
    details = []
    if container.attrs.get("State", {}).get("OOMKilled") is True:
        details.append("out of memory")
    for line in lines:
        if match := re.search(r"Agent .* process exited with code (-?\d+)\.", line):
            details.append(f"worker exited with code {match[1]}")
        elif match := re.match(r"ModuleNotFoundError: No module named '([\w.]+)'", line):
            details.append(f"missing module {match[1]}")
        elif match := re.match(r'\s*File "(?:[^"]*/)?([\w.-]+\.py)", line (\d+), in ([\w<>]+)', line):
            details.append(f"{match[1]}:{match[2]} {match[3]}")
        elif match := re.match(r"([\w.]+(?:Exception|Error)):", line):
            details.append(match[1])
        elif role == "register" and re.fullmatch(r"SINX-STAGE [A-Za-z0-9_. /-]+", line):
            details.append(line.removeprefix("SINX-STAGE "))
    return " | ".join(details[-5:])


class Docker:
    """Expose only the loopback HTTP port. Keep all router sockets private."""

    def __init__(
        self,
        stack: ExitStack,
        root: Path,
        runner,
        settings: RuntimeSettings,
        inputs: tuple[str, ...],
        *,
        runtime_name: str,
        owner_id: str,
    ) -> None:
        self.stack = stack
        self.sdk = load_sdk()
        self.client = sdk_client(self.sdk, max(60, int(settings.agent_timeout * 2 + settings.ready_timeout)))
        stack.callback(self.client.close)
        runner.assert_daemon(self.client, compare_cli=True)
        self.root = root
        self.settings = settings
        self.inputs = inputs
        self.runtime_name = runtime_name
        self.owner_id = owner_id
        self.containers: list[ContainerRecord] = []
        self.api_container = None
        self.router = None
        staging = self.client.volumes.create()
        stack.callback(staging.remove, force=True)
        self.staging = staging.name
        network = self.client.networks.create(f"sinx-runtime-{staging.name[:24]}", driver="bridge")
        stack.callback(network.remove)
        self.network = network.name

    def spawn(
        self, profile: Environment, command: tuple[str, ...], env: dict[str, str], role: str
    ) -> Callable[[], int | None]:
        """Launch the provisioned image by immutable ID and retain its handle."""
        options = {}
        if role == LAUNCH.router:
            options.update(
                ports={f"{self.settings.internal_api_port}/tcp": (LOCAL_RUNTIME.host, self.settings.api_port or None)},
                stop_signal="SIGINT",
                network=self.network,
            )
        else:
            options["network_mode"] = f"container:{self.router.id}"
        volumes = {}
        if role in (LAUNCH.router, LAUNCH.api):
            volumes[self.staging] = {"bind": LAUNCH.container_staging, "mode": "rw"}
        if role in (LAUNCH.router, LAUNCH.llama_server):
            volumes[LAUNCH.model_volume] = {"bind": LAUNCH.container_cache, "mode": "rw"}
            if profile.plan.acceleration == Acceleration.CUDA:
                options["device_requests"] = [
                    self.sdk.types.DeviceRequest(driver="nvidia", count=-1, capabilities=[["gpu"]])
                ]
        name = f"{LAUNCH.container_prefix}-{self.runtime_name}-{role}"
        labels = {LAUNCH.owner_label: self.owner_id, LAUNCH.runtime_label: self.runtime_name, LAUNCH.role_label: role}
        container = self.client.containers.create(
            profile.artifact_id,
            command=list(command),
            environment=env,
            init=True,
            working_dir=LAUNCH.container_project,
            volumes=volumes,
            name=name,
            labels=labels,
            **options,
        )
        self.stack.callback(remove, container)
        self.containers.append(ContainerRecord(role=role, name=name, id=container.id))
        sinapsis_logger.info("Started container {} ({})", name, container.short_id)
        if role == LAUNCH.router:
            self.router = container
        elif role == LAUNCH.api:
            self.api_container = container
        inputs = self.inputs if role in (LAUNCH.router, LAUNCH.api) else ()
        if role == LAUNCH.api:
            inputs = (*inputs, LAUNCH.registration_file)
        if inputs:
            if not container.put_archive(LAUNCH.container_project, archive(self.root, inputs)):
                raise InfraError(f"Could not stage application inputs for {role}")
            verify_container_inputs(container, self.root, role, inputs)
        container.start()
        if inputs:
            verify_running_inputs(container, role, inputs)

        def poll():
            container.reload()
            if container.status == "running":
                return None
            status = container.attrs["State"]["ExitCode"]
            if status:
                details = [f"{role} exited with code {status}", failure_detail(container, role)]
                if role == "register" and self.router is not None:
                    router_detail = failure_detail(self.router, "router")
                    if router_detail:
                        details.append(f"router: {router_detail}")
                raise InfraError(" | ".join(filter(None, details)))
            return status

        return poll

    def published_port(self) -> int:
        """Read the actual binding from the daemon; never guess a host port."""
        if self.router is None:
            raise InfraError("Router container has not started")
        self.router.reload()
        bindings = self.router.attrs["NetworkSettings"]["Ports"][f"{self.settings.internal_api_port}/tcp"]
        if len(bindings) != 1 or bindings[0]["HostIp"] != LOCAL_RUNTIME.host:
            raise InfraError("Unexpected Docker API port binding")
        return int(bindings[0]["HostPort"])


def register_in_environment(
    profile: Environment,
    root: Path,
    api_url: str,
    token: str,
    stream_id: str,
    settings: RuntimeSettings,
    runner: Runner,
    api_container: str | None,
) -> AgentResponse:
    """Call the installed SDK in the already provisioned application environment."""
    from sinapsis_infra.launch.services import registration_command, registration_result

    command = registration_command(stream_id, settings.agent_timeout)
    timeout = settings.agent_timeout * 2 + settings.ready_timeout
    if profile.backend == Backend.DOCKER:
        if not api_container:
            raise InfraError("Missing managed API container identity")
        with ExitStack() as stack:
            client = sdk_client(load_sdk(), int(timeout))
            stack.callback(client.close)
            runner.assert_daemon(client, compare_cli=True)
            if client.info().get("ID") != profile.daemon_id:
                raise InfraError("Docker daemon does not own the recorded runtime")
            container = client.containers.get(api_container)
            if container.attrs["Image"] != profile.artifact_id or container.status != "running":
                raise InfraError("Recorded API container does not match the application image")
            result = container.exec_run(
                list(command),
                environment={LOCAL_API_URL.var_name: api_url},
                workdir=LAUNCH.container_project,
                demux=True,
            )
            stdout, stderr = result.output
            return registration_result(result.exit_code, stdout or b"", stderr or b"")
    inherited = os.environ.copy()
    inherited.update({LOCAL_API_URL.var_name: api_url, LOCAL_ACCESS_TOKEN.var_name: token})
    process = subprocess.Popen(
        execution_args(profile, command),
        cwd=root,
        env=inherited,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=os.name != "nt",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop_process(process)
        raise InfraError("Timed out registering the local agent") from None
    except KeyboardInterrupt:
        stop_process(process)
        raise
    return registration_result(process.returncode, stdout, stderr)
