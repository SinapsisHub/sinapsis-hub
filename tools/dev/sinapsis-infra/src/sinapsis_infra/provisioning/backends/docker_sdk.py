"""Docker Engine SDK transport, retaining Buildx for its extended build API.

The provisioning command boundary predates this transport. Only the small,
explicit set of Engine operations used by that boundary is translated here;
this is not a general-purpose Docker CLI emulator.
"""

import importlib
import json
import os
import re
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Protocol, cast

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import CommandResult, Runner, SubprocessRunner, checked
from sinapsis_infra.core.constants import DOCKER, PROBE_TIMEOUT, PROFILE_LABEL
from sinapsis_infra.core.errors import CommandError


class Image(Protocol):
    """SDK image surface used by the transport."""

    @property
    def id(self) -> str: ...

    @property
    def attrs(self) -> dict[str, object]: ...

    def tag(self, repository: str, tag: str | None = None) -> bool: ...


class Images(Protocol):
    """SDK image operations required by provisioning."""

    def get(self, name: str) -> Image: ...

    def pull(self, repository: str, *, platform: str) -> Image: ...

    def remove(self, image: str, *, force: bool = False) -> None: ...


class Container(Protocol):
    """SDK container lifecycle surface."""

    def start(self) -> None: ...

    def wait(self, *, timeout: int) -> dict[str, object]: ...

    def logs(self, *, stdout: bool, stderr: bool) -> bytes: ...

    def remove(self, *, force: bool, v: bool) -> None: ...


class Containers(Protocol):
    """SDK container creation surface."""

    def create(self, image: str, command: list[str], **kwargs: object) -> Container: ...


class Client(Protocol):
    """Subset of DockerClient; isolates untyped third-party code."""

    @property
    def images(self) -> Images: ...

    @property
    def containers(self) -> Containers: ...

    def info(self) -> dict[str, object]: ...

    def close(self) -> None: ...


def load_sdk() -> ModuleType:
    """Import Docker lazily so native execution never connects to Docker."""
    try:
        return importlib.import_module("docker")
    except ImportError as exc:
        raise CommandError("Docker SDK unavailable; install sinapsis-infra with its dependencies.") from exc


def sdk_client(sdk: ModuleType, timeout: int) -> Client:
    """Use SDK 7.2 context support, including Docker Desktop's socket."""
    if os.environ.get("DOCKER_HOST") and os.environ.get("DOCKER_CONTEXT"):
        raise CommandError("Set only one of DOCKER_HOST and DOCKER_CONTEXT to avoid daemon ambiguity.")
    return cast(Client, sdk.from_env(timeout=timeout, use_context=True))


def success(value: str = "") -> CommandResult:
    """Return a successful transport result."""
    return CommandResult(0, value, "")


def image_label(image: Image) -> str:
    """Read the managed profile label without depending on CLI formatting."""
    config = image.attrs.get("Config")
    if not isinstance(config, dict):
        return ""
    labels = cast(dict[str, object], config).get("Labels")
    if not isinstance(labels, dict):
        return ""
    value = cast(dict[str, object], labels).get(PROFILE_LABEL)
    return value if isinstance(value, str) else ""


def image_operation(client: Client, args: tuple[str, ...]) -> CommandResult:
    """Inspect or remove exactly the image specified by the provisioning layer."""
    if args[:2] == ("image", "inspect"):
        image = client.images.get(args[-1])
        if len(args) == 3:
            return success(image.id)
        if len(args) == 5 and args[2] == "--format":
            if args[3] == "{{.Id}}":
                return success(image.id)
            if args[3] == '{{index .Config.Labels "' + PROFILE_LABEL + '"}}':
                return success(image_label(image))
    if len(args) == 3 and args[:2] == ("image", "rm"):
        client.images.remove(args[2], force=False)
        return success()
    raise CommandError(f"Unsupported Docker image operation: {args[:2]}")


def container_options(args: tuple[str, ...], sdk: ModuleType) -> tuple[str, list[str], dict[str, object]]:
    """Translate the fixed noninteractive, network-isolated probe invocation."""
    options: dict[str, object] = {"network_mode": "none", "auto_remove": False}
    index = 1
    while index < len(args) and args[index].startswith("--"):
        flag = args[index]
        index += 1
        if flag in ("--rm", "--pull=never", "--network=none"):
            continue
        if flag in ("--platform", "--gpus") and index < len(args):
            value = args[index]
            index += 1
            if flag == "--platform" and re.fullmatch(r"linux/(amd64|arm64)", value):
                options["platform"] = value
                continue
            if flag == "--gpus" and value == "all":
                options["device_requests"] = [
                    sdk.types.DeviceRequest(driver="nvidia", count=-1, capabilities=[["gpu"]])
                ]
                continue
        raise CommandError(f"Unsupported Docker probe option: {flag}")
    if index + 1 >= len(args):
        raise CommandError("Docker probe requires an image and command.")
    return args[index], list(args[index + 1 :]), options


def run_probe(client: Client, sdk: ModuleType, args: tuple[str, ...], timeout: int) -> CommandResult:
    """Run a local image without pulling; preserve stdout/stderr and clean up."""
    image, command, options = container_options(args, sdk)
    container = client.containers.create(image, command, **options)
    try:
        container.start()
        status = container.wait(timeout=timeout).get("StatusCode")
        if not isinstance(status, int):
            raise CommandError("Docker did not return a container exit status.")
        stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
        stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
        return CommandResult(status, stdout, stderr)
    finally:
        try:
            container.remove(force=True, v=True)
        except (
            sdk.errors.DockerException,
            importlib.import_module("requests.exceptions").RequestException,
            OSError,
        ) as exc:
            sinapsis_logger.warning("Could not remove verification container: {}", exc)


def engine_operation(client: Client, sdk: ModuleType, args: tuple[str, ...], timeout: int) -> CommandResult:
    """Dispatch the supported Docker Engine operations through the SDK."""
    if args == ("info", "--format", "{{json .}}"):
        return success(json.dumps(client.info()))
    if args[:1] == ("image",):
        return image_operation(client, args)
    if len(args) == 4 and args[:2] == ("pull", "--platform"):
        client.images.pull(args[3], platform=args[2])
        return success()
    if len(args) == 3 and args[0] == "tag":
        repository, separator, tag = args[2].rpartition(":")
        if not separator or not client.images.get(args[1]).tag(repository, tag):
            raise CommandError(f"Could not tag managed image {args[2]}.")
        return success()
    if args[:1] == ("run",):
        return run_probe(client, sdk, args, timeout)
    raise CommandError(f"Unsupported Docker Engine operation: {args[:2]}")


class DockerSDKRunner:
    """Default production transport: SDK for Engine, subprocess for Buildx and native tools."""

    def __init__(
        self,
        subprocess_runner: Runner | None = None,
        client_factory: Callable[[ModuleType, int], Client] = sdk_client,
        sdk_loader: Callable[[], ModuleType] = load_sdk,
    ) -> None:
        """Inject process and SDK boundaries for offline tests."""
        self.subprocess = subprocess_runner or SubprocessRunner()
        self.client_factory = client_factory
        self.sdk_loader = sdk_loader
        self.daemon_id: str | None = None

    def assert_daemon(self, client: Client, *, compare_cli: bool = False) -> None:
        """Reject changes or mismatches between SDK and Buildx daemon identity."""
        identity = client.info().get("ID")
        if not isinstance(identity, str) or not identity:
            raise CommandError("Docker Engine did not report a daemon identity.")
        if self.daemon_id is not None and self.daemon_id != identity:
            raise CommandError("Docker daemon changed during the operation; retry.")
        if compare_cli or self.daemon_id is None:
            raw = checked(self.subprocess, (DOCKER, "info", "--format", "{{json .}}"))
            try:
                data: object = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise CommandError("Docker CLI returned invalid daemon information.") from exc
            if not isinstance(data, dict) or cast(dict[str, object], data).get("ID") != identity:
                raise CommandError("Docker SDK and CLI target different daemons; check Docker context.")
        self.daemon_id = identity

    def engine(self, args: tuple[str, ...], timeout: int, *, compare_cli: bool = False) -> CommandResult:
        """Open and close an SDK session, translating known transport failures."""
        sdk = self.sdk_loader()
        request_errors = importlib.import_module("requests.exceptions")
        try:
            client = self.client_factory(sdk, timeout)
            try:
                self.assert_daemon(client, compare_cli=compare_cli)
                return success() if compare_cli else engine_operation(client, sdk, args, timeout)
            finally:
                try:
                    client.close()
                except (sdk.errors.DockerException, request_errors.RequestException, OSError) as exc:
                    sinapsis_logger.warning("Could not close Docker SDK session: {}", exc)
        except sdk.errors.ImageNotFound as exc:
            sinapsis_logger.debug("Docker image unavailable: {}", exc)
            if args[:2] == ("image", "inspect"):
                return CommandResult(1, "", f"No such image: {args[-1]}")
            raise CommandError(f"Docker image unavailable: {exc}") from exc
        except (sdk.errors.DockerException, request_errors.RequestException, OSError) as exc:
            raise CommandError(f"Docker SDK operation {args[:2]} failed: {exc}") from exc

    def run(
        self,
        args: tuple[str, ...],
        *,
        timeout: int = PROBE_TIMEOUT,
        live: bool = False,
        environment: Mapping[str, str | None] | None = None,
    ) -> CommandResult:
        """Route engine requests to SDK and retain Buildx-only capabilities."""
        if not args or args[0] != DOCKER:
            if environment is not None:
                return self.subprocess.run(args, timeout=timeout, live=live, environment=environment)
            return self.subprocess.run(args, timeout=timeout, live=live)
        operation = args[1:]
        if environment is not None and operation[:1] != ("buildx",):
            raise CommandError("Docker environment overrides are supported only by Buildx.")
        if operation == ("context", "show"):
            return self.subprocess.run(args, timeout=timeout, live=live)
        if operation[:1] == ("buildx",):
            self.engine(operation, timeout, compare_cli=True)
            if environment is not None:
                return self.subprocess.run(args, timeout=timeout, live=live, environment=environment)
            return self.subprocess.run(args, timeout=timeout, live=live)
        return self.engine(operation, timeout)
