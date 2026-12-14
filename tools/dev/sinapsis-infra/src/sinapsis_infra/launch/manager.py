"""Select and supervise a local agent using the existing provisioner."""

import os
import re
import hmac
import uuid
import secrets
import signal
import socket
import sys
import tempfile
import time
import shutil
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

import pyperclip
from sinapsis.logging import sinapsis_logger
from sinapsis_contracts.common.paths import BaseApiPaths
from sinapsis_contracts.local_api.env_vars import (
    LOCAL_ACCESS_TOKEN,
    LOCAL_AGENT_START_TIMEOUT_SECONDS,
    LOCAL_ALLOWED_HOSTS,
    LOCAL_ALLOWED_ORIGINS,
    LOCAL_API_BIND_HOST,
    LOCAL_API_READY_FILE,
    LOCAL_HOST_PORT,
    LOCAL_ROUTER_READY_FILE,
    LOCAL_RUNTIME,
)
from sinapsis_contracts.local_api.runtime import AgentRegistration, ApiEndpoint, RouterEndpoints

from sinapsis_infra.core.commands import SubprocessRunner
from sinapsis_infra.core.errors import InfraError
from sinapsis_infra.core.models import Backend, Environment, ProvisionRequest
from sinapsis_infra.hardware.detection import detect_docker
from sinapsis_infra.launch.config import LAUNCH, RuntimeSettings
from sinapsis_infra.launch.processes import Docker, Native, register_in_environment
from sinapsis_infra.launch.services import Poll, check_running, health, origin, server_command, wait_health, wait_record
from sinapsis_infra.launch.state import (
    RunningRuntime,
    credential_proof,
    identity,
    publish_runtime,
    read_runtime,
    read_token,
    write_token,
)
from sinapsis_infra.projects.application import Application
from sinapsis_infra.projects.assets import input_names, project_input, stage, verify_staged_inputs
from sinapsis_infra.projects.examples import Example
from sinapsis_infra.projects.wheels import build_wheels, runtime_sources
from sinapsis_infra.provisioning.manager import InfrastructureManager
from sinapsis_infra.runtimes.llama_cpp.cache import cache_root
from sinapsis_infra.provisioning.storage import Store, safe_name
from sinapsis_infra.provisioning.backends.dispatch import verify_environment


def launch_request(request: ProvisionRequest, example: Example) -> ProvisionRequest:
    """Select a backend only for launch. Preserve plan/provision defaults."""
    if not example.entrypoint or example.entrypoint.type != "agent" or not example.config:
        raise InfraError("Launch requires an agent entrypoint and config")
    if request.base_only:
        raise InfraError("Launch needs a complete application environment")
    backend = request.backend
    if backend == Backend.AUTO:
        backend = Backend.VENV
        if Backend.VENV not in example.backends:
            backend = Backend.DOCKER
        elif sys.platform != "darwin" and Backend.DOCKER in example.backends:
            try:
                detect_docker(SubprocessRunner())
            except (OSError, InfraError):
                pass
            else:
                backend = Backend.DOCKER
    deps = ("sinapsis-api>=1,<2", "sinapsis-sdk>=1.0.1,<2")
    return replace(request, backend=backend, example_requirements=(*request.example_requirements, *deps))


def prepare_application(
    application: Application,
    manager: InfrastructureManager,
    sdk: Path | None,
    local_wheel: bool,
    sources: tuple[Path, ...] = (),
) -> Application:
    """Attach real project inputs and explicitly built wheels to the existing planner."""
    project = project_input(application.project, manager.store.root / "projects")
    selected = (*sources, *(runtime_sources(sdk) if sdk else ()))
    if local_wheel:
        if application.project.revision is not None or application.request.editable_path:
            raise InfraError("--local-wheel requires a local, non-editable example")
        selected = (*selected, project.parent)
    wheels = build_wheels(manager.runner, selected, manager.store.root) if selected else ()
    return replace(application, request=replace(application.request, project_file=str(project), local_wheels=wheels))


def copy_token(token: str, directory: Path) -> bool:
    """Use the existing clipboard dependency, with a private-file fallback."""
    try:
        pyperclip.copy(token)
        if hmac.compare_digest(pyperclip.paste(), token):
            sinapsis_logger.info("Local access token copied to clipboard. Clear it after connecting.")
            return True
    except (pyperclip.PyperclipException, OSError):
        pass
    sinapsis_logger.warning("Clipboard unavailable. Copy the token from {}", directory / LAUNCH.token_file)
    return False


def app_environment(example: Example) -> dict[str, str]:
    """Only declared application environment variables are sent to Docker."""
    result = {}
    for name in example.environment:
        if (
            not re.fullmatch(r"[A-Z][A-Z0-9_]*", name)
            or name.startswith(("SINAPSIS_API_", "SINAPSIS_INFRA_", "PYTHON", "UV_", "LD_", "DYLD_"))
            or name in {"PATH", "HOME"}
        ):
            raise InfraError("Invalid or reserved application environment variable declaration")
        if not os.environ.get(name):
            raise InfraError(f"Set required application environment variable {name}")
        result[name] = os.environ[name]
    return result


def inference_port(settings: RuntimeSettings) -> int:
    """Select an ephemeral candidate for external binaries lacking inherited sockets.

    The binary must successfully bind it and pass readiness; unlike the API and
    router, llama-server cannot receive a pre-bound socket from this launcher.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind((LOCAL_RUNTIME.host, settings.inference_port))
        except OSError as exc:
            raise InfraError("Requested native inference port is already in use") from exc
        return int(listener.getsockname()[1])


def report(
    record: RunningRuntime, token: str, directory: Path, settings: RuntimeSettings, *, copy: bool = True
) -> None:
    """Report non-secret connection details and copy credentials separately."""
    sinapsis_logger.info("Agent {} ready. Local API URL: {}{}/", record.agent_id, record.api_url, BaseApiPaths.api)
    if settings.studio_url:
        sinapsis_logger.info("Open {} and connect in Local mode.", settings.studio_url)
    for container in record.containers:
        sinapsis_logger.info("{}: {} ({})", container.role, container.name, container.id[:12])
    sinapsis_logger.info("Manage runtime: sinx-infra stop {} | sinx-infra token {}", directory.name, directory.name)
    if copy:
        copy_token(token, directory)


def provision(stack: ExitStack, manager: InfrastructureManager, request: ProvisionRequest) -> Environment:
    """Reuse the provisioner and retain all resource leases while running."""
    profile = manager.provision(request).environment
    stack.enter_context(manager.store.in_use(profile.fingerprint))
    if profile.plan.native_server:
        executable = Path(profile.plan.native_server).resolve()
        cache = cache_root().resolve()
        if executable.is_relative_to(cache) and len(executable.relative_to(cache).parts) >= 3:
            stack.enter_context(Store(cache).in_use(executable.relative_to(cache).parts[0]))
    return profile


@dataclass(frozen=True, slots=True)
class StartedRuntime:
    """Actual runtime state and owned process handles."""

    record: RunningRuntime
    active: dict[str, Poll]


def start_runtime(
    stack: ExitStack,
    manager: InfrastructureManager,
    application: Application,
    settings: RuntimeSettings,
    directory: Path,
    files: Path,
    request_id: str,
    app_env: dict[str, str],
    token: str,
    owner_id: str,
) -> StartedRuntime:
    """Start isolated services and register only after authenticated readiness."""
    verify_staged_inputs(application.example, files)
    main = provision(stack, manager, application.request)
    services = {name: provision(stack, manager, request) for name, request in application.services}
    docker = main.backend == Backend.DOCKER
    runtime = (
        Docker(
            stack,
            files,
            manager.runner,
            settings,
            input_names(application.example),
            runtime_name=directory.name,
            owner_id=owner_id,
        )
        if docker
        else Native(stack, files)
    )
    common = {
        "SINAPSIS_TELEMETRY": "0",
        LOCAL_AGENT_START_TIMEOUT_SECONDS.var_name: str(settings.agent_timeout),
        "EXCLUDE_PRE_INIT_HOOKS": '["sinapsis_core_ui", "sinapsis_rmq"]',
        "EXCLUDE_AGENT_DECORATORS": '["sinapsis_core_ui"]',
        "NO_PROXY": f"localhost,{LOCAL_RUNTIME.host}",
        "no_proxy": f"localhost,{LOCAL_RUNTIME.host}",
    }
    router_env = common | settings.router_env() | app_env
    if not docker:
        router_env[LOCAL_ROUTER_READY_FILE.var_name] = str(directory / LAUNCH.router_ready)
    else:
        router_env[LOCAL_ROUTER_READY_FILE.var_name] = ""
    active: dict[str, Poll] = {
        LAUNCH.router: runtime.spawn(main, ("python", "-m", LAUNCH.router_module), router_env, LAUNCH.router)
    }
    if docker:
        router_endpoints = settings.router_endpoints
        stream_id = None
    else:
        ready = wait_record(directory / LAUNCH.router_ready, RouterEndpoints, active, settings.ready_timeout)
        router_endpoints = (ready.api_endpoint, ready.agent_endpoint, ready.stream_endpoint)
        stream_id = ready.stream_id
    overrides: dict[str, str] = {}
    health_urls: list[str] = []
    for service in application.example.services:
        server = services[service.name]
        port = settings.inference_port if docker else inference_port(settings)
        if port in {int(endpoint.rsplit(":", 1)[1]) for endpoint in router_endpoints} or (
            docker and port == settings.internal_api_port
        ):
            raise InfraError("Inference service port conflicts with another runtime service")
        if not service.endpoint_attribute and not settings.inference_port:
            raise InfraError(
                "Automatic inference ports require a declared endpoint attribute; configure an explicit inference port otherwise"
            )
        service_origin = origin(port)
        if service.endpoint_attribute:
            if service.endpoint_attribute in overrides:
                raise InfraError("Multiple services target the same template attribute")
            overrides[service.endpoint_attribute] = service_origin + service.endpoint_path
        health_urls.append(service_origin + LAUNCH.service_health_path)
        active[service.name] = runtime.spawn(
            server, server_command(service, server.plan.acceleration, port, settings), {}, service.name
        )
    agent_id = str(uuid.uuid4())
    config = input_names(application.example)[0]
    config_path = str(PurePosixPath(LAUNCH.container_project, config)) if docker else str(files / config)
    registration = AgentRegistration(
        config=config_path,
        agent_id=agent_id,
        template_attribute_overrides=overrides,
        service_health_urls=tuple(health_urls),
    )
    registration_path = files / LAUNCH.registration_file
    with registration_path.open("x", encoding="utf-8") as stream:
        stream.write(registration.model_dump_json())
    api_env = (
        common
        | settings.router_env(router_endpoints)
        | {
            LOCAL_ACCESS_TOKEN.var_name: token,
            LOCAL_ALLOWED_ORIGINS.var_name: settings.origins,
            LOCAL_ALLOWED_HOSTS.var_name: settings.allowed_hosts,
            LOCAL_HOST_PORT.var_name: str(settings.internal_api_port if docker else settings.api_port),
            LOCAL_API_BIND_HOST.var_name: LOCAL_RUNTIME.container_bind_host if docker else LOCAL_RUNTIME.host,
            LOCAL_API_READY_FILE.var_name: "" if docker else str(directory / LAUNCH.api_ready),
        }
    )
    active[LAUNCH.api] = runtime.spawn(main, ("python", "-m", LAUNCH.api_module), api_env, LAUNCH.api)
    if isinstance(runtime, Docker):
        host_port = runtime.published_port()
        internal_url = origin(settings.internal_api_port)
        api_container = runtime.api_container.id
    else:
        host_port = wait_record(directory / LAUNCH.api_ready, ApiEndpoint, active, settings.ready_timeout).port
        internal_url = origin(host_port)
        api_container = None
    api_url = origin(host_port)
    observed = wait_health(api_url, token, active, settings.ready_timeout)
    if stream_id is not None and observed.stream_id != stream_id:
        raise InfraError("Local API is connected to a different router")
    sinapsis_logger.info("Loading agent and supporting services; first use may download a model.")
    try:
        result = register_in_environment(
            main, files, internal_url, token, observed.stream_id, settings, manager.runner, api_container
        )
    except InfraError as exc:
        if isinstance(runtime, Docker) and runtime.router is not None:
            from sinapsis_infra.launch.processes import failure_detail

            detail = failure_detail(runtime.router, LAUNCH.router)
            if detail:
                raise InfraError(f"{exc} | router: {detail}") from None
        raise
    check_running(active)
    if result.agent_id != agent_id or result.stream_id != observed.stream_id:
        raise InfraError("SDK returned an unexpected agent or router identity")
    record = RunningRuntime(
        identity=request_id,
        profile=main.fingerprint,
        backend=main.backend,
        service_profiles=tuple(item.fingerprint for item in services.values()),
        api_url=api_url,
        stream_id=observed.stream_id,
        agent_id=agent_id,
        credential_proof=credential_proof(token, app_env),
        api_container=api_container,
        daemon_id=main.daemon_id,
        owner_id=owner_id,
        example=application.example.name,
        variant=application.example.variant,
        containers=tuple(runtime.containers) if docker else (),
    )
    return StartedRuntime(record, active)


def reuse(
    record: RunningRuntime,
    manager: InfrastructureManager,
    settings: RuntimeSettings,
    directory: Path,
    request_id: str,
    app_env: dict[str, str],
    *,
    copy: bool = True,
) -> dict[str, object]:
    """Attach to a healthy compatible runtime without acquiring ownership."""
    token = read_token(directory)
    if record.identity != request_id or not hmac.compare_digest(
        record.credential_proof, credential_proof(token, app_env)
    ):
        raise InfraError("An incompatible runtime is already registered. Stop its owner or use --new-env.")
    observed = health(record.api_url, token)
    if observed is None or observed.stream_id != record.stream_id:
        raise InfraError(
            "Recorded runtime is not healthy. Stop or inspect it before relaunching; use --new-env for isolation."
        )
    main = manager.store.existing(record.profile)
    if main is None or main.backend != record.backend or main.daemon_id != record.daemon_id:
        raise InfraError("Running runtime no longer matches its provisioned environment")
    with ExitStack() as leases:
        leases.enter_context(manager.store.in_use(main.fingerprint))
        verify_environment(manager.runner, manager.store, main)
        for fingerprint in record.service_profiles:
            service = manager.store.existing(fingerprint)
            if service is None:
                raise InfraError("Running runtime's supporting environment is missing")
            leases.enter_context(manager.store.in_use(fingerprint))
            verify_environment(manager.runner, manager.store, service)
        internal_url = origin(settings.internal_api_port) if record.backend == Backend.DOCKER else record.api_url
        result = register_in_environment(
            main,
            directory / LAUNCH.project_directory,
            internal_url,
            token,
            record.stream_id,
            settings,
            manager.runner,
            record.api_container,
        )
    if result.agent_id != record.agent_id or result.stream_id != record.stream_id:
        raise InfraError("Existing runtime returned an unexpected agent identity")
    sinapsis_logger.info("Reusing the running application environment; original launcher retains ownership.")
    report(record, token, directory, settings, copy=copy)
    return runtime_result(directory, record, reused=True)


def runtime_result(directory: Path, record: RunningRuntime, *, reused: bool) -> dict[str, object]:
    """Expose only non-secret connection and container details."""
    return {
        "runtime": directory.name,
        "reused": reused,
        "api_url": record.api_url,
        "agent_id": record.agent_id,
        "containers": [item.model_dump(mode="json") for item in record.containers],
    }


def runtime_name(application: Application, new_env: bool) -> str:
    """Use a stable alias unless isolation is explicitly requested."""
    name = safe_name(application.request.name or application.example.name)
    return safe_name(f"{name[:60]}-{uuid.uuid4().hex}") if new_env else name


def launch(
    application: Application,
    manager: InfrastructureManager,
    *,
    new_env: bool = False,
    sdk: Path | None = None,
    local_wheel: bool = False,
    sources: tuple[Path, ...] = (),
    owner_id: str | None = None,
    copy: bool = True,
    name_override: str | None = None,
) -> dict[str, object]:
    """Reuse a compatible runtime by default, otherwise supervise only owned services."""
    settings = RuntimeSettings.from_env(application.request.backend)
    app_env = app_environment(application.example)
    from sinapsis_infra.launch.control import private_directory, stop_requested

    name = safe_name(name_override) if name_override else runtime_name(application, new_env)
    owner_id = owner_id or uuid.uuid4().hex
    directory = private_directory(manager.store.root, name, create=True)
    lifecycle = Store(directory)
    owner = ExitStack()
    started = None
    with owner:

        def interrupt(*_: object) -> None:
            raise KeyboardInterrupt

        owner.callback(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, interrupt))
        try:
            with lifecycle.locked(), tempfile.TemporaryDirectory(prefix="sinx-inputs-") as temporary:
                staged = Path(temporary) / LAUNCH.project_directory
                stage(application.project, application.example, manager.store.root / "assets", staged)
                verify_staged_inputs(application.example, staged)
                # Do not build wheels or resolve infrastructure until all declared files exist.
                if not application.request.project_file or sdk or local_wheel or sources:
                    application = prepare_application(application, manager, sdk, local_wheel, sources)
                request_id = identity(application, settings, staged)
                if record := read_runtime(directory):
                    if application.request.refresh:
                        raise InfraError("Stop the existing runtime before refreshing, or use --new-env")
                    return reuse(record, manager, settings, directory, request_id, app_env, copy=copy)
                files = directory / LAUNCH.project_directory
                if files.exists() or (directory / LAUNCH.token_file).exists():
                    raise InfraError(
                        "Incomplete prior launch state; inspect its owner before removing it or use --new-env"
                    )

                # Cleanup is registered before provisioning or starting any service.
                def remove_inputs() -> None:
                    shutil.rmtree(files, ignore_errors=True)
                    for filename in (
                        LAUNCH.token_file,
                        LAUNCH.router_ready,
                        LAUNCH.api_ready,
                        LAUNCH.stop_file,
                        LAUNCH.ready_file,
                    ):
                        (directory / filename).unlink(missing_ok=True)

                owner.callback(remove_inputs)
                shutil.copytree(staged, files)
                token = secrets.token_urlsafe(LAUNCH.token_bytes)
                write_token(directory, token)
                started = start_runtime(
                    owner, manager, application, settings, directory, files, request_id, app_env, token, owner_id
                )
                publish_runtime(directory, started.record)
                report(started.record, token, directory, settings, copy=copy)
            sinapsis_logger.info("Ctrl+C stops this owned runtime; subsequent launch commands reuse it.")
            while not stop_requested(directory, owner_id):
                check_running(started.active)
                time.sleep(LAUNCH.poll_interval)
            sinapsis_logger.info("Stopping runtime {}", name)
            return {"stopped": name}
        except KeyboardInterrupt:
            return {"stopped": application.example.name}
    return {}
