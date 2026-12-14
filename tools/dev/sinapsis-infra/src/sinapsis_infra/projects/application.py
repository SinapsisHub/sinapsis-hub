"""Translate selected examples into the existing infrastructure requests."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from sinapsis_infra.core.commands import Runner
from sinapsis_infra.projects.discovery import Project, project_metadata_paths
from sinapsis_infra.core.errors import MetadataError
from sinapsis_infra.core.protocol import DEFAULT_PROTOCOL, ProtocolExtra, protocol_requirement
from sinapsis_infra.projects.examples import Example
from sinapsis_infra.projects.metadata import PYPROJECT
from sinapsis_infra.provisioning.manager import InfrastructureManager
from sinapsis_infra.core.constants import AUTO
from sinapsis_infra.core.models import Acceleration, Backend, Capability, ProvisionRequest
from sinapsis_infra.provisioning.planner import resolve
from sinapsis_infra.provisioning.storage import safe_name


@dataclass(frozen=True, slots=True)
class Application:
    """Selected application and separately provisionable service requests."""

    project: Project
    example: Example
    request: ProvisionRequest
    services: tuple[tuple[str, ProvisionRequest], ...]


def application_request(
    project: Project,
    example: Example,
    request: ProvisionRequest,
    *,
    explicit_acceleration: bool = False,
    service_accelerators: tuple[tuple[str, Acceleration], ...] = (),
    llama_version: str | None = None,
    editable: bool = False,
    protocol: tuple[ProtocolExtra, ...] | None = None,
) -> Application:
    """Keep supporting services independent of application accelerator selection."""
    parts = (example.name, example.variant, "editable" if editable else None)
    alias = safe_name(request.name or "-".join(filter(None, parts)))
    backend = request.backend
    if backend == Backend.AUTO:
        backend = Backend.VENV if Backend.VENV in example.backends else Backend.DOCKER
    if editable and (
        project.revision is not None or backend != Backend.VENV or not request.packages_auto or request.base_only
    ):
        raise MetadataError("--editable requires local metadata discovery, a venv backend and a non-base example.")
    if editable and Path(project.path).name != PYPROJECT:
        raise MetadataError("--editable requires the selected project pyproject.toml.")
    selection = protocol if protocol is not None else example.protocol
    if selection is None and example.entrypoint and example.entrypoint.type == "agent":
        selection = DEFAULT_PROTOCOL
    protocol_requirements = (protocol_requirement(selection),) if selection is not None else ()
    requirements = tuple(dict.fromkeys((*request.example_requirements, *example.packages, *protocol_requirements)))
    metadata_paths = request.metadata_paths
    if request.packages_auto:
        metadata_paths = project_metadata_paths(project, (*request.packages, *requirements), metadata_paths)
    main = replace(
        request,
        name=alias,
        backend=backend,
        example_requirements=requirements,
        metadata_paths=metadata_paths,
        dependencies=tuple(dict.fromkeys((*request.dependencies, *example.dependencies))),
        acceleration=request.acceleration if explicit_acceleration else example.acceleration,
        supported_backends=example.backends,
        supported_accelerators=example.accelerators,
        requires_python=example.requires_python,
        editable_path=str(Path(project.path).resolve().parent) if editable else None,
    )
    overrides = dict(service_accelerators)
    if unknown := overrides.keys() - {service.name for service in example.services}:
        raise MetadataError(f"Unknown service accelerator override: {sorted(unknown)}")
    services: list[tuple[str, ProvisionRequest]] = []
    for service in example.services:
        if service.provider != "llama-cpp":
            raise MetadataError(f"No provisioner for service provider {service.provider!r}")
        version = llama_version or service.version
        # Upstream release tags include their own prefix; do not silently change it.
        services.append(
            (
                service.name,
                replace(
                    main,
                    name=safe_name(f"{alias}-{service.name}"),
                    packages=(),
                    example_requirements=(),
                    dependencies=(Capability.LLAMA_SERVER,),
                    acceleration=overrides.get(service.name, service.acceleration),
                    llama_version=version,
                    strict_llama_version=request.strict_llama_version or llama_version is not None,
                    cuda_version=AUTO,
                    base_only=False,
                    metadata_paths=(),
                    packages_auto=False,
                    requires_python=None,
                    editable_path=None,
                ),
            )
        )
    return Application(project, example, main, tuple(services))


def application_result(
    application: Application, runner: Runner, manager: InfrastructureManager | None = None
) -> dict[str, object]:
    """Resolve or provision existing profiles; never start a second orchestration engine."""
    if manager is None:
        plan = resolve(runner, application.request)
        main = {"fingerprint": plan.fingerprint, "plan": asdict(plan)}
        services = {name: asdict(resolve(runner, request)) for name, request in application.services}
    else:
        main = asdict(manager.provision(application.request))
        services = {name: asdict(manager.provision(request)) for name, request in application.services}
    return {
        **main,
        "entrypoint": asdict(application.example.entrypoint) if application.example.entrypoint else None,
        "config": application.example.config,
        "assets": application.example.assets,
        "example": application.example.name,
        "variant": application.example.variant,
        "source": application.project.path,
        "revision": application.project.revision,
        "services": services,
    }
