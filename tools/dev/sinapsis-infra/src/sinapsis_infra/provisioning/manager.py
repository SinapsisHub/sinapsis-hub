"""Application service coordinating resolution, caching and provisioning."""

from dataclasses import dataclass, replace

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.provisioning.backends.dispatch import verify_environment
from sinapsis_infra.provisioning.backends.docker import inspect_image, provision_docker
from sinapsis_infra.provisioning.backends.venv import provision_venv
from sinapsis_infra.core.commands import Runner
from sinapsis_infra.core.constants import DOCKER
from sinapsis_infra.core.errors import InfraError, StateError
from sinapsis_infra.core.models import Acceleration, Backend, Environment, ProvisionPlan, ProvisionRequest
from sinapsis_infra.hardware.detection import detect_docker, detect_nvidia
from sinapsis_infra.provisioning.planner import recipe_identity, resolve, validate_request
from sinapsis_infra.provisioning.request_cache import cached_profile, remember, request_key
from sinapsis_infra.provisioning.storage import Store, safe_name


@dataclass(frozen=True, slots=True)
class ProvisionOutcome:
    """Provisioned environment with its alias and cache status."""

    name: str
    reused: bool
    environment: Environment


class InfrastructureManager:
    """Public application service; backends never parse CLI arguments."""

    def __init__(self, runner: Runner, store: Store) -> None:
        """Inject command execution and local state storage."""
        self.runner = runner
        self.store = store

    def provision(self, request: ProvisionRequest) -> ProvisionOutcome:
        """Resolve, verify and publish an environment under a local alias."""
        if request.name is not None:
            safe_name(request.name)
        backend = request.backend
        if backend == Backend.AUTO:
            backend = Backend.VENV if Backend.VENV in request.supported_backends else Backend.DOCKER
        if backend == Backend.DOCKER:
            return self.provision_docker_request(replace(request, backend=backend))
        plan = resolve(self.runner, replace(request, native_state_root=str(self.store.root)))
        name = safe_name(request.name or plan.fingerprint)
        with self.store.locked():
            existing = self.reusable_environment(plan.fingerprint)
            if existing is not None:
                self.store.register(name, existing)
                return ProvisionOutcome(name, True, existing)
            environment = provision_venv(self.runner, self.store, plan)
            self.store.register(name, environment)
            sinapsis_logger.info("Provisioned {}: {}", name, environment.artifact)
            return ProvisionOutcome(name, False, environment)

    def provision_docker_request(self, request: ProvisionRequest) -> ProvisionOutcome:
        """Reuse a compatible resolved plan before upstream image or uv resolution."""
        validate_request(request)
        if Backend.DOCKER not in request.supported_backends:
            raise StateError("Project does not support Docker")
        daemon = detect_docker(self.runner)
        key = request_key(request, daemon)
        with self.store.locked():
            cached = None if request.refresh else cached_profile(self.store, key)
            if cached is not None and (
                cached.backend != Backend.DOCKER
                or cached.daemon_id != daemon.daemon_id
                or cached.plan.target != daemon.target
            ):
                cached = None
            if cached is not None and recipe_identity(cached.plan).fingerprint != cached.fingerprint:
                cached = None
            if cached is not None:
                # A missing image is rebuilt from the same resolved plan. A replaced
                # tag is not a cache miss: it must never silently select another image.
                image = inspect_image(self.runner, cached.artifact)
                if image is not None and image != cached.artifact_id:
                    raise StateError("Cached image tag changed; inspect the image before provisioning")
                if not self.compatible_cuda(cached.plan, image):
                    cached = None
            if cached is not None:
                plan = cached.plan
                sinapsis_logger.info("Reusing resolved infrastructure profile {}", cached.fingerprint)
            else:
                plan = resolve(self.runner, replace(request, native_state_root=str(self.store.root)))
            name = safe_name(request.name or plan.fingerprint)
            environment, reused = self.provision_docker_plan(plan, request.no_build)
            if environment.daemon_id != daemon.daemon_id:
                raise StateError("Docker daemon changed during provisioning; retry")
            self.store.register(name, environment)
            remember(self.store, key, environment)
            sinapsis_logger.info("{} {}: {}", "Reused" if reused else "Provisioned", name, environment.artifact)
            return ProvisionOutcome(name, reused, environment)

    def compatible_cuda(self, plan: ProvisionPlan, image: str | None) -> bool:
        """Probe the actual daemon's GPU architectures without pulling an image."""
        if plan.acceleration != Acceleration.CUDA or not plan.cuda_architectures:
            return True
        if image is None and plan.python_image:
            image = inspect_image(self.runner, plan.python_image)
        if image is None:
            return False
        prefix = (
            DOCKER,
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--platform",
            plan.target.platform,
            "--gpus",
            "all",
            image,
        )
        gpus = detect_nvidia(self.runner, prefix)
        architectures = {gpu.compute_capability.replace(".", "") for gpu in gpus if gpu.compute_capability}
        if not gpus or any(not gpu.compute_capability for gpu in gpus):
            return False
        return architectures.issubset(plan.cuda_architectures)

    def provision_docker_plan(self, plan: ProvisionPlan, no_build: bool) -> tuple[Environment, bool]:
        """Materialize the resolved project from its immutable local wheel cache."""
        if plan.project_lock is not None:
            return provision_docker(self.runner, plan, no_build, wheel_root=self.store.root)
        return provision_docker(self.runner, plan, no_build)

    def reusable_environment(self, fingerprint: str) -> Environment | None:
        """Invalidate deleted environments, but preserve artifacts on probe failure."""
        path = self.store.venv_path(fingerprint)
        try:
            existing = self.store.existing(fingerprint)
        except (InfraError, OSError, ValueError, TypeError) as exc:
            if path.exists() or path.is_symlink() or self.store.active(fingerprint):
                raise
            sinapsis_logger.warning("Discarding stale profile {}: {}", fingerprint, exc)
            self.store.invalidate(fingerprint)
            return None
        if existing is None:
            return None
        if self.store.missing_venv(existing):
            if self.store.active(fingerprint):
                raise StateError(f"Missing venv still has active usage markers: {path}")
            sinapsis_logger.warning("Recreating missing managed venv: {}", path)
            self.store.invalidate(fingerprint)
            return None
        try:
            verify_environment(self.runner, self.store, existing)
        except (InfraError, OSError) as exc:
            raise StateError(
                f"Cached environment failed verification: {path}. {exc}. "
                "Inspect it or use sinx-infra cache clean --venvs to preview cleanup."
            ) from exc
        return existing
