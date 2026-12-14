"""Docker image provisioning, caching and verification."""

import re
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner, checked, probe
from sinapsis_infra.core.constants import BUILD_TIMEOUT, DOCKER, IMAGE_REPOSITORY, MANIFEST_FILE, PROFILE_LABEL, UV
from sinapsis_infra.core.errors import CommandError, StateError
from sinapsis_infra.core.models import Acceleration, Backend, Environment, ProvisionPlan, Verification
from sinapsis_infra.hardware.detection import detect_docker
from sinapsis_infra.provisioning.planner import base_profile
from sinapsis_infra.provisioning.indexes import plan_indexes, registry_command
from sinapsis_infra.provisioning.project_lock import write_project
from sinapsis_infra.provisioning.recipes import BASE_TAG, docker_recipe, write_lock_files
from sinapsis_infra.provisioning.storage import atomic_json
from sinapsis_infra.provisioning.verification import cuda_driver_probe, verify_runtime
from sinapsis_infra.runtimes.llama_cpp.native import prepare_native
from sinapsis_infra.runtimes.spec import incompatible


def image_tag(plan: ProvisionPlan) -> str:
    """Use the full profile fingerprint, not a mutable version alias."""
    if plan.image_repository is not None:
        return f"{application_alias(plan)}-{plan.fingerprint}"
    return f"{IMAGE_REPOSITORY}:py{plan.python.replace('.', '')}-{plan.acceleration}-{plan.fingerprint}"


def application_alias(plan: ProvisionPlan) -> str:
    """A convenience tag only; never use it to select a cached environment."""
    name = plan.image_repository
    if not name or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise StateError("Invalid application image repository")
    accelerator = plan.acceleration.value
    if plan.acceleration == Acceleration.CUDA:
        if not plan.cuda_version:
            raise StateError("CUDA image lacks a runtime version")
        accelerator += plan.cuda_version.replace(".", "")
    return f"{name}:{accelerator}"


def tag_application(runner: Runner, plan: ProvisionPlan, image: str) -> None:
    """Do not overwrite unrelated user images with a convenience alias."""
    if plan.image_repository is None:
        return
    alias = application_alias(plan)
    existing = inspect_image(runner, alias)
    if existing == image:
        return
    if existing is not None:
        template = '{{index .Config.Labels "' + PROFILE_LABEL + '"}}'
        label = checked(runner, (DOCKER, "image", "inspect", "--format", template, existing))
        if not re.fullmatch(r"[a-f0-9]{64}", label):
            sinapsis_logger.warning("Not replacing unmanaged image tag {}", alias)
            return
    checked(runner, (DOCKER, "tag", image, alias))


def preflight_docker_gpu(runner: Runner, plan: ProvisionPlan) -> None:
    """Test passthrough in the small foundation before building a heavyweight image."""
    if plan.acceleration != Acceleration.CUDA:
        return
    if not plan.python_image:
        raise StateError("GPU plan lacks its foundation image")
    try:
        checked(
            runner,
            (
                DOCKER,
                "run",
                "--rm",
                "--network=none",
                "--platform",
                plan.target.platform,
                "--gpus",
                "all",
                plan.python_image,
                "python",
                "-I",
                "-c",
                cuda_driver_probe(plan.cuda_version),
            ),
            timeout=BUILD_TIMEOUT,
        )
    except CommandError as exc:
        raise incompatible(f"Docker cannot access the required CUDA driver/device: {exc}") from exc


def inspect_image(runner: Runner, tag: str) -> str | None:
    """Return a locally available image ID; distinguish absence from daemon errors."""
    result = runner.run((DOCKER, "image", "inspect", "--format", "{{.Id}}", tag))
    if result.returncode == 0:
        return result.stdout.strip()
    if "no such image" in result.stderr.lower() or "no such object" in result.stderr.lower():
        sinapsis_logger.debug("Local image not found: {}", tag)
        return None
    raise CommandError(f"Cannot inspect Docker image {tag}: {result.stderr.strip()}")


def check_image_label(runner: Runner, image: str, plan: ProvisionPlan) -> None:
    """Reject images that do not carry the expected infrastructure identity."""
    template = '{{index .Config.Labels "' + PROFILE_LABEL + '"}}'
    value = checked(runner, (DOCKER, "image", "inspect", "--format", template, image))
    if value != plan.fingerprint:
        raise StateError(f"Image {image} is not the expected managed profile.")


def verify_image(runner: Runner, image: str, plan: ProvisionPlan) -> Verification:
    """Smoke-test an existing image without network access or pulling another image."""
    check_image_label(runner, image, plan)
    gpu = ("--gpus", "all") if plan.acceleration == Acceleration.CUDA else ()
    prefix = (DOCKER, "run", "--rm", "--pull=never", "--network=none", "--platform", plan.target.platform, *gpu, image)
    return verify_runtime(runner, prefix, "python", UV, plan)


def build_image(
    runner: Runner, plan: ProvisionPlan, staging: str, base: str | None = None, *, wheel_root: Path | None = None
) -> None:
    """Build a base or application layer from resolved, hash-pinned inputs."""
    if not plan.python_image or not plan.uv_image:
        raise StateError("Docker plan lacks pinned base image inputs")
    # Every Docker context has a daemon-backed builder. Build and load both
    # layers there, rather than using a selected builder from another context.
    builder = checked(runner, (DOCKER, "context", "show"))
    if not builder:
        raise CommandError("Docker CLI did not report an active context.")
    sinapsis_logger.debug("Building with Docker context {}", builder)
    with tempfile.TemporaryDirectory(prefix="sinx-build-") as tmp:
        context = Path(tmp)
        recipe = docker_recipe(plan, application=base is not None)
        if base is None:
            # Give BuildKit's preflight parser the exact same pinned references
            # passed below. Do this at emission to preserve existing cache identities.
            for key, image in (
                ("UV_IMAGE", plan.uv_image),
                ("PYTHON_IMAGE", plan.python_image),
                ("CUDA_IMAGE", plan.cuda_image),
            ):
                if image:
                    recipe = recipe.replace(f"ARG {key}\n", f"ARG {key}={image}\n", 1)
        (context / "Dockerfile").write_text(recipe, encoding="utf-8", newline="\n")
        atomic_json(context / MANIFEST_FILE, asdict(plan))
        write_lock_files(context, plan)
        if plan.project_lock is not None:
            write_project(context, plan, wheel_root)
        if plan.native_artifacts and base is None:
            prepare_native(
                runner,
                plan.native_artifacts,
                context / "native",
                plan.target,
                plan.acceleration,
                defer_source=True,
                architectures=plan.cuda_architectures,
            )
        args = [
            DOCKER,
            "buildx",
            "build",
            "--builder",
            builder,
            "--load",
            "--platform",
            plan.target.platform,
            "--tag",
            staging,
            "--label",
            f"{PROFILE_LABEL}={plan.fingerprint}",
        ]
        if base is None:
            args.extend(
                ("--build-arg", f"PYTHON_IMAGE={plan.python_image}", "--build-arg", f"UV_IMAGE={plan.uv_image}")
            )
            if plan.cuda_image:
                args.extend(("--build-arg", f"CUDA_IMAGE={plan.cuda_image}"))
        else:
            args.extend(("--build-arg", f"{BASE_TAG}={base}"))
        indexes = plan_indexes(plan)
        if plan.lock:
            registry_command(runner, (*args, str(context)), indexes, timeout=BUILD_TIMEOUT, live=True, buildkit=True)
        else:
            checked(runner, (*args, str(context)), timeout=BUILD_TIMEOUT, live=True)


def ensure_image(
    runner: Runner, plan: ProvisionPlan, no_build: bool, *, wheel_root: Path | None = None
) -> tuple[str, Verification, bool]:
    """Reuse a verified image or build and verify a staging image before tagging it."""
    tag = image_tag(plan)
    existing = inspect_image(runner, tag)
    if existing:
        return existing, verify_image(runner, existing, plan), True
    if no_build:
        raise StateError("--no-build: no matching local infrastructure image exists.")
    staging = f"{IMAGE_REPOSITORY}:staging-{uuid.uuid4().hex}"
    try:
        base = None
        if not plan.packages:
            preflight_docker_gpu(runner, plan)
        if plan.packages:
            infrastructure = base_profile(plan)
            ensure_image(runner, infrastructure, no_build)
            base = image_tag(infrastructure)
        if wheel_root is None:
            build_image(runner, plan, staging, base)
        else:
            build_image(runner, plan, staging, base, wheel_root=wheel_root)
        image = inspect_image(runner, staging)
        if image is None:
            raise StateError("Docker build did not produce a local image.")
        verification = verify_image(runner, image, plan)
        if inspect_image(runner, tag) is not None:
            raise StateError(f"Image tag {tag} appeared during provisioning; retry to reuse it.")
        checked(runner, (DOCKER, "tag", image, tag))
        return image, verification, False
    finally:
        # A missing staging tag is normal after a failed build; probe logs failures.
        probe(runner, (DOCKER, "image", "rm", staging))


def provision_docker(
    runner: Runner, plan: ProvisionPlan, no_build: bool, *, wheel_root: Path | None = None
) -> tuple[Environment, bool]:
    """Provision against the current daemon and record its identity separately."""
    daemon = detect_docker(runner)
    if daemon.target != plan.target:
        raise StateError("Docker target changed after planning; resolve again.")
    image, verification, reused = (
        ensure_image(runner, plan, no_build)
        if wheel_root is None
        else ensure_image(runner, plan, no_build, wheel_root=wheel_root)
    )
    if detect_docker(runner).daemon_id != daemon.daemon_id:
        raise StateError("Docker daemon changed during provisioning; resolve again.")
    tag_application(runner, plan, image)
    return Environment(
        plan.fingerprint, Backend.DOCKER, image_tag(plan), image, plan, verification, daemon.daemon_id
    ), reused
