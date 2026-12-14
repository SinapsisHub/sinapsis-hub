"""Verify a recorded environment through its owning backend."""

from sinapsis_infra.core.commands import Runner
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import Backend, Environment, Verification
from sinapsis_infra.hardware.detection import detect_docker
from sinapsis_infra.provisioning.backends.docker import image_tag, inspect_image, verify_image
from sinapsis_infra.provisioning.backends.venv import verify_venv
from sinapsis_infra.provisioning.storage import Store


def verify_environment(runner: Runner, store: Store, environment: Environment) -> Verification:
    """Reverify the recorded artifact without silently rebuilding or repairing it."""
    plan = environment.plan
    if environment.backend == Backend.VENV:
        path = store.venv_path(plan.fingerprint)
        if str(path) != environment.artifact or not path.is_dir():
            raise StateError("Recorded venv is missing or no longer at its original path.")
        return verify_venv(runner, path, plan)
    daemon = detect_docker(runner)
    if daemon.daemon_id != environment.daemon_id or daemon.target != plan.target:
        raise StateError("Switch back to the Docker daemon that owns this profile.")
    if environment.artifact != image_tag(plan):
        raise StateError("Unexpected managed image tag.")
    image = inspect_image(runner, environment.artifact)
    if not image or image != environment.artifact_id:
        raise StateError("Recorded image is missing or its tag has changed.")
    return verify_image(runner, image, plan)
