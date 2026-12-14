"""Docker provisioning reuses verified plans across launch names and demos."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from sinapsis_infra.core.models import (
    Acceleration,
    Backend,
    Capability,
    DockerTarget,
    Environment,
    GPU,
    ProvisionPlan,
    ProvisionRequest,
    Target,
    Verification,
)
from sinapsis_infra.provisioning import manager
from sinapsis_infra.provisioning.backends.docker import image_tag
from sinapsis_infra.provisioning.planner import recipe_identity
from sinapsis_infra.provisioning.request_cache import request_key
from sinapsis_infra.provisioning.storage import Store


def test_request_key_tracks_metadata_but_not_names(tmp_path: Path) -> None:
    daemon = DockerTarget(Target("linux", "amd64"), "daemon", "default")
    project = tmp_path / "pyproject.toml"
    project.write_text("[project]\nname = 'demo'\n")
    request = ProvisionRequest(backend=Backend.DOCKER, project_file=str(project), name="demo")
    key = request_key(request, daemon)
    assert key == request_key(replace(request, name="other", no_build=True, refresh=True), daemon)
    assert key != request_key(request, replace(daemon, daemon_id="another"))
    project.write_text("[project]\nname = 'demo'\ndependencies = ['new']\n")
    assert key != request_key(request, daemon)


def test_reuse_cuda_plan_across_demo_names(tmp_path: Path, monkeypatch) -> None:
    """The second launch skips uv and artifact resolution, but still verifies Docker."""
    target = Target("linux", "amd64")
    daemon = DockerTarget(target, "daemon", "default")
    request = ProvisionRequest(
        backend=Backend.DOCKER,
        acceleration=Acceleration.AUTO,
        dependencies=(Capability.LLAMA_SERVER,),
        name="demo-a-llama-server",
    )
    plan = recipe_identity(
        ProvisionPlan(
            Backend.DOCKER,
            Acceleration.CUDA,
            target,
            "3.13",
            "0.10.0",
            "",
            python_image="python@sha256:foundation",
            capabilities=(Capability.LLAMA_SERVER,),
            cuda_version="12.8",
            cuda_architectures=("86",),
        )
    )
    env = Environment(
        plan.fingerprint,
        Backend.DOCKER,
        image_tag(plan),
        "sha256:image",
        plan,
        Verification("3.13", target, "0.10.0", True),
        daemon.daemon_id,
    )
    resolver = Mock(return_value=plan)
    provision = Mock(side_effect=[(env, False), (env, True), (env, True), (env, False)])
    monkeypatch.setattr(manager, "detect_docker", Mock(return_value=daemon))
    monkeypatch.setattr(manager, "resolve", resolver)
    monkeypatch.setattr(manager, "inspect_image", Mock(return_value=env.artifact_id))
    monkeypatch.setattr(manager, "detect_nvidia", Mock(return_value=(GPU("GPU", "nvidia", "8.6"),)))
    monkeypatch.setattr(manager, "provision_docker", provision)
    instance = manager.InfrastructureManager(Mock(), Store(tmp_path))
    assert not instance.provision(request).reused
    assert instance.provision(replace(request, name="demo-b-llama-server")).reused
    resolver.assert_called_once()
    assert provision.call_count == 2
    assert instance.provision(replace(request, refresh=True)).reused
    assert resolver.call_count == 2
    # A missing image with an available foundation reuses the concrete plan.
    monkeypatch.setattr(manager, "inspect_image", Mock(side_effect=[None, "sha256:foundation"]))
    assert not instance.provision(request).reused
    assert resolver.call_count == 2
