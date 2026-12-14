import json
from pathlib import Path

import pytest

from sinapsis_infra.provisioning.backends.docker import ensure_image, image_tag
from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.errors import CommandError, StateError
from sinapsis_infra.core.models import Acceleration, Backend, ProvisionPlan, Target


class FakeDocker:
    def __init__(self, plan: ProvisionPlan, *, existing: bool = False, fail_verify: bool = False) -> None:
        self.plan = plan
        self.images: dict[str, str] = {image_tag(plan): "sha256:test"} if existing else {}
        self.calls: list[tuple[str, ...]] = []
        self.fail_verify = fail_verify

    def run(self, args: tuple[str, ...], *, timeout: int = 30, live: bool = False, environment=None) -> CommandResult:
        self.calls.append(args)
        if args[1:] == ("context", "show"):
            return CommandResult(0, "default", "")
        if args[1:3] == ("image", "inspect"):
            if args[4] == "{{.Id}}":
                image = self.images.get(args[-1])
                return CommandResult(0, image, "") if image else CommandResult(1, "", "No such image")
            return CommandResult(0, self.plan.fingerprint, "")
        if args[1:3] == ("buildx", "build"):
            context = Path(args[-1])
            assert (context / "Dockerfile").exists()
            assert (context / "infrastructure.json").exists()
            assert "--load" in args
            self.images[args[args.index("--tag") + 1]] = "sha256:test"
            return CommandResult(0, "", "")
        if args[1] == "run":
            assert "--pull=never" in args
            if "-c" in args:
                if self.fail_verify:
                    return CommandResult(1, "", "failed smoke test")
                return CommandResult(
                    0,
                    json.dumps(
                        {"version": "3.13.5", "system": "Linux", "machine": "x86_64", "cpu_ok": True, "isolated": True}
                    ),
                    "",
                )
            return CommandResult(0, "uv 0.10.0" if "--version" in args else "", "")
        if args[1] == "tag":
            self.images[args[-1]] = args[-2]
            return CommandResult(0, "", "")
        if args[1:3] == ("image", "rm"):
            self.images.pop(args[-1], None)
            return CommandResult(0, "", "")
        raise AssertionError(args)


@pytest.fixture
def plan() -> ProvisionPlan:
    return ProvisionPlan(
        Backend.DOCKER,
        Acceleration.CPU,
        Target("linux", "amd64"),
        "3.13",
        "0.10.0",
        "recipe",
        python_image="python@sha256:test",
        uv_image="uv@sha256:test",
    )


def test_build_verify_before_public_tag(plan: ProvisionPlan) -> None:
    runner = FakeDocker(plan)
    artifact, verification, reused = ensure_image(runner, plan, False)
    assert artifact == "sha256:test" and verification.cpu_ok and not reused
    assert list(runner.images) == [image_tag(plan)]
    assert next(i for i, c in enumerate(runner.calls) if c[1] == "run") < next(
        i for i, c in enumerate(runner.calls) if c[1] == "tag"
    )


def test_reuse_without_build(plan: ProvisionPlan) -> None:
    runner = FakeDocker(plan, existing=True)
    assert ensure_image(runner, plan, True)[2]
    assert not any(c[1:3] == ("buildx", "build") for c in runner.calls)
    assert ("docker", "context", "show") not in runner.calls


def test_no_build_missing_image(plan: ProvisionPlan) -> None:
    runner = FakeDocker(plan)
    with pytest.raises(StateError, match="no matching"):
        ensure_image(runner, plan, True)
    assert not runner.images


def test_failed_verification_not_published(plan: ProvisionPlan) -> None:
    runner = FakeDocker(plan, fail_verify=True)
    with pytest.raises(CommandError, match="failed smoke test"):
        ensure_image(runner, plan, False)
    assert not runner.images


def test_buildkit_registry_credentials_are_secret_mounts(plan: ProvisionPlan, monkeypatch: pytest.MonkeyPatch) -> None:
    """The build context, manifest, recipe and command must not contain the credential value."""
    from dataclasses import replace
    from sinapsis_infra.provisioning.backends.docker import build_image
    from sinapsis_infra.provisioning.indexes import REGISTRY, registry_options
    from sinapsis_infra.core.models import ProvisionRequest

    token = "test-registry-token"
    username = "UV_INDEX_SINAPSIS_COMMUNITY_USERNAME"
    password = "UV_INDEX_SINAPSIS_COMMUNITY_PASSWORD"
    plan = replace(
        plan,
        lock="demo==1 --hash=sha256:" + "a" * 64 + "\n    # from https://community.pypi.sinapsis.tech/simple/",
        index_options=registry_options(ProvisionRequest()),
    )
    monkeypatch.setenv(username, REGISTRY.token_username)
    monkeypatch.setenv(password, token)

    class SecretRunner:
        def run(self, args, *, timeout, live=False, environment=None):
            if args[1:] == ("context", "show"):
                return CommandResult(0, "desktop-linux", "")
            assert args[args.index("--builder") + 1] == "desktop-linux"
            assert environment[password] == token
            assert not live
            assert token not in " ".join(args)
            assert f"id={password},env={password}" in args
            context = Path(args[-1])
            for file in context.iterdir():
                if file.is_file():
                    assert token.encode() not in file.read_bytes()
            recipe = (context / "Dockerfile").read_text()
            assert f"--mount=type=secret,id={password},env={password}" in recipe
            assert f"ENV {password}" not in recipe
            assert "UV_INDEX_SINAPSIS_DEPENDENCIES_PASSWORD" not in recipe
            assert "UV_INDEX_PYPI_PASSWORD" not in recipe
            return CommandResult(0, "", "")

    build_image(SecretRunner(), plan, "staging")


def test_missing_docker_context_fails_before_build(plan: ProvisionPlan) -> None:
    """Never guess a builder when the active Docker context cannot be determined."""
    from unittest.mock import Mock

    from sinapsis_infra.provisioning.backends.docker import build_image

    runner = Mock()
    runner.run.return_value = CommandResult(0, "", "")
    with pytest.raises(CommandError, match="active context"):
        build_image(runner, plan, "staging")
    runner.run.assert_called_once_with(("docker", "context", "show"), timeout=30, live=False)
