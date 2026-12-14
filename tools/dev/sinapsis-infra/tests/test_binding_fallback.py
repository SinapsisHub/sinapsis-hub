"""Regression tests for managed binding failures and source-only retry."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.errors import CommandError, LlamaBindingError
from sinapsis_infra.core.models import (
    Acceleration,
    Backend,
    Capability,
    Environment,
    ProvisionPlan,
    ProvisionRequest,
    Target,
    Verification,
)
from sinapsis_infra.provisioning import manager
from sinapsis_infra.provisioning.storage import Store
from sinapsis_infra.runtimes.llama_cpp.verification import verify_bindings

PLAN = ProvisionPlan(
    Backend.VENV,
    Acceleration.CUDA,
    Target("linux", "amd64"),
    "3.13",
    "uv",
    "recipe",
    capabilities=(Capability.LLAMA_CPP,),
    cuda_version="13.0",
)
SOURCE = replace(PLAN, cuda_version="12.4", llama_source=True)
ERROR = "libstdc++.so.6: version `GLIBCXX_3.4.32' not found"


def test_binding_abi_failure_is_typed() -> None:
    runner = Mock()
    runner.run.return_value = CommandResult(1, "", ERROR)
    with pytest.raises(LlamaBindingError, match="GLIBCXX_3.4.32.*C\\+\\+ runtime.*--from-source"):
        verify_bindings(runner, ("python", "-c", "import llama_cpp"), source=False)


@pytest.mark.parametrize("cached", [False, True])
def test_binding_fallback_only_after_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    request = ProvisionRequest(allow_source_build=True, name="test")
    store = Store(tmp_path)
    resolve = Mock(side_effect=[PLAN, SOURCE])
    monkeypatch.setattr(manager, "resolve", resolve)
    verification = Verification("3.13", PLAN.target, "uv", True)
    env = Environment(
        SOURCE.fingerprint,
        Backend.VENV,
        str(store.venv_path(SOURCE.fingerprint)),
        SOURCE.fingerprint,
        SOURCE,
        verification,
    )
    provision = Mock(side_effect=[env] if cached else [LlamaBindingError(ERROR), env])
    monkeypatch.setattr(manager, "provision_venv", provision)
    if cached:
        path = store.venv_path(PLAN.fingerprint)
        path.mkdir(parents=True)
        existing = Environment(PLAN.fingerprint, Backend.VENV, str(path), PLAN.fingerprint, PLAN, verification)
        store.register("old", existing)
        monkeypatch.setattr(manager, "verify_environment", Mock(side_effect=LlamaBindingError(ERROR)))
    outcome = manager.InfrastructureManager(Mock(), store).provision(request)
    assert outcome.environment == env
    retry = resolve.call_args_list[1].args[1]
    assert retry.force_llama_source and retry.allow_source_build
    assert retry.acceleration == Acceleration.CUDA and retry.cuda_version == "auto"
    assert store.inspect("test") == env
    if cached:
        assert path.is_dir() and store.inspect("old") == existing


@pytest.mark.parametrize(
    ("permission", "plan", "error"),
    [
        (False, PLAN, LlamaBindingError(ERROR)),
        (True, SOURCE, LlamaBindingError(ERROR)),
        (True, PLAN, CommandError("unrelated failure")),
    ],
)
def test_no_unpermitted_or_recursive_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permission: bool, plan: ProvisionPlan, error: Exception
) -> None:
    resolve = Mock(return_value=plan)
    monkeypatch.setattr(manager, "resolve", resolve)
    monkeypatch.setattr(manager, "provision_venv", Mock(side_effect=error))
    with pytest.raises(type(error)):
        manager.InfrastructureManager(Mock(), Store(tmp_path)).provision(
            ProvisionRequest(allow_source_build=permission)
        )
    assert resolve.call_count == 1
