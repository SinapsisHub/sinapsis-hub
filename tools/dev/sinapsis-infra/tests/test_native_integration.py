import shutil
import sys
from pathlib import Path

import pytest

from sinapsis_infra.core.commands import SubprocessRunner
from sinapsis_infra.provisioning.manager import InfrastructureManager
from sinapsis_infra.core.models import Backend, ProvisionRequest
from sinapsis_infra.provisioning.storage import Store


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required for native integration")
def test_real_native_provision_and_reuse(tmp_path: Path) -> None:
    manager = InfrastructureManager(SubprocessRunner(), Store(tmp_path))
    request = ProvisionRequest(
        backend=Backend.VENV, python=f"{sys.version_info.major}.{sys.version_info.minor}", name="demo"
    )
    first = manager.provision(request)
    second = manager.provision(request)
    assert first.environment.verification.cpu_ok
    assert first.environment == second.environment
    assert not first.reused and second.reused
