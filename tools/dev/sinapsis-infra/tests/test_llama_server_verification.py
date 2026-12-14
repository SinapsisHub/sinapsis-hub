"""Check actual llama.cpp device identifiers in both server verification paths."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import Acceleration
from sinapsis_infra.runtimes.llama_cpp.cache import probe_server
from sinapsis_infra.runtimes.llama_cpp.verification import verify_server

M4_DEVICES = "Available devices:\n  MTL0: Apple M4 (18186 MiB, 18185 MiB free)\n  BLAS: Accelerate (0 MiB, 0 MiB free)"
VERSION_COMMAND = ("llama-server", "--version")
DEVICES_COMMAND = ("llama-server", "--list-devices")


@pytest.mark.parametrize(
    ("acceleration", "devices", "valid"),
    [
        (Acceleration.APPLE, M4_DEVICES, True),
        (Acceleration.METAL, M4_DEVICES, True),
        (Acceleration.APPLE, "  Metal: Apple M4", True),
        (Acceleration.METAL, "  Metal0: Apple M4", True),
        (Acceleration.CUDA, "  CUDA0: NVIDIA GPU", True),
        (Acceleration.CUDA, M4_DEVICES, False),
        (Acceleration.METAL, "  BLAS: Accelerate (0 MiB, 0 MiB free)", False),
        (Acceleration.APPLE, "Metal initialization failed", False),
        (Acceleration.CUDA, "ggml_cuda_init: CUDA0 initialization failed", False),
        (Acceleration.ROCM, M4_DEVICES, False),
    ],
)
def test_consistent_server_verification(acceleration: Acceleration, devices: str, valid: bool) -> None:
    """Both cached and final verification accept the same actual device rows."""
    runner = Mock()
    runner.run.side_effect = lambda argv, **_: (
        CommandResult(0, "version: b12359", "")
        if argv[-1] == "--version"
        else CommandResult(0, "Available devices:", devices)
    )
    if valid:
        assert verify_server(runner, VERSION_COMMAND, DEVICES_COMMAND, acceleration) == "llama-server:device-list"
        assert probe_server(runner, Path("llama-server"), acceleration) == "version: b12359"
    else:
        with pytest.raises(StateError, match="requested accelerator"):
            verify_server(runner, VERSION_COMMAND, DEVICES_COMMAND, acceleration)
        with pytest.raises(StateError, match="does not expose"):
            probe_server(runner, Path("llama-server"), acceleration)


def test_failed_device_command_not_accepted() -> None:
    """A nonzero device-list exit status still invalidates a matching device."""
    runner = Mock()
    runner.run.side_effect = [CommandResult(0, "version: b12359", ""), CommandResult(1, M4_DEVICES, "")]
    with pytest.raises(StateError, match="requested accelerator"):
        verify_server(runner, VERSION_COMMAND, DEVICES_COMMAND, Acceleration.METAL)


def test_cpu_does_not_require_gpu_probe() -> None:
    """CPU verification still only requires successful executable startup."""
    runner = Mock()
    runner.run.return_value = CommandResult(0, "version: b12359", "")
    assert verify_server(runner, VERSION_COMMAND, DEVICES_COMMAND, Acceleration.CPU) == "llama-server:executable"
    runner.run.assert_called_once_with(VERSION_COMMAND, timeout=120, live=False)
