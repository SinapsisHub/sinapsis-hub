"""Runtime probes shared by managed and in-place llama.cpp installations."""

import re

from sinapsis_infra.core.commands import Runner, checked
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import Acceleration, Capability


CUDA_DEVICE_PATTERN = r"^[ \t]*CUDA\d+[ \t]*:"
METAL_DEVICE_PATTERN = r"^[ \t]*(?:Metal\d*|MTL\d+)[ \t]*:"


def exposes_accelerator(output: str, acceleration: Acceleration) -> bool:
    """Match enumerated devices, not incidental backend initialization messages."""
    if acceleration == Acceleration.CUDA:
        pattern = CUDA_DEVICE_PATTERN
    elif acceleration in (Acceleration.APPLE, Acceleration.METAL):
        pattern = METAL_DEVICE_PATTERN
    else:
        return False
    return re.search(pattern, output, re.IGNORECASE | re.MULTILINE) is not None


def bindings_probe(acceleration: Acceleration) -> str:
    """Check import, version and GPU offload capability in a fresh interpreter."""
    return (
        "import llama_cpp as llama; print(llama.__version__); "
        f"assert bool(llama.llama_supports_gpu_offload()) == {acceleration != Acceleration.CPU}"
    )


def verify_server(
    runner: Runner, version_command: tuple[str, ...], devices_command: tuple[str, ...], acceleration: Acceleration
) -> str:
    """Check the native executable and (when requested) its device list."""
    checked(runner, version_command, timeout=120)
    if acceleration == Acceleration.CPU:
        return f"{Capability.LLAMA_SERVER}:executable"
    result = runner.run(devices_command, timeout=120)
    text = result.stdout + "\n" + result.stderr
    if result.returncode or not exposes_accelerator(text, acceleration):
        raise StateError(f"llama-server did not expose the requested accelerator: {text[-1500:]}")
    return f"{Capability.LLAMA_SERVER}:device-list"
