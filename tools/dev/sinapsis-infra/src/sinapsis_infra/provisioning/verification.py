"""Verify installed artifacts in their actual native or container environment."""

import json
from pathlib import Path
from typing import cast

from packaging.markers import Environment as MarkerEnvironment, default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from sinapsis_infra.core.commands import Runner, checked
from sinapsis_infra.core.constants import BUILD_TIMEOUT
from sinapsis_infra.hardware.detection import (
    PYTHON_PROBE,
    json_object,
    normalize_arch,
    normalize_os,
    parse_cuda_version,
    text_field,
)
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import Acceleration, Capability, ProvisionPlan, Target, Verification
from sinapsis_infra.projects.editable import check_editable_source
from sinapsis_infra.runtimes.llama_cpp.cache import verify_planned_server
from sinapsis_infra.runtimes.llama_cpp.native import server_name
from sinapsis_infra.runtimes.llama_cpp.verification import bindings_probe, verify_server
from sinapsis_infra.hardware.cuda import policy_for, version_parts
from sinapsis_infra.provisioning.planner import python_parts
from sinapsis_infra.provisioning.resolution import lock_entries

# Probe code runs in the target interpreter, which need not have sinapsis-infra installed.
CUDA_DRIVER_PROBE = """
import ctypes as c, sys
cuda = c.WinDLL('nvcuda.dll') if sys.platform == 'win32' else c.CDLL('libcuda.so.1')
def call(name, *args):
    result = getattr(cuda, name)(*args)
    if result != 0:
        raise RuntimeError(f'{name} failed: CUDA status {result}')
call('cuInit', 0)
version = c.c_int()
call('cuDriverGetVersion', c.byref(version))
if version.value < __CUDA_MINIMUM__:
    raise RuntimeError(f'CUDA driver API {version.value} is below required __CUDA_MINIMUM__')
count = c.c_int()
call('cuDeviceGetCount', c.byref(count))
if count.value < 1:
    raise RuntimeError('No CUDA device visible')
for index in range(count.value):
    device = c.c_int()
    call('cuDeviceGet', c.byref(device), index)
    context = c.c_void_p()
    call('cuDevicePrimaryCtxRetain', c.byref(context), device)
    call('cuCtxSetCurrent', context)
    pointer = c.c_uint64()
    try:
        call('cuMemAlloc_v2', c.byref(pointer), c.c_size_t(4))
        try:
            value = c.c_uint32(42)
            result = c.c_uint32()
            call('cuMemcpyHtoD_v2', pointer, c.byref(value), c.c_size_t(4))
            call('cuMemcpyDtoH_v2', c.byref(result), pointer, c.c_size_t(4))
            assert result.value == value.value, 'CUDA memory transfer mismatch'
        finally:
            call('cuMemFree_v2', pointer)
    finally:
        call('cuCtxSetCurrent', c.c_void_p())
        call('cuDevicePrimaryCtxRelease_v2', device)
print('cuda: device allocation and memory transfer passed')
"""

TRT_PROBE = """
import ctypes as c, sys, tensorrt as trt
cuda = c.WinDLL('nvcuda.dll') if sys.platform == 'win32' else c.CDLL('libcuda.so.1')
def call(name, *args):
    result = getattr(cuda, name)(*args)
    if result != 0: raise RuntimeError(f'{name}: {result}')
call('cuInit', 0)
ctx = c.c_void_p()
call('cuDevicePrimaryCtxRetain', c.byref(ctx), 0)
call('cuCtxSetCurrent', ctx)
logger = trt.Logger(trt.Logger.ERROR)
builder = trt.Builder(logger)
network = builder.create_network(0)
x = network.add_input('x', trt.float32, (1,))
y = network.add_elementwise(x, x, trt.ElementWiseOperation.SUM).get_output(0)
y.name = 'y'
network.mark_output(y)
serialized = builder.build_serialized_network(network, builder.create_builder_config())
assert serialized is not None, 'TensorRT engine build failed'
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(serialized)
assert engine is not None
execution = engine.create_execution_context()
a, b = c.c_uint64(), c.c_uint64()
try:
    call('cuMemAlloc_v2', c.byref(a), c.c_size_t(4))
    call('cuMemAlloc_v2', c.byref(b), c.c_size_t(4))
    value, result = c.c_float(3), c.c_float()
    call('cuMemcpyHtoD_v2', a, c.byref(value), c.c_size_t(4))
    assert execution.set_tensor_address('x', a.value)
    assert execution.set_tensor_address('y', b.value)
    assert execution.execute_async_v3(0), 'TensorRT execution failed'
    call('cuCtxSynchronize')
    call('cuMemcpyDtoH_v2', c.byref(result), b, c.c_size_t(4))
    assert abs(result.value - 6.0) < 1e-5, 'TensorRT computation mismatch'
finally:
    if a.value: call('cuMemFree_v2', a)
    if b.value: call('cuMemFree_v2', b)
print('trt: tiny engine build and GPU inference passed')
"""

NATIVE_BOOTSTRAP = """
import os, pathlib, shutil, subprocess, sys
root = pathlib.Path(sys.prefix)
paths = [str(root / 'bin'), str(root / 'Scripts'), str(root / 'lib')]
for site in (root / 'Lib' / 'site-packages', *root.glob('lib/python*/site-packages')):
    if site.exists():
        paths.extend(str(p) for p in site.glob('nvidia/*/lib') if p.is_dir())
        paths.extend(str(p) for p in site.glob('nvidia/*/bin') if p.is_dir())
        paths.extend(str(p) for p in (site / 'tensorrt_libs', site / 'torch' / 'lib') if p.is_dir())
env = os.environ.copy()
key = 'PATH' if sys.platform == 'win32' else 'DYLD_LIBRARY_PATH' if sys.platform == 'darwin' else 'LD_LIBRARY_PATH'
env[key] = os.pathsep.join([*paths, env.get(key, '')])
env['PATH'] = os.pathsep.join([str(root / 'bin'), str(root / 'Scripts'), env.get('PATH', '')])
env['VIRTUAL_ENV'] = str(root)
argv = sys.argv[1:]
argv[0] = shutil.which(argv[0], path=env["PATH"]) or argv[0]
raise SystemExit(subprocess.run(argv, env=env, check=False).returncode)
"""


def probe_command(prefix: tuple[str, ...], python: str, command: tuple[str, ...], *, native: bool) -> tuple[str, ...]:
    """Run a target probe with native library locations available."""
    if native:
        return (*prefix, python, "-I", "-c", NATIVE_BOOTSTRAP, *command)
    return (*prefix, *command)


def target_environment(plan: ProvisionPlan, version: str) -> MarkerEnvironment:
    """Describe target-specific marker values for the verified interpreter."""
    environment = default_environment()
    machine = (
        "AMD64"
        if plan.target.os == "windows" and plan.target.architecture == "amd64"
        else "x86_64"
        if plan.target.architecture == "amd64"
        else "arm64"
        if plan.target.os == "macos"
        else "aarch64"
    )
    environment.update(
        python_version=".".join(version.split(".")[:2]),
        python_full_version=version,
        platform_machine=machine,
        sys_platform={"windows": "win32", "macos": "darwin", "linux": "linux"}[plan.target.os],
        platform_system={"windows": "Windows", "macos": "Darwin", "linux": "Linux"}[plan.target.os],
        os_name="nt" if plan.target.os == "windows" else "posix",
        implementation_name="cpython",
    )
    return environment


def expected_packages(plan: ProvisionPlan, version: str) -> dict[str, str]:
    """Evaluate any target-specific markers against the verified target."""
    environment = target_environment(plan, version)
    return {
        canonicalize_name(entry.name): next(iter(entry.specifier)).version
        for entry in lock_entries(plan.lock)
        if entry.marker is None or entry.marker.evaluate(environment)
    }


EDITABLE_PROBE = """
import importlib.metadata as metadata
import json
result = []
for dist in metadata.distributions():
    raw = dist.read_text("direct_url.json")
    if not raw:
        continue
    source = json.loads(raw)
    if source.get("dir_info", {}).get("editable") is True:
        result.append({
            "name": dist.metadata["Name"],
            "version": dist.version,
            "url": source["url"],
            "extras": dist.metadata.get_all("Provides-Extra") or [],
            "requires": dist.requires or [],
        })
print(json.dumps({"editable": result}))
"""


def verify_editable_dependencies(plan: ProvisionPlan, version: str, requirements: object) -> None:
    """Verify dependencies activated by the installed editable package's extras."""
    project = plan.editable
    if project is None:
        return
    if not isinstance(requirements, list) or not all(
        isinstance(item, str) for item in cast(list[object], requirements)
    ):
        raise StateError("Invalid installed editable requirements.")
    versions = expected_packages(plan, version) | {project.name: project.version}
    markers = target_environment(plan, version)
    for raw in cast(list[str], requirements):
        try:
            requirement = Requirement(raw)
        except InvalidRequirement as exc:
            raise StateError(f"Invalid installed editable requirement: {raw}") from exc
        if requirement.marker is not None and not any(
            requirement.marker.evaluate({**markers, "extra": extra}) for extra in ("", *project.extras)
        ):
            continue
        pinned = versions.get(canonicalize_name(requirement.name))
        if requirement.url or pinned is None or not requirement.specifier.contains(pinned, prereleases=True):
            raise StateError(f"Editable dependency is not satisfied by the resolved lock: {requirement}.")


def verify_editable(runner: Runner, prefix: tuple[str, ...], python: str, plan: ProvisionPlan, version: str) -> None:
    """Confirm the selected editable distribution is linked to the recorded source."""
    project = plan.editable
    if project is None:
        return
    check_editable_source(project)
    data = json_object(checked(runner, (*prefix, python, "-I", "-c", EDITABLE_PROBE)))
    entries = data.get("editable")
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(cast(list[object], entries)[0], dict):
        raise StateError("Expected exactly one editable distribution.")
    entry = cast(dict[str, object], cast(list[object], entries)[0])
    name, installed_version, url, extras = (entry.get(key) for key in ("name", "version", "url", "extras"))
    if not isinstance(name, str) or not isinstance(installed_version, str) or not isinstance(url, str):
        raise StateError("Editable distribution metadata is incomplete.")
    if not isinstance(extras, list) or not all(isinstance(extra, str) for extra in cast(list[object], extras)):
        raise StateError("Invalid installed editable extras.")
    try:
        source = Path.from_uri(url).resolve()
        matches = (
            source == Path(project.path)
            and canonicalize_name(name) == project.name
            and Version(installed_version) == Version(project.version)
            and set(project.extras) <= {canonicalize_name(extra) for extra in cast(list[str], extras)}
        )
    except ValueError as exc:
        raise StateError(f"Invalid editable distribution identity: {exc}") from exc
    if not matches:
        raise StateError(f"Installed editable distribution does not match {project.name} at {project.path}.")
    verify_editable_dependencies(plan, version, entry.get("requires"))


def verify_packages(
    runner: Runner, prefix: tuple[str, ...], python: str, uv: str, plan: ProvisionPlan, version: str
) -> None:
    """Ensure the environment has exactly the locked packages and a consistent graph."""
    command = (*prefix, uv, "--no-config", "pip", "freeze", "--python", python)
    if plan.project_lock is not None:
        command = (*prefix, uv, "--no-config", "pip", "list", "--format", "json", "--python", python)
    if plan.editable is not None:
        verify_editable(runner, prefix, python, plan, version)
        command = (*command, "--exclude-editable")
    packages = checked(runner, command)
    installed: dict[str, str] = {}
    if plan.project_lock is not None:
        for item in json.loads(packages):
            installed[canonicalize_name(item["name"])] = str(Version(item["version"]))
    else:
        for line in packages.splitlines():
            name, sep, value = line.partition("==")
            if not sep:
                raise StateError(f"Unexpected unpinned installed distribution: {line}")
            installed[canonicalize_name(name)] = str(Version(value))
    expected = {name: str(Version(value)) for name, value in expected_packages(plan, version).items()}
    if installed != expected:
        missing = sorted(expected.keys() - installed.keys())
        extra = sorted(installed.keys() - expected.keys())
        mismatch = sorted(name for name in installed.keys() & expected.keys() if installed[name] != expected[name])
        raise StateError(f"Installed packages differ from lock: missing={missing}, extra={extra}, changed={mismatch}")
    if plan.lock or plan.editable is not None:
        checked(runner, (*prefix, uv, "--no-config", "pip", "check", "--python", python))


def cuda_driver_probe(version: str | None) -> str:
    """Generate a driver smoke test for the resolved runtime family."""
    major, minor = version_parts(policy_for(version).version)
    return CUDA_DRIVER_PROBE.replace("__CUDA_MINIMUM__", str(major * 1000 + minor * 10))


def torch_probe(acceleration: Acceleration, cuda_version: str | None = None) -> str:
    """Exercise the selected PyTorch device with actual matrix multiplication."""
    device = {Acceleration.CUDA: "cuda", Acceleration.APPLE: "mps", Acceleration.CPU: "cpu"}[acceleration]
    expected = policy_for(cuda_version).version if acceleration == Acceleration.CUDA else None
    return f"""import torch
backend = {device!r}
if backend == 'cuda':
    assert torch.cuda.is_available() and torch.version.cuda == {expected!r}
    devices = [f'cuda:{{i}}' for i in range(torch.cuda.device_count())]
elif backend == 'mps':
    assert torch.backends.mps.is_available()
    devices = [backend]
else:
    devices = [backend]
for device in devices:
    x = torch.ones((8, 8), device=device)
    y = x @ x
    assert y.device.type == backend and float(y[0, 0].item()) == 8.0
print(devices)
"""


def capability_probe(capability: Capability, acceleration: Acceleration, cuda_version: str | None = None) -> str | None:
    """Return a probe for Python capabilities, using GPU computation where practical."""
    if capability == Capability.TORCH:
        return torch_probe(acceleration, cuda_version)
    if capability == Capability.TRT:
        return TRT_PROBE
    if capability == Capability.TORCH_TRT:
        return "import torch_tensorrt; print(torch_tensorrt.__version__)"
    if capability == Capability.LLAMA_CPP:
        return bindings_probe(acceleration)
    if capability in (Capability.ONNX, Capability.ONNX_GPU):
        provider = "CUDAExecutionProvider" if capability == Capability.ONNX_GPU else "CPUExecutionProvider"
        return (
            f"import onnxruntime as ort; assert '{provider}' in ort.get_available_providers(); print(ort.__version__)"
        )
    if capability == Capability.OPENCV:
        return "import ctypes; ctypes.CDLL('libGL.so.1'); ctypes.CDLL('libglib-2.0.so.0')"
    if capability == Capability.CUDA_RUNTIME:
        if acceleration != Acceleration.CUDA:
            return None
        major, minor = version_parts(policy_for(cuda_version).version)
        return (
            "import ctypes as c,sys; "
            f"lib=c.WinDLL('cudart64_{major}.dll') if sys.platform=='win32' else c.CDLL('libcudart.so.{major}'); "
            f"v=c.c_int(); assert lib.cudaRuntimeGetVersion(c.byref(v))==0; assert v.value//10=={major * 100 + minor}"
        )
    return None


def verify_capabilities(
    runner: Runner, prefix: tuple[str, ...], python: str, plan: ProvisionPlan, native_path: Path | None
) -> tuple[str, ...]:
    """Run independent provider probes and report their actual verification level."""
    results: list[str] = []
    native = native_path is not None
    if plan.acceleration == Acceleration.CUDA:
        checked(
            runner,
            probe_command(prefix, python, (python, "-I", "-c", cuda_driver_probe(plan.cuda_version)), native=native),
            timeout=120,
        )
        results.append("cuda:device-memory")
    for cap in plan.capabilities:
        if cap == Capability.LLAMA_SERVER:
            if native and plan.native_server:
                verify_planned_server(runner, plan)
                results.append(f"{cap}:executable" if plan.acceleration == Acceleration.CPU else f"{cap}:device-list")
                continue
            exe = str(Path(python).parent / server_name(plan.target)) if native else server_name(plan.target)
            results.append(
                verify_server(
                    runner,
                    probe_command(prefix, python, (exe, "--version"), native=native),
                    probe_command(prefix, python, (exe, "--list-devices"), native=native),
                    plan.acceleration,
                )
            )
        elif cap in (Capability.FFMPEG, Capability.CUDA_DEVEL):
            args = ("ffmpeg", "-version") if cap == Capability.FFMPEG else ("nvcc", "--version")
            output = checked(runner, probe_command(prefix, python, args, native=native), timeout=120)
            if cap == Capability.CUDA_DEVEL and parse_cuda_version(output, toolkit=True) != plan.cuda_version:
                raise StateError(f"NVCC does not match CUDA {plan.cuda_version}.")
            results.append(f"{cap}:executable")
        else:
            code = capability_probe(cap, plan.acceleration, plan.cuda_version)
            if cap == Capability.OPENCV and plan.target.os != "linux":
                results.append("opencv:no-extra-system-libraries")
                continue
            if code:
                checked(
                    runner,
                    probe_command(prefix, python, (python, "-I", "-c", code), native=native),
                    timeout=BUILD_TIMEOUT,
                )
                level = "compute" if cap in (Capability.TORCH, Capability.TRT) else "load"
                results.append(f"{cap}:{level}")
    return tuple(results)


def verify_runtime(
    runner: Runner,
    prefix: tuple[str, ...],
    python: str,
    uv: str,
    plan: ProvisionPlan,
    *,
    native_path: Path | None = None,
) -> Verification:
    """Verify exact target, Python, dependency graph and selected infrastructure."""
    data = json_object(checked(runner, (*prefix, python, "-I", "-c", PYTHON_PROBE)))
    version = text_field(data, "version")
    target = Target(normalize_os(text_field(data, "system")), normalize_arch(text_field(data, "machine")))
    expected = python_parts(plan.python)
    if python_parts(version)[: len(expected)] != expected or target != plan.target:
        raise StateError(f"Runtime mismatch: Python {version}, {target.platform}")
    if data.get("cpu_ok") is not True or data.get("isolated") is not True:
        raise StateError("CPU or virtual environment isolation smoke test failed")
    uv_version = checked(runner, (*prefix, uv, "--version"))
    if uv_version not in (plan.uv, f"uv {plan.uv}") and not uv_version.startswith(f"uv {plan.uv} "):
        raise StateError(f"Unexpected uv version: {uv_version}; expected {plan.uv}")
    verify_packages(runner, prefix, python, uv, plan, version)
    results = verify_capabilities(runner, prefix, python, plan, native_path)
    return Verification(version, target, uv_version, True, results)
