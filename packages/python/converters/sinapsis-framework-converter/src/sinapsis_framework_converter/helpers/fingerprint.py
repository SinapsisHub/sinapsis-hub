"""Content and environment fingerprints for conversion cache validation."""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

from sinapsis_framework_converter.schemas import BackendOptions

def digest(path: Path) -> str:
    """Hash a file or complete local directory, including relative file names."""
    digest = hashlib.sha256()
    if not path.exists():
        raise FileNotFoundError(path)
    files = sorted(path.rglob('*')) if path.is_dir() else [path]
    for file in files:
        if file.is_symlink() and file.is_dir():
            raise ValueError(f"Directory symlinks are unsupported in conversion inputs: {file}")
        if file.is_file() and '__pycache__' not in file.parts and file.suffix != '.pyc':
            name = str(file.relative_to(path)) if path.is_dir() else path.name
            digest.update(json.dumps(name).encode())
            digest.update(str(file.stat().st_size).encode())
            with file.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
    return digest.hexdigest()


def _onnx_external_files(source: Path) -> list[Path]:
    """Find referenced external weights, rejecting paths outside the model directory."""
    import onnx
    from google.protobuf.message import Message

    def tensors(message: Message):
        if isinstance(message, onnx.TensorProto):
            yield message
            return
        for descriptor, value in message.ListFields():
            if descriptor.message_type is not None:
                if descriptor.is_repeated:
                    for item in value:
                        yield from tensors(item)
                else:
                    yield from tensors(value)

    model = onnx.load(str(source), load_external_data=False)
    paths = []
    for tensor in tensors(model):
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            location = next((entry.value for entry in tensor.external_data if entry.key == 'location'), None)
            if not location:
                raise ValueError('Missing ONNX external data location')
            path = (source.parent / location).resolve()
            if not path.is_relative_to(source.parent.resolve()):
                raise ValueError(f'External ONNX data escapes source directory: {location}')
            paths.append(path)
    return paths


def _gpu_identity() -> dict[str, Any] | None:
    """Return a conservative hardware fingerprint for native GPU-specific artifacts."""
    # No GPU library is imported by the base installation or non-GPU routes.
    from cuda.bindings import runtime

    status, device = runtime.cudaGetDevice()
    if status != runtime.cudaError_t.cudaSuccess:
        return None
    status, props = runtime.cudaGetDeviceProperties(device)
    if status != runtime.cudaError_t.cudaSuccess:
        return None
    status, driver = runtime.cudaDriverGetVersion()
    if status != runtime.cudaError_t.cudaSuccess:
        return None
    return {'device': device, 'name': str(props.name), 'major': props.major,
            'minor': props.minor, 'memory': props.totalGlobalMem, 'driver': driver,
            'uuid': bytes(props.uuid.bytes).hex()}


@lru_cache(maxsize=1)
def _installed_versions() -> tuple[tuple[str, str], ...]:
    """Snapshot the environment; dependency changes require a process restart."""
    return tuple(sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()
                        if d.metadata['Name']))


def fingerprint(route: str, source: Path, options: BackendOptions) -> dict[str, Any]:
    """Bind cache entries to source, auxiliary inputs, configuration and environment."""
    dependencies = options.dependencies()
    if source.suffix.lower() == '.onnx':
        dependencies.extend(_onnx_external_files(source))
    if route in {'hf-gguf', 'hf-gguf-mmproj'}:
        # llama.cpp conversion scripts import sibling gguf-py and Python modules.
        from sinapsis_framework_converter.schemas import HuggingFaceGGUFConverterArgs, HuggingFaceGGUFMultimodalConverterArgs

        if not isinstance(options, (HuggingFaceGGUFConverterArgs, HuggingFaceGGUFMultimodalConverterArgs)):
            raise TypeError('Invalid GGUF options')
        script_root = options.conversion_script.parent
        dependencies.extend(p for p in (script_root / 'gguf-py', script_root / 'conversion') if p.is_dir())
    versions = _installed_versions()
    identity = {'schema': 1, 'route': route, 'source': str(source), 'source_digest': digest(source),
                'options': options.model_dump(mode='json'),
                'inputs': {str(p.resolve()): digest(p.resolve()) for p in dependencies},
                'platform': platform.platform(), 'python': platform.python_version(), 'versions': versions}
    if route == 'hf-litert':
        from sinapsis_framework_converter.schemas import HuggingFaceLiteRTConverterArgs

        if isinstance(options, HuggingFaceLiteRTConverterArgs) and options.litert_executable is not None:
            interpreter = options.litert_executable.absolute().with_name('python')
            if not interpreter.is_file():
                raise FileNotFoundError(f"Expected the external LiteRT CLI's Python interpreter: {interpreter}")
            # Include external SDK identity without importing it into the agent environment.
            code = ("import importlib.metadata as m, json, platform; "
                    "print(json.dumps({'python': platform.python_version(), "
                    "'packages': sorted((d.metadata['Name'], d.version) "
                    "for d in m.distributions() if d.metadata['Name'])}))")
            identity['external_sdk'] = json.loads(subprocess.check_output([str(interpreter), '-I', '-c', code], text=True))
    if route in {'onnx-tensorrt', 'torch-tensorrt'}:
        gpu = _gpu_identity()
        if gpu is None:
            raise RuntimeError('Cannot identify the CUDA device for TensorRT artifact compatibility')
        identity['gpu'] = gpu
    # Normalize tuples to JSON lists for equality with the cache manifest.
    return json.loads(json.dumps(identity, sort_keys=True))
