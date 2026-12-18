from dataclasses import dataclass
from pathlib import Path
from math import prod
from typing import Any
import weakref
from threading import RLock

import numpy as np

from sinapsis_tensorrt.cuda import CudaBuffer, CudaStream, checked


@dataclass(frozen=True, slots=True)
class DeviceTensor:
    """Borrowed local device address. Caller owns memory and synchronization.

    Never put this object into a DataContainer or serialize it.
    """

    ptr: int
    shape: tuple[int, ...]
    dtype: np.dtype
    capacity: int


def _free_owned(ptr: int, device_id: int) -> None:
    """Release independent published CUDA memory on the allocating device."""
    from cuda.bindings import runtime
    old = checked(runtime.cudaGetDevice())
    try:
        checked(runtime.cudaSetDevice(device_id))
        checked(runtime.cudaFree(ptr))
    finally:
        checked(runtime.cudaSetDevice(old))


class _OwnedAllocation:
    """Lifetime owner retained by cuda.core.Buffer and its DLPack consumers."""

    def __init__(self, size: int, device_id: int) -> None:
        from cuda.bindings import runtime
        self.ptr = int(checked(runtime.cudaMalloc(size)))
        self.finalize = weakref.finalize(self, _free_owned, self.ptr, device_id)

    def close(self) -> None:
        self.finalize()


def _is_contiguous(shape: tuple[int, ...], strides: tuple[int, ...] | None) -> bool:
    if strides is None:
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides), strict=True):
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


class ModelRuntime:
    """One persistent native engine/context/stream, one invocation at a time.

    Supports linear device execution tensors with shape-resolved outputs. Host calls
    return independent arrays. The separate borrowed-device path performs no host
    transfers and synchronizes only before returning ownership to its caller.
    """

    def __init__(self, model_path: Path, device_id: int = 0, profile_index: int = 0, offload_to_numpy: bool = True) -> None:
        import tensorrt as trt
        from cuda.bindings import runtime

        self.trt, self.cuda = trt, runtime
        self.device_id = device_id
        self.offload_to_numpy = offload_to_numpy
        self.lock = RLock()
        self.buffers: dict[str, CudaBuffer] = {}
        self.stream = CudaStream()
        self.context = self.engine = self.runtime = None
        self.closed = False
        self._select_device()
        try:
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(model_path.read_bytes())
            if self.engine is None:
                raise ValueError("TensorRT engine deserialization failed")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("TensorRT execution context creation failed")
            self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            self.inputs = {n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT}
            self.outputs = [n for n in self.names if n not in self.inputs]
            if not 0 <= profile_index < self.engine.num_optimization_profiles:
                raise ValueError("Invalid optimization profile")
            for name in self.names:
                if (self.engine.is_shape_inference_io(name) or self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
                        or self.engine.get_tensor_format(name, profile_index) != trt.TensorFormat.LINEAR):
                    raise ValueError(f"Unsupported shape/host/nonlinear tensor: {name}")
            self.dtypes = {n: np.dtype(trt.nptype(self.engine.get_tensor_dtype(n))) for n in self.names}
            self.stream.__enter__()
            if not self.context.set_optimization_profile_async(profile_index, self.stream.handle):
                raise RuntimeError("Could not select optimization profile")
            self.stream.synchronize()
        except BaseException:
            self.close()
            raise

    def _select_device(self) -> None:
        checked(self.cuda.cudaSetDevice(self.device_id))

    def _shapes(self, inputs: dict[str, tuple[tuple[int, ...], np.dtype]]) -> dict[str, tuple[int, ...]]:
        if self.closed or self.context is None:
            raise RuntimeError("Engine closed")
        if inputs.keys() != self.inputs:
            raise ValueError(f"Expected {self.inputs}, received {set(inputs)}")
        for name, (shape, dtype) in inputs.items():
            if dtype != self.dtypes[name] or any(d <= 0 for d in shape):
                raise ValueError(f"Invalid dtype or shape for {name}: {dtype}, {shape}")
            if not self.context.set_input_shape(name, shape):
                raise ValueError(f"Shape outside profile: {name}: {shape}")
        unresolved = self.context.infer_shapes()
        if unresolved:
            raise ValueError(f"Unresolved shapes: {unresolved}")
        shapes = {n: tuple(self.context.get_tensor_shape(n)) for n in self.outputs}
        if any(any(d <= 0 for d in shape) for shape in shapes.values()):
            raise ValueError("Data-dependent or empty outputs require a dedicated output allocator; unsupported in this runtime")
        return shapes

    def _buffer(self, name: str, size: int) -> int:
        old = self.buffers.get(name)
        if old is None or old.size < size:
            new = CudaBuffer(size).__enter__()
            try:
                if old is not None:
                    old.close()
            except BaseException:
                new.close()
                raise
            self.buffers[name] = new
        return self.buffers[name].ptr

    def _bind(self, name: str, ptr: int) -> None:
        if not self.context.set_tensor_address(name, ptr):
            raise RuntimeError(f"Unable to bind TensorRT tensor {name}")

    def _launch(self) -> None:
        if not self.context.execute_async_v3(self.stream.handle):
            raise RuntimeError("TensorRT execution failed")

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run host or contiguous CUDA DLPack inputs; return independently owned outputs.

        Host path reuses device buffers. Device output allocates independent storage,
        not a view of the reusable scratch buffer. The producer synchronizes before
        returning; consumers must obey normal DLPack stream/ownership rules.
        """
        with self.lock:
            self._select_device()
            arrays: dict[str, np.ndarray] = {}
            views: dict[str, Any] = {}
            specs = {}
            for name, value in inputs.items():
                if isinstance(value, np.ndarray):
                    array = np.ascontiguousarray(value)
                    arrays[name] = array
                    specs[name] = (array.shape, array.dtype)
                else:
                    # Optional official CUDA interoperability, not Torch/CuPy.
                    from cuda.core.utils import StridedMemoryView
                    view = StridedMemoryView.from_dlpack(value, stream_ptr=int(self.stream.handle))
                    if view.device_id != self.device_id or not _is_contiguous(view.shape, view.strides):
                        raise ValueError(f"Expected contiguous DLPack input on CUDA device {self.device_id}: {name}")
                    if view.dtype is None:
                        raise ValueError(f"Missing input dtype: {name}")
                    views[name] = view
                    specs[name] = (tuple(view.shape), np.dtype(view.dtype))
            shapes = self._shapes(specs)
            owners = []
            outputs = {}
            try:
                for name, array in arrays.items():
                    ptr = self._buffer(name, array.nbytes)
                    self._bind(name, ptr)
                    checked(self.cuda.cudaMemcpyAsync(ptr, array.ctypes.data, array.nbytes,
                        self.cuda.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream.handle))
                for name, view in views.items():
                    self._bind(name, int(view.ptr))
                for name, shape in shapes.items():
                    dtype = self.dtypes[name]
                    size = prod(shape) * dtype.itemsize
                    if self.offload_to_numpy:
                        outputs[name] = np.empty(shape, dtype=dtype)
                        self._bind(name, self._buffer(name, size))
                    else:
                        from cuda.core import Buffer
                        from cuda.core.utils import StridedMemoryView
                        owner = _OwnedAllocation(size, self.device_id)
                        owners.append(owner)
                        buffer = Buffer.from_handle(owner.ptr, size, owner=owner)
                        outputs[name] = StridedMemoryView.from_buffer(buffer, shape, itemsize=dtype.itemsize, dtype=dtype)
                        self._bind(name, owner.ptr)
                self._launch()
                if self.offload_to_numpy:
                    for name, array in outputs.items():
                        checked(self.cuda.cudaMemcpyAsync(array.ctypes.data, self.buffers[name].ptr, array.nbytes,
                            self.cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream.handle))
                self.stream.synchronize()
            except BaseException:
                # Never release memory while queued work can still access it.
                self.stream.synchronize()
                for owner in owners:
                    owner.close()
                raise
            return outputs

    def run_device(self, inputs: dict[str, DeviceTensor], outputs: dict[str, DeviceTensor]) -> None:
        """Execute into caller-owned device buffers, with no CPU data transfers.

        The caller must finish producing inputs before the call, provide nonoverlapping
        same-device valid allocations, and keep them alive until this method returns.
        This is a synchronous ownership boundary, not a zero-sync API.
        """
        from math import prod

        with self.lock:
            self._select_device()
            shapes = self._shapes({n: (a.shape, a.dtype) for n, a in inputs.items()})
            if set(outputs) != set(shapes):
                raise ValueError("Supply every output device allocation")
            for n, a in outputs.items():
                if a.shape != shapes[n] or a.dtype != self.dtypes[n]:
                    raise ValueError(f"Output shape/dtype mismatch: {n}")
            regions = []
            for n, a in (inputs | outputs).items():
                size = prod(a.shape) * a.dtype.itemsize
                if a.ptr <= 0 or a.capacity < size:
                    raise ValueError(f"Invalid device allocation: {n}")
                if any(a.ptr < end and start < a.ptr + size for start, end in regions):
                    raise ValueError("Overlapping device buffers are unsupported")
                regions.append((a.ptr, a.ptr + size))
                self._bind(n, a.ptr)
            try:
                self._launch()
            finally:
                self.stream.synchronize()

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self._select_device()
            self.closed = True
            failures = []
            try:
                self.stream.close()
            except Exception as exc:
                failures.append(exc)
            self.context = self.engine = self.runtime = None
            for buffer in self.buffers.values():
                try:
                    buffer.close()
                except Exception as exc:
                    failures.append(exc)
            self.buffers.clear()
            if failures:
                raise ExceptionGroup("TensorRT resource cleanup failed", failures)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
