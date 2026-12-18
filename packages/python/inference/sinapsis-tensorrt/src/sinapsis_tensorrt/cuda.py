"""Small owned CUDA resources for persistent native TensorRT execution."""
from typing import Any, Self


def checked(result: tuple[Any, ...]) -> Any:
    """Check a CUDA Runtime API result and unwrap its returned value(s)."""
    from cuda.bindings import runtime

    status, *values = result
    if status != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f'CUDA Runtime API failed: {status}')
    if len(values) == 1:
        return values[0]
    return tuple(values) if values else None


class CudaBuffer:
    """Own a device allocation; borrowed device pointers are never freed here."""

    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError('CUDA allocation size must be positive')
        self.size = size
        self.ptr: int | None = None

    def __enter__(self) -> Self:
        from cuda.bindings import runtime

        if self.ptr is not None:
            raise RuntimeError('CUDA buffer already allocated')
        self.ptr = int(checked(runtime.cudaMalloc(self.size)))
        return self

    def close(self) -> None:
        """Release the owned allocation once."""
        from cuda.bindings import runtime

        if self.ptr is not None:
            checked(runtime.cudaFree(self.ptr))
            self.ptr = None

    def __exit__(self, *exc: Any) -> None:
        self.close()


class CudaStream:
    """Own a CUDA stream, synchronizing only at explicit validation boundaries."""

    def __init__(self) -> None:
        self.handle: int | None = None

    def __enter__(self) -> Self:
        from cuda.bindings import runtime

        if self.handle is not None:
            raise RuntimeError('CUDA stream already initialized')
        self.handle = int(checked(runtime.cudaStreamCreate()))
        return self

    def synchronize(self) -> None:
        """Wait for submitted work."""
        from cuda.bindings import runtime

        if self.handle is None:
            raise RuntimeError('CUDA stream not initialized')
        checked(runtime.cudaStreamSynchronize(self.handle))

    def close(self) -> None:
        """Synchronize then release the stream, even when synchronization fails."""
        from cuda.bindings import runtime

        if self.handle is not None:
            try:
                self.synchronize()
            finally:
                checked(runtime.cudaStreamDestroy(self.handle))
                self.handle = None

    def __exit__(self, *exc: Any) -> None:
        self.close()
