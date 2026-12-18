import sys
from types import ModuleType, SimpleNamespace

import pytest
from sinapsis_tensorrt.cuda import CudaBuffer, CudaStream


def test_owned_resources(monkeypatch):
    calls = []
    runtime = SimpleNamespace(cudaError_t=SimpleNamespace(cudaSuccess=0),
        cudaMalloc=lambda size: (0, 123), cudaFree=lambda ptr: (calls.append(("free", ptr)) or 0,),
        cudaStreamCreate=lambda: (0, 456), cudaStreamSynchronize=lambda stream: (calls.append(("sync", stream)) or 0,),
        cudaStreamDestroy=lambda stream: (calls.append(("destroy", stream)) or 0,))
    cuda = ModuleType("cuda"); bindings = ModuleType("cuda.bindings"); bindings.runtime = runtime; cuda.bindings = bindings
    monkeypatch.setitem(sys.modules, "cuda", cuda); monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    with CudaBuffer(16) as buffer:
        assert buffer.ptr == 123
        with CudaStream() as stream:
            assert stream.handle == 456
    buffer.close()
    assert calls == [("sync", 456), ("destroy", 456), ("free", 123)]
