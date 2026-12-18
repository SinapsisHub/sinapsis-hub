"""Exercise the synchronous adapter inside an active asyncio loop without Apple hardware."""
import asyncio
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from sinapsis_coreai import runtime


def test_native_worker_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """All native operations use one worker thread and one loop, not the caller."""
    calls = []

    async def infer(_self, inputs):
        calls.append(("infer", get_ident(), asyncio.get_running_loop()))
        return {"y": inputs["x"] + 1}

    async def exited(*_args):
        calls.append(("close", get_ident(), asyncio.get_running_loop()))

    async def opened(self, _path, _name):
        calls.append(("open", get_ident(), asyncio.get_running_loop()))

        class Context:
            __aexit__ = staticmethod(exited)

        self.context = Context()

    monkeypatch.setattr(runtime, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(runtime, "platform", SimpleNamespace(machine=lambda: "arm64"))
    monkeypatch.setattr(runtime.ModelRuntime, "_open", opened)
    monkeypatch.setattr(runtime.ModelRuntime, "_infer", infer)

    async def run():
        caller = get_ident()
        caller_loop = asyncio.get_running_loop()
        model = runtime.ModelRuntime(Path("test.aimodel"))
        try:
            for _ in range(2):
                np.testing.assert_array_equal(model.run({"x": np.array([2])})["y"], [3])
        finally:
            model.close()
            model.close()
        assert all(t != caller and loop is not caller_loop for _, t, loop in calls)
        assert len({t for _, t, _ in calls}) == 1
        assert len({id(loop) for _, _, loop in calls}) == 1
        assert [name for name, _, _ in calls] == ["open", "infer", "infer", "close"]
        with pytest.raises(RuntimeError, match="closed"):
            model.run({"x": np.array([2])})

    asyncio.run(run())
