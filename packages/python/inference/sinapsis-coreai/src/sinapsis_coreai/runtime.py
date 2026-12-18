"""Synchronous packet inference over an asynchronous native Core AI executable."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import platform
import sys
from threading import RLock

import numpy as np


class ModelRuntime:
    """Keep one executable and its private event loop on a dedicated thread.

    The caller waits synchronously for the native operation to complete, including
    when the agent is invoked by a CLI already running an asyncio event loop.
    No packets, agent execution or scheduling decisions enter the worker.
    """

    def __init__(self, model_path: Path, function_name: str = "main") -> None:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError("Core AI execution requires supported Apple Silicon macOS")
        self._lock = RLock()
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sinapsis-coreai")
        try:
            self._executor.submit(self._start, model_path, function_name).result()
        except BaseException:
            self._closed = True
            self._executor.shutdown(wait=True)
            raise

    def _start(self, path: Path, function_name: str) -> None:
        self.runner = asyncio.Runner()
        self.context = None
        self.function = None
        try:
            self.runner.run(self._open(path, function_name))
        except BaseException:
            self._finish()
            raise

    async def _open(self, path: Path, function_name: str) -> None:
        from coreai.authoring import AIModelAsset

        ctx = AIModelAsset.load(path).executable()
        model = await ctx.__aenter__()
        self.context = ctx
        self.function = model.load_function(function_name)

    async def _infer(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        from coreai.runtime import NDArray

        if self.function is None:
            raise RuntimeError("Executable closed")
        if set(inputs) != set(self.function.desc.input_names):
            raise ValueError("Incorrect Core AI input names")
        result = await self.function({name: NDArray(value) for name, value in inputs.items()})
        return {name: np.array(value.numpy(), copy=True) for name, value in result.items()}

    def _run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.runner.run(self._infer(inputs))

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run one synchronous inference while retaining the native executable."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Executable closed")
            return self._executor.submit(self._run, inputs).result()

    def _finish(self) -> None:
        try:
            if self.context is not None:
                ctx, self.context = self.context, None
                self.function = None
                self.runner.run(ctx.__aexit__(None, None, None))
        finally:
            self.runner.close()

    def close(self) -> None:
        """Release native resources on their owning thread, once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._executor.submit(self._finish).result()
            finally:
                self._executor.shutdown(wait=True)
