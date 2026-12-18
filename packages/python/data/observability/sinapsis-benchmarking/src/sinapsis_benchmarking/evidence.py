"""Backend-neutral evidence; never serialize live containers or backend tensors."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Collection = Literal["images", "texts", "audios", "time_series", "llm_conversations"]
ArrayCollection = Literal["images", "texts"]
Sync = Literal["none", "cuda", "torch_cuda", "torch_mps"]


class StrictModel(BaseModel):
    """Reject unexpected report fields and nonfinite numbers."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Sample(StrictModel):
    latency_ms: float = Field(gt=0)
    items: int = Field(gt=0)
    fingerprint: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    request_latencies_ms: list[float] = Field(default_factory=list)
    ttft_ms: list[float] = Field(default_factory=list)


class TimingReport(StrictModel):
    schema_version: Literal[1] = 1
    kind: Literal["agent_latency"] = "agent_latency"
    label: str
    workload_id: str
    scope: str
    collection: Collection
    sync: Sync
    device_id: int = Field(ge=0)
    warmup: int = Field(ge=0)
    samples: list[Sample] = Field(min_length=1)
    platform: str
    machine: str
    artifact: str | None = None
    artifact_bytes: int | None = Field(default=None, ge=0)
    summary: dict[str, float | int]


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def packet_fingerprint(packets: Iterable, collection: Collection) -> str:
    """Hash precisely the ordered CPU input contents, dtype and shape; never offload devices.

    Conversation fingerprints include the current prompt and system prompt, not hidden
    history or multimodal context. Declare those in workload_id or fingerprint other inputs
    in a separate workflow; this is not proof of identical generation configuration.
    """
    h = hashlib.sha256()
    for packet in packets:
        content = packet.content
        if isinstance(content, np.ndarray):
            if content.dtype.kind not in "biufc":
                raise TypeError("Benchmark fingerprint requires a numeric NumPy array")
            value = np.ascontiguousarray(content)
            header = json_bytes([value.dtype.str, list(value.shape)])
            data = memoryview(value).cast("B")
            h.update(len(header).to_bytes(8, "big") + header)
            h.update(len(data).to_bytes(8, "big"))
            h.update(data)
        elif isinstance(content, str):
            data = json_bytes([content, getattr(packet, "system_prompt", None) if collection == "llm_conversations" else None])
            h.update(b"text" + len(data).to_bytes(8, "big") + data)
        else:
            raise TypeError("Fingerprint supports CPU NumPy arrays or strings; set fingerprint=false for other payloads")
    return h.hexdigest()


def atomic_bytes(path: Path, data: bytes, overwrite: bool) -> None:
    """Publish a local artifact atomically, without clobbering concurrent runs by default."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as writer:
            tmp = Path(writer.name)
            writer.write(data)
        if overwrite:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def output_path(value: str | Path, suffix: str, overwrite: bool) -> Path:
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() != suffix:
        raise ValueError(f"Expected {suffix} output path: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}")
    return path


def file_source(container, path: str | None, index: int | None) -> Path:
    if (path is None) == (index is None):
        raise ValueError("Specify exactly one path or FilePacket index")
    if path is None:
        if index is None or not 0 <= index < len(container.files):
            raise ValueError("Configured FilePacket index is not available")
        path = container.files[index].content
    if not isinstance(path, (str, Path)):
        raise TypeError("FilePacket must reference a local file or directory")
    return Path(path).expanduser().resolve(strict=True)


def artifact_size(path: Path | None) -> int | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(path)
    return path.stat().st_size if path.is_file() else sum(
        p.stat().st_size for p in path.rglob("*") if p.is_file() and ".cache" not in p.relative_to(path).parts
    )


def summarize(samples: list[Sample]) -> dict[str, int | float]:
    latency = [s.latency_ms for s in samples]
    total_s = sum(latency) / 1000
    items = sum(s.items for s in samples)
    summary = {
        "runs": len(samples), "items": items, "mean_ms": statistics.mean(latency),
        "median_ms": statistics.median(latency), "p95_ms": float(np.percentile(latency, 95)),
        "min_ms": min(latency), "max_ms": max(latency), "items_per_second": items / total_s,
    }
    if all(s.input_tokens is not None for s in samples):
        summary["input_tokens"] = sum(int(s.input_tokens or 0) for s in samples)
    if all(s.output_tokens is not None for s in samples):
        tokens = sum(int(s.output_tokens or 0) for s in samples)
        summary["output_tokens"] = tokens
        summary["output_tokens_per_second"] = tokens / total_s
    ttft = [v for s in samples for v in s.ttft_ms]
    if ttft:
        summary["ttft_count"] = len(ttft)
        summary["median_ttft_ms"] = statistics.median(ttft)
        summary["p95_ttft_ms"] = float(np.percentile(ttft, 95))
    return summary


def build_timing_report(*, label, workload_id, scope, collection, sync, device_id, warmup, samples, artifact):
    path = Path(artifact).expanduser().resolve() if artifact else None
    return TimingReport(
        label=label, workload_id=workload_id, scope=scope, collection=collection, sync=sync,
        device_id=device_id, warmup=warmup, samples=samples, platform=platform.platform(),
        machine=platform.machine(), artifact=str(path) if path else None,
        artifact_bytes=artifact_size(path), summary=summarize(samples),
    )


def compare_timing(base: TimingReport, candidate: TimingReport, allow_unverified: bool = False) -> dict:
    for key in ("kind", "workload_id", "scope", "collection", "warmup"):
        if getattr(base, key) != getattr(candidate, key):
            raise ValueError(f"Incompatible benchmark {key}")
    if len(base.samples) != len(candidate.samples):
        raise ValueError("Different measured run counts")
    if [s.items for s in base.samples] != [s.items for s in candidate.samples]:
        raise ValueError("Different per-run workload counts")
    a = [s.fingerprint for s in base.samples]
    b = [s.fingerprint for s in candidate.samples]
    verified = all(a) and all(b)
    if verified and a != b:
        raise ValueError("Benchmark input fingerprints differ")
    if not verified and not allow_unverified:
        raise ValueError("Unverified input content; set allow_unverified_workload only for intentionally matched device inputs")
    for report in (base, candidate):
        if report.summary != summarize(report.samples):
            raise ValueError("Benchmark summary does not match raw measured samples")
    result = {
        "schema_version": 1, "kind": "agent_latency_comparison",
        "reference": base.model_dump(), "candidate": candidate.model_dump(),
        "content_fingerprints_matched": bool(verified),
        "mean_speedup": base.summary["mean_ms"] / candidate.summary["mean_ms"],
        "median_speedup": base.summary["median_ms"] / candidate.summary["median_ms"],
        "p95_speedup": base.summary["p95_ms"] / candidate.summary["p95_ms"],
        "same_platform": (base.platform, base.machine) == (candidate.platform, candidate.machine),
        "same_sync_policy": (base.sync, base.device_id) == (candidate.sync, candidate.device_id),
    }
    if base.artifact_bytes and candidate.artifact_bytes is not None:
        result["artifact_size_reduction_fraction"] = 1 - candidate.artifact_bytes / base.artifact_bytes
    return result


def synchronize(policy: Sync, device_id: int) -> None:
    """Explicit optional fence; host-blocking predictions normally use none."""
    if policy == "none":
        return
    if policy == "cuda":
        from cuda.bindings import runtime

        def checked(result):
            if result[0] != runtime.cudaError_t.cudaSuccess:
                raise RuntimeError(f"CUDA benchmark synchronization failed: {result[0]}")
            return result[1] if len(result) > 1 else None

        old = checked(runtime.cudaGetDevice())
        try:
            if old != device_id:
                checked(runtime.cudaSetDevice(device_id))
            checked(runtime.cudaDeviceSynchronize())
        finally:
            if old != device_id:
                checked(runtime.cudaSetDevice(old))
    elif policy == "torch_cuda":
        import torch

        torch.cuda.synchronize(device_id)
    elif policy == "torch_mps":
        import torch

        torch.mps.synchronize()
    else:
        raise ValueError(f"Unknown synchronization policy {policy}")
