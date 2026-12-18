"""Bracket a graph segment; repeat through existing Agent/ForLoop orchestration."""
import os
from time import perf_counter_ns

from pydantic import Field
from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_benchmarking.evidence import (
    Collection, Sample, Sync, atomic_bytes, build_timing_report, output_path, packet_fingerprint, synchronize,
)


class BenchmarkStartAttributes(TemplateAttributes):
    """Start a local timing interval.

    Attributes:
        collection (Collection): Input packets counted per invocation.
        fingerprint (bool): Hash ordered CPU array or string contents outside the interval.
        expected_items (int | None): Optional fixed number of workload packets per invocation.
        sync (Sync): Optional accelerator fence before and after the interval.
        device_id (int): CUDA ordinal when synchronizing.
    """

    collection: Collection = "images"
    fingerprint: bool = True
    expected_items: int | None = Field(default=None, gt=0)
    sync: Sync = "none"
    device_id: int = Field(default=0, ge=0)


class BenchmarkStart(Template):
    """Record a scalar, process-local clock marker, without changing packet content."""

    AttributesBaseModel = BenchmarkStartAttributes
    attributes: BenchmarkStartAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.MULTIMODAL,
                                       tags=["benchmark", "latency"])

    def execute(self, container: DataContainer) -> DataContainer:
        attrs = self.attributes
        packets = getattr(container, attrs.collection)
        if not packets:
            raise ValueError(f"BenchmarkStart requires nonempty {attrs.collection}")
        if attrs.expected_items is not None and len(packets) != attrs.expected_items:
            raise ValueError(f"Expected {attrs.expected_items} {attrs.collection} packets, got {len(packets)}")
        key = self.instance_name
        if key in container.generic_data:
            raise ValueError(f"Unconsumed timing marker {key}")
        digest = packet_fingerprint(packets, attrs.collection) if attrs.fingerprint else None
        synchronize(attrs.sync, attrs.device_id)
        self._set_generic_data(container, {
            "pid": os.getpid(), "collection": attrs.collection, "items": len(packets),
            "fingerprint": digest, "sync": attrs.sync, "device_id": attrs.device_id,
            "start_ns": perf_counter_ns(),
        })
        return container


class BenchmarkEndAttributes(TemplateAttributes):
    """Collect a finite benchmark and publish one JSON FilePacket.

    Attributes:
        start_template (str): Upstream BenchmarkStart instance name.
        label (str): Human-readable model/device configuration.
        workload_id (str): Shared identifier for the workload and generation settings.
        scope (str): What is inside the timed graph interval.
        warmup (int): Number of initial calls excluded.
        runs (int): Number of subsequent measured calls required.
        artifact_path (str | None): Optional model file/directory for logical footprint.
        output_path (str): Local JSON report file.
        overwrite (bool): Permit replacing an existing report.
    """

    start_template: str = Field(min_length=1)
    label: str = Field(min_length=1)
    workload_id: str = Field(min_length=1)
    scope: str = "inference_template"
    warmup: int = Field(default=5, ge=0)
    runs: int = Field(default=20, gt=0, le=100_000)
    artifact_path: str | None = None
    output_path: str
    overwrite: bool = False


class BenchmarkEnd(Template):
    """Accumulate timings across invocations, emit exactly one final report.

    The preceding inference must have completed (use a fence for async work).
    Warmups never enter the report. Only scalar metric state is stored in the
    instance. Run-scoped timing markers are removed from the current container.
    Reset before a different benchmark. Does not schedule or copy any data.
    """

    AttributesBaseModel = BenchmarkEndAttributes
    attributes: BenchmarkEndAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.MULTIMODAL,
                                       tags=["benchmark", "latency"])

    def __init__(self, attributes):
        super().__init__(attributes)
        self._samples: list[Sample] = []
        self._seen = 0
        self._signature = None
        self._destination = output_path(self.attributes.output_path, ".json", self.attributes.overwrite)

    def execute(self, container: DataContainer) -> DataContainer:
        attrs = self.attributes
        marker = self._get_generic_data(container, attrs.start_template)
        if not isinstance(marker, dict) or marker.get("pid") != os.getpid():
            raise ValueError("BenchmarkEnd requires a matching BenchmarkStart in the same local process")
        if self._seen >= attrs.warmup + attrs.runs:
            raise RuntimeError("Benchmark already completed; reset or start a new agent")
        synchronize(marker["sync"], marker["device_id"])
        elapsed_ms = (perf_counter_ns() - marker["start_ns"]) / 1e6
        signature = (marker["collection"], marker["sync"], marker["device_id"])
        if self._signature is not None and signature != self._signature:
            raise ValueError("Benchmark timing configuration changed during the run")
        self._signature = signature
        packets = getattr(container, marker["collection"])
        if len(packets) != marker["items"]:
            raise ValueError("Timed graph changed packet count; use an appropriate workload collection")
        sample = Sample(latency_ms=elapsed_ms, items=marker["items"], fingerprint=marker["fingerprint"])
        if marker["collection"] == "llm_conversations":
            if any(not getattr(p, "response", None) for p in packets):
                raise ValueError("Benchmark requires completed, nonempty conversation responses")
            usages = [getattr(p, "usage", None) for p in packets]
            for name in ("input_tokens", "output_tokens"):
                counts = [getattr(u, name, None) for u in usages]
                if all(c is not None for c in counts):
                    setattr(sample, name, sum(counts))
            for p in packets:
                perf = getattr(p, "performance", None)
                if perf is not None:
                    for name, target in (("latency_seconds", sample.request_latencies_ms),
                                         ("time_to_first_token", sample.ttft_ms)):
                        val = getattr(perf, name, None)
                        if val is not None and val >= 0:
                            target.append(1000 * val)
            # Revalidate after populating optional packet-reported metrics.
            sample = Sample.model_validate(sample.model_dump())
        measured = self._seen >= attrs.warmup
        pending = [*self._samples, sample] if measured else self._samples
        complete = len(pending) == attrs.runs
        if complete:
            report = build_timing_report(
                label=attrs.label, workload_id=attrs.workload_id, scope=attrs.scope,
                collection=signature[0], sync=signature[1], device_id=signature[2], warmup=attrs.warmup,
                samples=pending, artifact=attrs.artifact_path,
            )
            atomic_bytes(self._destination, (report.model_dump_json(indent=2) + "\n").encode(), attrs.overwrite)
            container.files.append(FilePacket(content=str(self._destination), source=self.instance_name))
            self.logger.info(f"Completed {attrs.label}: {report.summary}")
        self._samples, self._seen = pending, self._seen + 1
        del container.generic_data[attrs.start_template]
        # Small structured per-container instrumentation, not a model-input payload.
        self._set_generic_data(container, {
            "complete": complete, "workload_id": attrs.workload_id,
            "fingerprint": sample.fingerprint, "measured": measured,
        })
        return container

    def reset_state(self, template_name: str | None = None) -> None:
        super().reset_state(template_name)
        self._samples = []
        self._seen = 0
        self._signature = None
        self._destination = output_path(self.attributes.output_path, ".json", self.attributes.overwrite)
