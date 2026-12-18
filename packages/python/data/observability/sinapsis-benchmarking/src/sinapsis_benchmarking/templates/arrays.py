"""Repeatable numeric fixture input and safe packet-output snapshots."""
from io import BytesIO
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sinapsis.data_transport import DataContainer, FilePacket, ImagePacket, TextPacket
from sinapsis.template import OutputTypes, Template, TemplateAttributeType, TemplateAttributes, UIPropertiesMetadata

from sinapsis_benchmarking.evidence import ArrayCollection, atomic_bytes, json_bytes, output_path


class ArraySource(BaseModel):
    """Load one numeric array into the explicitly selected semantic packet."""

    model_config = ConfigDict(extra="forbid")
    path: Path
    key: str | None = None
    collection: ArrayCollection = "images"


class NumpyArrayPacketInputAttributes(TemplateAttributes):
    """Configure a repeatable local fixture reader.

    Attributes:
        sources (list[ArraySource]): Ordered NPY files or explicitly keyed NPZ entries.
        cache_arrays (bool): Replay a stable in-memory snapshot until reset, shutdown, or source changes.
        copy_on_read (bool): Give each packet its own writable array. False with caching shares
            immutable array content; downstream templates must not mutate that content in place.
    """

    sources: list[ArraySource] = Field(min_length=1)
    cache_arrays: bool = False
    copy_on_read: bool = True


def read_array(source: ArraySource) -> np.ndarray:
    """Read trusted numeric fixture files without pickle or inferred modality."""
    path = source.path.expanduser().resolve(strict=True)
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded:
            if source.key is None or source.key not in loaded.files:
                raise ValueError(f"NPZ requires an explicit existing entry: {path}")
            value = loaded[source.key]
    else:
        if source.key is not None:
            raise ValueError("NPY input cannot have an NPZ key")
        value = loaded
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf" or value.size == 0:
        raise ValueError(f"Expected a nonempty real numeric array: {path}")
    return np.ascontiguousarray(value)


class NumpyArrayPacketInput(Template):
    """Append new image/text packets from NPY/NPZ fixtures or in-memory snapshots.

    This is a data source, not an inference adapter. Arrays remain numeric packet
    contents; NPZ keys identify file entries only. Existing packets are preserved.
    Cached replay changes the source of the arrays, not the packet lifecycle.
    Use an empty input for repeated standalone benchmark subagents.
    """

    AttributesBaseModel = NumpyArrayPacketInputAttributes
    attributes: NumpyArrayPacketInputAttributes
    UIProperties = UIPropertiesMetadata(category="Data", output_type=OutputTypes.MULTIMODAL,
                                       tags=["numpy", "reader"])

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        self._cache_key: tuple[tuple[Path, str | None], ...] | None = None
        self._cached_arrays: list[np.ndarray] = []

    def _read_inputs(self) -> list[np.ndarray]:
        attrs = self.attributes
        if not attrs.cache_arrays:
            self._clear_cache()
            return [read_array(source) for source in attrs.sources]

        key = tuple((source.path, source.key) for source in attrs.sources)
        if key != self._cache_key:
            cached = []
            for source in attrs.sources:
                array = read_array(source)
                # Immutable backing prevents downstream in-place writes from corrupting
                # subsequent benchmark iterations, even if writeable is set explicitly.
                cached.append(np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape))
            self._cached_arrays = cached
            self._cache_key = key
        return self._cached_arrays

    def execute(self, container: DataContainer) -> DataContainer:
        """Create fresh packets while optionally replaying immutable cached content."""
        attrs = self.attributes
        pending = []
        values = self._read_inputs()
        for source, value in zip(attrs.sources, values, strict=True):
            cls = ImagePacket if source.collection == "images" else TextPacket
            content = value.copy() if attrs.copy_on_read else value
            pending.append((source.collection, cls(content=content, source=str(source.path))))
        for collection, packet in pending:
            getattr(container, collection).append(packet)
        return container

    def _clear_cache(self) -> None:
        self._cache_key = None
        self._cached_arrays = []

    def reset_state(self, template_name: str | None = None) -> None:
        """Discard replay snapshots so the next execution reads current files."""
        self._clear_cache()
        super().reset_state(template_name)

    def _shut_down(self) -> None:
        self._clear_cache()


class PacketArraySnapshotAttributes(TemplateAttributes):
    """Persist numeric packet outputs for cross-environment comparison.

    Attributes:
        collection (ArrayCollection): Packet collection containing output arrays.
        indices (list[int] | None): Explicit ordered output packet positions; None selects all.
        benchmark_template (str | None): BenchmarkEnd instance; capture only the final invocation.
        workload_id (str | None): Explicit sample ID for a standalone snapshot (no content verification).
        output_path (str): NPZ destination.
        overwrite (bool): Permit replacing an existing snapshot.
    """

    collection: ArrayCollection = "images"
    indices: list[int] | None = None
    benchmark_template: str | None = None
    workload_id: str | None = None
    output_path: str
    overwrite: bool = False


class PacketArraySnapshot(Template):
    """Save ordered output arrays and a small sample manifest, preserving the packets.

    No automatic device-to-host transfers. Insert an explicit conversion template
    upstream for a device payload. A tied benchmark captures only the final run;
    this is a single-input smoke comparison, not dataset-level accuracy.
    """

    AttributesBaseModel = PacketArraySnapshotAttributes
    attributes: PacketArraySnapshotAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.MULTIMODAL,
                                       tags=["benchmark", "numpy", "snapshot"])

    def execute(self, container: DataContainer) -> DataContainer:
        attrs = self.attributes
        if attrs.benchmark_template is not None:
            measurement = self._get_generic_data(container, attrs.benchmark_template)
            if not isinstance(measurement, dict):
                raise ValueError("Missing BenchmarkEnd measurement")
            if not measurement["complete"]:
                return container
            workload, digest = measurement["workload_id"], measurement["fingerprint"]
        else:
            if not attrs.workload_id:
                raise ValueError("Standalone snapshots require an explicit workload_id")
            workload, digest = attrs.workload_id, None
        path = output_path(attrs.output_path, ".npz", attrs.overwrite)
        packets = getattr(container, attrs.collection)
        if attrs.indices is not None:
            if not attrs.indices or len(set(attrs.indices)) != len(attrs.indices) or any(i < 0 or i >= len(packets) for i in attrs.indices):
                raise ValueError("Invalid snapshot packet indices")
            packets = [packets[i] for i in attrs.indices]
        if not packets:
            raise ValueError("Snapshot has no output packets")
        arrays = {}
        for i, packet in enumerate(packets):
            value = packet.content
            if not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf" or not value.size:
                raise TypeError("Snapshot requires nonempty CPU numerical arrays; use explicit DLPack/host transfer")
            if not np.isfinite(value).all():
                raise ValueError("Snapshot contains nonfinite model output")
            arrays[f"packet_{i:06d}"] = value
        manifest = {
            "schema_version": 1, "kind": "packet_array_snapshot", "workload_id": workload,
            "input_fingerprint": digest, "collection": attrs.collection,
            "keys": list(arrays),
        }
        stream = BytesIO()
        np.savez_compressed(stream, manifest=np.frombuffer(json_bytes(manifest), dtype=np.uint8), **arrays)
        atomic_bytes(path, stream.getvalue(), attrs.overwrite)
        container.files.append(FilePacket(content=str(path), source=self.instance_name))
        return container
