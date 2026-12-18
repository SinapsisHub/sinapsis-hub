"""Packet-native inference lifecycle; backend tensors never define Agent edges."""
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import RLock
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, model_validator
from sinapsis.data_transport import DataContainer
from sinapsis.template import Template, TemplateAttributes, TemplateAttributeType

from sinapsis_inference_base.arrays import image_input

PacketCollection = Literal["images", "texts", "audios", "time_series"]


class PacketInput(BaseModel):
    """Select packet content for a model input. None means aligned per-packet calls.

    A fixed index is broadcast across calls; no container is copied or split.
    Model names are local bindings, never keys in generic_data.
    """

    collection: PacketCollection = "images"
    index: int | None = Field(default=None, ge=0)


class PacketOutput(BaseModel):
    """Write numerical output to an existing packet, retaining its identity.

    A None name selects the sole model output. Override post_process_data for
    derived packets, semantic annotations, or model-specific transformations.
    """

    name: str | None = None
    collection: PacketCollection = "images"
    index: int | None = Field(default=None, ge=0)


class Runtime(Protocol):
    """Internal execution interface; payload representation is backend-specific."""

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]: ...
    def close(self) -> None: ...


class InferenceAttributes(TemplateAttributes):
    """Common configuration for inference over existing packets.

    Attributes:
        model_path (Path): Trusted local preconverted model.
        input_bindings (dict): Model input name to packet collection/index.
        output_bindings (list): Model output to existing packet collection/index.
    """

    model_path: Path
    input_bindings: dict[str, PacketInput] = Field(default_factory=lambda: {"images": PacketInput()})
    output_bindings: list[PacketOutput] = Field(default_factory=lambda: [PacketOutput()])

    @model_validator(mode="after")
    def validate_bindings(self) -> "InferenceAttributes":
        if not self.input_bindings or any(not name for name in self.input_bindings):
            raise ValueError("Supply at least one nonempty model input name")
        names = [binding.name for binding in self.output_bindings]
        if len(names) != len(set(names)) or (None in names and len(names) != 1):
            raise ValueError("Output bindings must be unique; an unnamed binding requires one output")
        return self


class GraphInferenceBase(Template):
    """One DataContainer in/out; persistent runtime, overridable packet processing.

    Default inference pairs equally sized selected packet collections in order.
    Indexed inputs are broadcast. All selected collections empty is a no-op;
    missing or unequal required collections raise. The default postprocessing
    replaces selected packet content with raw numerical outputs, retaining identity,
    other fields and unrelated packets. Existing geometry annotations are NOT
    transformed: specialize post_process_data when the task changes their meaning.
    Model-specific batching/decoding and new packet creation belong in overrides.
    """

    AttributesBaseModel = InferenceAttributes
    attributes: InferenceAttributes

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        self._runtime: Runtime | None = None
        self._lock = RLock()

    @abstractmethod
    def load_runtime(self) -> Runtime:
        """Open the backend without importing conversion SDKs."""

    def infer(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Execute one local invocation. No implicit host conversion."""
        with self._lock:
            if self._runtime is None:
                self._runtime = self.load_runtime()
            return self._runtime.run(inputs)

    def pre_process_data(self, container: DataContainer) -> list[dict[str, Any]] | Mapping[str, Any]:
        """Select aligned packet contents; internal mappings live only in this call."""
        bindings = self.attributes.input_bindings
        if len(bindings) == 1:
            # With one binding there are no packet collections to align.
            name, binding = next(iter(bindings.items()))
            packets = getattr(container, binding.collection)
            if not packets:
                return []
            index = binding.index
            if index is None:
                return [{name: packet.content} for packet in packets]
            if index >= len(packets):
                raise ValueError(f"Missing packet {binding.collection}[{index}] for {name}")
            return [{name: packets[index].content}]

        collections = {name: getattr(container, b.collection) for name, b in bindings.items()}
        if not any(collections.values()):
            return []
        lengths = {len(collections[name]) for name, b in bindings.items() if b.index is None}
        if len(lengths) > 1 or 0 in lengths:
            raise ValueError("Aligned input packet collections must have equal nonzero lengths")
        count = next(iter(lengths), 1)
        for name, b in bindings.items():
            if b.index is not None and b.index >= len(collections[name]):
                raise ValueError(f"Missing packet {b.collection}[{b.index}] for {name}")
        return [{name: collections[name][i if b.index is None else b.index].content
                 for name, b in bindings.items()} for i in range(count)]

    def post_process_data(self, container: DataContainer, outputs: Sequence[Mapping[str, Any]]) -> DataContainer:
        """Replace bound packet contents; validate all targets before changing any."""
        if not outputs:
            return container
        bindings = self.attributes.output_bindings
        if len(outputs) == 1 and len(bindings) == 1:
            # One output cannot conflict with another packet assignment.
            binding = bindings[0]
            result = outputs[0]
            name = binding.name
            if len(result) != 1 or (name is not None and name not in result):
                raise ValueError("Bind every model output or override post_process_data")
            if name is None:
                name = next(iter(result))
            packets = getattr(container, binding.collection)
            position = 0 if binding.index is None else binding.index
            if position >= len(packets):
                raise ValueError(f"Missing output target {binding.collection}[{position}]")
            packets[position].content = result[name]
            return container

        pending = []
        seen: set[int] = set()
        for index, result in enumerate(outputs):
            names = [binding.name for binding in bindings]
            if names == [None] and len(result) == 1:
                names = list(result)
            if set(names) != set(result):
                raise ValueError("Bind every model output or override post_process_data")
            for name, b in zip(names, bindings, strict=True):
                packets = getattr(container, b.collection)
                position = index if b.index is None else b.index
                if position >= len(packets):
                    raise ValueError(f"Missing output target {b.collection}[{position}]")
                packet = packets[position]
                if id(packet) in seen:
                    raise ValueError("Multiple outputs target the same packet; override post_process_data")
                seen.add(id(packet))
                pending.append((packet, result[name]))
        for packet, value in pending:
            packet.content = value
        return container

    def execute(self, container: DataContainer) -> DataContainer:
        """Compose preparation, invocation and publication; no branching or copies."""
        with self._lock:
            calls = self.pre_process_data(container)
            if not isinstance(calls, list) and isinstance(calls, Mapping):
                calls = [dict(calls)]
            return self.post_process_data(container, [self.infer(inputs) for inputs in calls])

    def _shut_down(self) -> None:
        """Release resources owned by this instance."""
        with self._lock:
            if self._runtime is not None:
                self._runtime.close()
                self._runtime = None

    def reset_state(self, template_name: str | None = None) -> None:
        self._shut_down()
        super().reset_state(template_name)


class ImageInferenceMixin:
    """Convenience for preprocessed HWC images; layout and batch axis only.

    The numerical output replaces each source image's content. To generate
    annotations or derived packets override post_process_data. No normalization,
    resizing, dtype conversion or hidden branching is performed.
    """

    def pre_process_data(self: GraphInferenceBase, container: DataContainer) -> list[dict[str, Any]]:
        attrs = self.attributes
        return [{attrs.input_name: image_input(packet.content, attrs.layout)} for packet in container.images]
