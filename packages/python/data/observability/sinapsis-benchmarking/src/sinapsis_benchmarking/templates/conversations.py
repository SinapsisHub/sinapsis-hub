"""Save generation evidence from canonical conversation packets."""

from dataclasses import asdict, is_dataclass
from typing import Any

from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_benchmarking.evidence import atomic_bytes, json_bytes, output_path


class LLMConversationSnapshotAttributes(TemplateAttributes):
    """Persist completed conversation responses in a JSON file."""

    output_path: str
    benchmark_template: str | None = None
    overwrite: bool = False


class LLMConversationSnapshot(Template):
    """Record response text and actual backend metadata without altering packets."""

    AttributesBaseModel = LLMConversationSnapshotAttributes
    attributes: LLMConversationSnapshotAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.TEXT, tags=["LLM"])

    def execute(self, container: DataContainer) -> DataContainer:
        """Write a final response snapshot; reject missing or partial responses."""
        attrs = self.attributes
        measurement = None
        if attrs.benchmark_template:
            measurement = self._get_generic_data(container, attrs.benchmark_template)
            if not isinstance(measurement, dict):
                raise ValueError("Missing BenchmarkEnd measurement")
            if not measurement["complete"]:
                return container
        rows: list[dict[str, Any]] = []
        for packet in container.llm_conversations:
            response = packet.response
            if not isinstance(response, str) or not response.strip():
                raise ValueError("Expected a nonempty text generation response")
            if packet.termination is not None and packet.termination.is_partial:
                raise ValueError("Cannot snapshot a partial response")
            row: dict[str, Any] = {"prompt": str(packet.content), "response": response}
            for key in ("usage", "performance", "termination", "provider_info"):
                value = getattr(packet, key, None)
                row[key] = asdict(value) if is_dataclass(value) else (value.model_dump(mode="json") if value is not None else None)
            usage = row["usage"]
            if usage is not None:
                for key in ("input_tokens", "output_tokens", "total_tokens"):
                    if usage.get(key) is not None and usage[key] < 0:
                        raise ValueError(f"Invalid reported token count: {key}")
            rows.append(row)
        if not rows:
            raise ValueError("No conversation packets to snapshot")
        path = output_path(attrs.output_path, ".json", attrs.overwrite)
        atomic_bytes(path, json_bytes({
            "schema_version": 1, "kind": "llm_conversation_snapshot", "conversations": rows,
            "workload_id": measurement["workload_id"] if measurement else None,
            "input_fingerprint": measurement["fingerprint"] if measurement else None,
        }), attrs.overwrite)
        container.files.append(FilePacket(content=str(path), source=self.instance_name))
        return container
