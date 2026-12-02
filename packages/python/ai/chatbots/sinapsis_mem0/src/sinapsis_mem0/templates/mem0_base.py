from collections.abc import Iterable
from typing import Any, cast

from sinapsis.data_transport import LLMContextItem, LLMConversationPacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_mem0.helpers.schemas import Mem0MemoryRecord
from sinapsis_mem0.helpers.tags import Tags


class Mem0BaseTemplateAttributes(TemplateAttributes):
    """Base attributes for Mem0 templates."""


class Mem0Base(Template):
    """Template to provide shared functionality for Mem0 operations."""

    AttributesBaseModel = Mem0BaseTemplateAttributes
    UIProperties = UIPropertiesMetadata(
        category="Mem0",
        output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.MEM0, Tags.MEMORY, Tags.MEMORY_MANAGEMENT],
    )

    @staticmethod
    def normalize_memories(
        memories: list[dict[str, Any]], as_context_items: bool = False
    ) -> list[dict[str, Any] | LLMContextItem]:
        """Normalize raw Mem0 records.

        Args:
            memories (list[dict[str, Any]]): Raw memories returned by Mem0.
            as_context_items (bool, optional): Whether to return
                `LLMContextItem` objects instead of dictionaries. Defaults to
                `False`.

        Returns:
            list[dict[str, Any] | LLMContextItem]: Normalized memory records.
        """
        if as_context_items:
            return [Mem0MemoryRecord(**memory).to_context_item() for memory in memories]
        return [Mem0MemoryRecord(**memory).to_generic_data_dict() for memory in memories]

    def put_memories_into_packet(self, llm_conversation: LLMConversationPacket, memories: list[dict[str, Any]]) -> None:
        """Append normalized memories to a conversation packet.

        Args:
            llm_conversation (LLMConversationPacket): Target conversation packet.
            memories (list[dict[str, Any]]): Raw memories returned by Mem0.
        """
        context_items = self.normalize_memories(memories, True)
        llm_conversation.contexts.extend(cast(Iterable[LLMContextItem], context_items))
