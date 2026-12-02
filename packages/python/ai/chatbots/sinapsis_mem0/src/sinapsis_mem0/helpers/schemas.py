from typing import Any

from pydantic import BaseModel
from sinapsis.data_transport import LLMContextItem


class Mem0CustomCategory(BaseModel):
    """Custom category definition for managed Mem0 memory creation.

    Attributes:
        name (str): Category name sent to Mem0.
        description (str): Human-readable explanation of the category.
    """

    name: str
    description: str


class Mem0MemoryRecord(BaseModel):
    """Normalized Mem0 memory record.

    Attributes:
        id (str): Unique identifier of the memory record.
        memory (str): Memory text returned by Mem0.
        score (float | None): Optional retrieval similarity score.
        created_at (str | None): Optional memory creation timestamp.
        updated_at (str | None): Optional memory update timestamp.
        hash (str | None): Optional hash associated with the memory content.
        role (str | None): Optional role associated with the memory.
        metadata (dict[str, Any] | None): Additional Mem0 metadata not promoted to top-level fields.
    """

    id: str
    memory: str
    score: float | None = None
    created_at: str | None = None
    updated_at: str | None = None
    hash: str | None = None
    role: str | None = None
    app_id: str | None = None
    owner: str | None = None
    organization: str | None = None
    categories: list[str] | None = None
    expiration_date: str | None = None
    metadata: dict[str, Any] | None = None

    def to_context_item(self) -> LLMContextItem:
        """Convert the memory record into an LLM context item.

        Returns:
            LLMContextItem: Memory record formatted for `LLMConversationPacket.contexts`.
        """
        context_metadata = self.model_dump(exclude_none=True, exclude={"id", "memory", "score", "metadata"})
        if self.metadata:
            context_metadata.update(self.metadata)

        return LLMContextItem(
            category="memory", content=self.memory, source=self.id, score=self.score, metadata=context_metadata
        )

    def to_generic_data_dict(self) -> dict[str, Any]:
        """Convert the memory record into a plain dictionary.

        Returns:
            dict[str, Any]: Memory record formatted for container `generic_data`.
        """
        return self.model_dump(exclude_none=True)
