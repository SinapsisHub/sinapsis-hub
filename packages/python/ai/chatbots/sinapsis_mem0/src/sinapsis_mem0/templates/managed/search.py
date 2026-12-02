from typing import Any

from pydantic import BaseModel, Field
from sinapsis.data_transport import DataContainer
from sinapsis_chatbots_base.helpers.llm_conversation import extract_packet_identity

from sinapsis_mem0.templates.managed.base import (
    MANAGED_IDENTITY_EXCLUDE_FIELDS,
    Mem0ManagedBase,
    Mem0ManagedBaseAttributes,
)


class Mem0ManagedSearchArgs(BaseModel):
    """Arguments for `mem0.MemoryClient.search`.

    Attributes:
        app_id (str | None): Optional app scope.
        filters (dict[str, Any] | None): Optional Mem0 v2 filters. Packet
            identity is translated into this structure automatically.
        top_k (int | None): Optional maximum number of search results.
        threshold (float | None): Optional minimum similarity score.
        fields (list[str] | None): Optional fields to include in the response.
        rerank (bool | None): Whether Mem0 should rerank the returned memories.
        keyword_search (bool | None): Whether Mem0 should enable keyword search.
        filter_memories (bool | None): Whether Mem0 should apply memory-side
            filtering before ranking.
    """

    app_id: str | None = None
    filters: dict[str, Any] | None = None
    top_k: int | None = None
    threshold: float | None = None
    fields: list[str] | None = None
    rerank: bool | None = None
    keyword_search: bool | None = None
    filter_memories: bool | None = None


class Mem0ManagedSearchAttributes(Mem0ManagedBaseAttributes):
    """Attributes for searching memories in managed Mem0.

    Attributes:
        search_args (Mem0ManagedSearchArgs): Search parameters passed to the
            managed client. Template attributes take precedence over packet
            identity when both are present.
    """

    search_args: Mem0ManagedSearchArgs = Field(default_factory=Mem0ManagedSearchArgs)


class Mem0ManagedSearch(Mem0ManagedBase):
    """Template to search managed Mem0 using the packet query.

    Template attributes take precedence over packet identity when both are
    present. Packet-derived `agent_id` is intentionally excluded from the
    managed identity merge because Mem0 managed scopes stored memories by
    `user_id` and `run_id` in the tested flows.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0ManagedSearch
      class_name: Mem0ManagedSearch
      template_input: InputTemplate
      attributes:
        memory_config:
          host: null
          org_id: null
          project_id: null
        search_args:
          app_id: null
          filters: null
          top_k: null
          threshold: null
          fields: null
          rerank: null
          keyword_search: null
          filter_memories: null
    """

    AttributesBaseModel = Mem0ManagedSearchAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Search memories and append them as packet contexts.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The input container with appended memory contexts.
        """
        if not container.llm_conversations:
            self.logger.debug("No llm conversation packet in the container.")
            return container

        search_args = self.attributes.search_args.model_dump(exclude_none=True)

        for llm_conversation in container.llm_conversations:
            query = llm_conversation.content
            if not isinstance(query, str):
                continue
            args = extract_packet_identity(llm_conversation, exclude=MANAGED_IDENTITY_EXCLUDE_FIELDS)
            args.update(search_args)
            response = self.call_client_method("search", query=query, **self.build_managed_filters(args))
            memories = self.unwrap_memories_response(response)
            self.put_memories_into_packet(llm_conversation, memories)
        return container
