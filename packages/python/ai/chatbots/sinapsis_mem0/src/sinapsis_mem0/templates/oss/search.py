from typing import Any

from pydantic import BaseModel, Field
from sinapsis.data_transport import DataContainer
from sinapsis_chatbots_base.helpers.llm_conversation import extract_packet_identity

from sinapsis_mem0.templates.oss.base import Mem0OSSBase, Mem0OSSBaseAttributes


class Mem0OSSSearchArgs(BaseModel):
    """Arguments for `mem0.Memory.search`.

    Attributes:
        limit (int): Maximum number of search results.
        filters (dict[str, Any] | None): Optional Mem0 filters.
        threshold (float | None): Optional similarity threshold.
    """

    limit: int = 100
    filters: dict[str, Any] | None = None
    threshold: float | None = None


class Mem0OSSSearchAttributes(Mem0OSSBaseAttributes):
    """Attributes for searching memories in OSS Mem0.

    Attributes:
        search_args (Mem0OSSSearchArgs): Search parameters passed to Mem0.
    """

    search_args: Mem0OSSSearchArgs = Field(default_factory=Mem0OSSSearchArgs)


class Mem0OSSSearch(Mem0OSSBase):
    """Template to search OSS Mem0 using the packet query.

    Search uses packet identity as scope, but explicit template attributes
    take precedence when both are present.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0OSSSearch
      class_name: Mem0OSSSearch
      template_input: InputTemplate
      attributes:
        memory_config:
          vector_store:
            provider: qdrant
            config: null
          llm:
            provider: openai
            config: {}
          embedder:
            provider: openai
            config: {}
          history_db_path: /path/to/.mem0/history.db
          graph_store:
            provider: neo4j
            config:
            url: null
            username: null
            password: null
            database: null
            base_label: null
            llm: null
            custom_prompt: null
          version: v1.1
          custom_fact_extraction_prompt: null
          custom_update_memory_prompt: null
        search_args:
          limit: 100
          filters: null
          threshold: null

    """

    AttributesBaseModel = Mem0OSSSearchAttributes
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

        for llm_conversation in container.llm_conversations:
            identity = extract_packet_identity(llm_conversation, exclude={"session_id"})
            query = llm_conversation.content
            if not isinstance(query, str):
                continue
            results = self.mem0.search(query, **identity, **self.attributes.search_args.model_dump(exclude_none=True))
            memories = results.get("results", [])
            self.put_memories_into_packet(llm_conversation, memories)
        return container
