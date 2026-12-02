from typing import Any

from pydantic import BaseModel, Field
from sinapsis.data_transport import DataContainer
from sinapsis_chatbots_base.helpers.llm_conversation import extract_packet_identity

from sinapsis_mem0.templates.oss.base import Mem0OSSBase, Mem0OSSBaseAttributes


class Mem0OssGetAllArgs(BaseModel):
    """Arguments for `mem0.Memory.get_all`.

    Attributes:
        user_id (str | None): Optional user scope.
        run_id (str | None): Optional run scope.
        agent_id (str | None): Optional agent scope.
        filters (dict[str, Any] | None): Optional Mem0 filters.
        limit (int): Maximum number of memories to retrieve.
    """

    user_id: str | None = None
    run_id: str | None = None
    agent_id: str | None = None
    filters: dict[str, Any] | None = None
    limit: int = 100


class Mem0OSSGetAllAttributes(Mem0OSSBaseAttributes):
    """Attributes for retrieving all scoped memories from OSS Mem0.

    Attributes:
        get_args (Mem0OssGetAllArgs): Explicit retrieval scope and filters.
    """

    get_args: Mem0OssGetAllArgs = Field(default_factory=Mem0OssGetAllArgs)


class Mem0OSSGetAll(Mem0OSSBase):
    """Template to retrieve all scoped memories from OSS Mem0.

    Template attributes take precedence over packet identity when both are
    available.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0OSSGetAll
      class_name: Mem0OSSGetAll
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
        get_args:
          user_id: null
          run_id: null
          agent_id: null
          filters: null
          limit: 100

    """

    AttributesBaseModel = Mem0OSSGetAllAttributes
    attributes: AttributesBaseModel

    def retrieve_memories(self, get_args: dict[str, Any]) -> list[dict[str, Any]]:
        """Retrieve and unwrap raw Mem0 records.

        Args:
            get_args (dict[str, Any]): Mem0 retrieval kwargs.

        Returns:
            list[dict[str, Any]]: Raw memory records.
        """
        memories = self.mem0.get_all(**get_args)
        if isinstance(memories, dict):
            memories = memories.get("results", [])

        return memories

    def execute(self, container: DataContainer) -> DataContainer:
        """Retrieve all scoped memories.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The input container with normalized memory results.
        """
        get_args = self.attributes.get_args.model_dump(exclude_none=True)

        if not container.llm_conversations:
            memories = self.retrieve_memories(get_args)
            records = self.normalize_memories(memories, False)
            self._set_generic_data(container, records)
            return container

        for llm_conversation in container.llm_conversations:
            args = extract_packet_identity(llm_conversation, exclude={"session_id"})
            args.update(get_args)
            memories = self.retrieve_memories(args)
            self.put_memories_into_packet(llm_conversation, memories)
        return container
