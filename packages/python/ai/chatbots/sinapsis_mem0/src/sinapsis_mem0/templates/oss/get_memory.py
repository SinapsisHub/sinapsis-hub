from pydantic import BaseModel
from sinapsis.data_transport import DataContainer

from sinapsis_mem0.templates.oss.base import Mem0OSSBase, Mem0OSSBaseAttributes


class Mem0OssGetMemoryArgs(BaseModel):
    """Arguments for `mem0.Memory.get`.

    Attributes:
        memory_id (str): Identifier of the memory to retrieve.
    """

    memory_id: str


class Mem0OSSGetMemoryAttributes(Mem0OSSBaseAttributes):
    """Attributes for retrieving one memory from OSS Mem0.

    Attributes:
        get_args (Mem0OssGetMemoryArgs): Retrieval arguments.
    """

    get_args: Mem0OssGetMemoryArgs


class Mem0OSSGetMemory(Mem0OSSBase):
    """Template to retrieve one memory by id from OSS Mem0.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0OSSGetMemory
      class_name: Mem0OSSGetMemory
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
          memory_id: memory-id

    """

    AttributesBaseModel = Mem0OSSGetMemoryAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Retrieve one memory.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The input container with normalized memory results.
        """
        memory = self.mem0.get(**self.attributes.get_args.model_dump(exclude_none=True))

        if memory is None:
            return container

        if not container.llm_conversations:
            records = self.normalize_memories([memory], False)
            self._set_generic_data(container, records)
            return container

        for llm_conversation in container.llm_conversations:
            self.put_memories_into_packet(llm_conversation, [memory])
        return container
