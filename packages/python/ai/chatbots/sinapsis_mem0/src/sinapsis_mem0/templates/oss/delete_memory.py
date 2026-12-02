from pydantic import BaseModel
from sinapsis.data_transport import DataContainer

from sinapsis_mem0.templates.oss.base import Mem0OSSBase, Mem0OSSBaseAttributes


class Mem0OSSDeleteMemoryArgs(BaseModel):
    """Arguments for deleting one memory.

    Attributes:
        memory_id (str): The unique identifier for the memory to be deleted.
    """

    memory_id: str


class Mem0OSSDeleteMemoryAttributes(Mem0OSSBaseAttributes):
    """Attributes for deleting one memory from OSS Mem0.

    Attributes:
        delete_args (Mem0OSSDeleteMemoryArgs): Delete arguments.
    """

    delete_args: Mem0OSSDeleteMemoryArgs


class Mem0OSSDeleteMemory(Mem0OSSBase):
    """Template to delete one memory by id from OSS Mem0.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0OSSDeleteMemory
      class_name: Mem0OSSDeleteMemory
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
        delete_args:
          memory_id: '1234'

    """

    AttributesBaseModel = Mem0OSSDeleteMemoryAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Delete a single memory.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The unmodified input container.
        """
        self.mem0.delete(**self.attributes.delete_args.model_dump(exclude_none=True))
        return container
