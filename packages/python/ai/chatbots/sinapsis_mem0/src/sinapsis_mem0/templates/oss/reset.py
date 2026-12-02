from sinapsis.data_transport import DataContainer

from sinapsis_mem0.templates.oss.base import Mem0OSSBase


class Mem0OSSReset(Mem0OSSBase):
    """Template to reset the OSS Mem0 storage backend.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0OSSReset
      class_name: Mem0OSSReset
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

    """

    def execute(self, container: DataContainer) -> DataContainer:
        """Reset the memory store.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The unmodified input container.
        """
        self.mem0.reset()
        return container
