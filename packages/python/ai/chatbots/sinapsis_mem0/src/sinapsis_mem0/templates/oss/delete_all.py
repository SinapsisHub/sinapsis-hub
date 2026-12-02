from pydantic import BaseModel, Field
from sinapsis.data_transport import DataContainer

from sinapsis_mem0.templates.oss.base import Mem0OSSBase, Mem0OSSBaseAttributes


class Mem0OSSDeleteAllArgs(BaseModel):
    """Arguments for `mem0.Memory.delete_all`.

    Attributes:
        user_id (str | None): Optional user scope.
        run_id (str | None): Optional run scope.
        agent_id (str | None): Optional agent scope.
    """

    user_id: str | None = None
    run_id: str | None = None
    agent_id: str | None = None


class Mem0OSSDeleteAllAttributes(Mem0OSSBaseAttributes):
    """Attributes for deleting all scoped memories from OSS Mem0.

    Attributes:
        delete_args (Mem0OSSDeleteAllArgs): Explicit delete scope.
    """

    delete_args: Mem0OSSDeleteAllArgs = Field(default_factory=Mem0OSSDeleteAllArgs)


class Mem0OSSDeleteAll(Mem0OSSBase):
    """Template to delete all scoped memories from OSS Mem0.

    This template uses only the configured `delete_args` scope. It does not
    derive delete scope from packet identity.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0OSSDeleteAll
      class_name: Mem0OSSDeleteAll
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
          user_id: null
          run_id: null
          agent_id: null
    """

    AttributesBaseModel = Mem0OSSDeleteAllAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Delete all scoped memories.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The unmodified input container.
        """
        message = self.mem0.delete_all(**self.attributes.delete_args.model_dump(exclude_none=True)).get("message", "")
        self.logger.info(message)
        return container
