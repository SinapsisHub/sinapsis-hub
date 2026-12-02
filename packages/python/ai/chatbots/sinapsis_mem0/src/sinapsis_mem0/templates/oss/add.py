from pydantic import BaseModel, Field
from sinapsis.data_transport import DataContainer
from sinapsis_chatbots_base.helpers.llm_conversation import build_current_turn_messages, extract_packet_identity

from sinapsis_mem0.templates.oss.base import Mem0OSSBase, Mem0OSSBaseAttributes


class Mem0OSSAddArgs(BaseModel):
    """Arguments for `mem0.Memory.add`.

    Attributes:
        infer (bool): Whether Mem0 should infer memories from the messages.
            Defaults to `True`.
        memory_type (str | None): Optional Mem0 memory type.
        prompt (str | None): Optional prompt used by Mem0 during extraction.
    """

    infer: bool = True
    memory_type: str | None = None
    prompt: str | None = None


class Mem0OSSAddAttributes(Mem0OSSBaseAttributes):
    """Attributes for adding memories to OSS Mem0.

    Attributes:
        add_args (Mem0OSSAddArgs): Extra arguments passed to
            `mem0.Memory.add`.
    """

    add_args: Mem0OSSAddArgs = Field(default_factory=Mem0OSSAddArgs)


class Mem0OSSAdd(Mem0OSSBase):
    """Template to add the current conversation turn to OSS Mem0.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0OSSAdd
      class_name: Mem0OSSAdd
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
        add_args:
          infer: true
          memory_type: null
          prompt: null

    """

    AttributesBaseModel = Mem0OSSAddAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Store packet messages in OSS Mem0.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The unmodified input container.
        """
        for llm_conversation in container.llm_conversations:
            messages = build_current_turn_messages(llm_conversation)
            if not messages:
                self.logger.debug("No chat messages found in the packet to persist.")
                continue
            identity = extract_packet_identity(llm_conversation, exclude={"session_id"})
            results = self.mem0.add(
                messages=messages, **identity, **self.attributes.add_args.model_dump(exclude_none=True)
            )
            self.logger.info(results)

        return container
