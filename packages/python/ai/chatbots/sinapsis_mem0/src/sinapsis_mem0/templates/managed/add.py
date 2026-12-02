from pydantic import BaseModel, Field
from sinapsis.data_transport import DataContainer
from sinapsis_chatbots_base.helpers.llm_conversation import build_current_turn_messages, extract_packet_identity

from sinapsis_mem0.helpers.schemas import Mem0CustomCategory
from sinapsis_mem0.templates.managed.base import (
    MANAGED_IDENTITY_EXCLUDE_FIELDS,
    Mem0ManagedBase,
    Mem0ManagedBaseAttributes,
)


class Mem0ManagedAddArgs(BaseModel):
    """Arguments for `mem0.MemoryClient.add`.

    Attributes:
        app_id (str | None): Optional app scope.
        infer (bool): Whether Mem0 should infer memories from the messages.
            Defaults to `True`.
        custom_instructions (str | None): Optional extraction instructions
            forwarded to Mem0.
        custom_categories (list[Mem0CustomCategory] | None): Optional custom
            categories used during memory extraction.
        async_mode (bool): Whether the managed API should process the add
            request asynchronously. This template defaults to `False` to keep
            add operations synchronous unless explicitly overridden.
    """

    app_id: str | None = None
    infer: bool = True
    custom_instructions: str | None = None
    custom_categories: list[Mem0CustomCategory] | None = None
    async_mode: bool = True


class Mem0ManagedAddAttributes(Mem0ManagedBaseAttributes):
    """Attributes for adding memories to managed Mem0.

    Attributes:
        add_args (Mem0ManagedAddArgs): Extra arguments passed to
            `mem0.MemoryClient.add`.
    """

    add_args: Mem0ManagedAddArgs = Field(default_factory=Mem0ManagedAddArgs)


class Mem0ManagedAdd(Mem0ManagedBase):
    """Template to add the current conversation turn to managed Mem0.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0ManagedAdd
      class_name: Mem0ManagedAdd
      template_input: InputTemplate
      attributes:
        memory_config:
          host: null
          org_id: null
          project_id: null
        add_args:
          app_id: null
          infer: true
          custom_instructions: null
          custom_categories: null
          async_mode: false
    """

    AttributesBaseModel = Mem0ManagedAddAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Store packet messages in managed Mem0.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The unmodified input container.
        """
        for llm_conversation in container.llm_conversations:
            messages = build_current_turn_messages(llm_conversation)
            if not messages:
                continue
            identity = extract_packet_identity(llm_conversation, exclude=MANAGED_IDENTITY_EXCLUDE_FIELDS)
            self.call_client_method(
                method_name="add",
                messages=messages,
                **identity,
                **self.attributes.add_args.model_dump(exclude_none=True),
            )

        return container
