from typing import Any

from pydantic import BaseModel, Field
from sinapsis.data_transport import DataContainer
from sinapsis_chatbots_base.helpers.llm_conversation import extract_packet_identity

from sinapsis_mem0.templates.managed.base import (
    MANAGED_IDENTITY_EXCLUDE_FIELDS,
    Mem0ManagedBase,
    Mem0ManagedBaseAttributes,
)


class Mem0ManagedGetAllArgs(BaseModel):
    """Arguments for `mem0.MemoryClient.get_all`.

    Attributes:
        user_id (str | None): Optional user scope.
        run_id (str | None): Optional run scope.
        app_id (str | None): Optional app scope.
        filters (dict[str, Any] | None): Optional Mem0 v2 filters. When not
            provided, explicit scope fields and packet identity are translated
            into this structure automatically.
        fields (list[str] | None): Optional fields to include in the response.
        page (int | None): Optional page number for pagination.
        page_size (int | None): Optional page size for pagination.
    """

    user_id: str | None = None
    run_id: str | None = None
    app_id: str | None = None
    filters: dict[str, Any] | None = None
    fields: list[str] | None = None
    page: int | None = None
    page_size: int | None = None


class Mem0ManagedGetAllAttributes(Mem0ManagedBaseAttributes):
    """Attributes for retrieving all scoped memories from managed Mem0.

    Attributes:
        get_args (Mem0ManagedGetAllArgs): Explicit retrieval scope and
            filters. Template attributes take precedence over packet identity.
    """

    get_args: Mem0ManagedGetAllArgs = Field(default_factory=Mem0ManagedGetAllArgs)


class Mem0ManagedGetAll(Mem0ManagedBase):
    """Template to retrieve all scoped memories from managed Mem0.

    Template attributes take precedence over packet identity when both are
    available. Packet-derived `agent_id` is intentionally excluded from the
    managed identity merge because Mem0 managed scopes stored memories by
    `user_id` and `run_id` in the tested flows.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0ManagedGetAll
      class_name: Mem0ManagedGetAll
      template_input: InputTemplate
      attributes:
        memory_config:
          host: null
          org_id: null
          project_id: null
        get_args:
          user_id: null
          run_id: null
          app_id: null
          filters: null
          fields: null
          page: null
          page_size: null
    """

    AttributesBaseModel = Mem0ManagedGetAllAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Retrieve all scoped memories.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The input container with normalized memory results.
        """
        get_args = self.attributes.get_args.model_dump(exclude_none=True)

        if not container.llm_conversations:
            response = self.call_client_method("get_all", **self.build_managed_filters(get_args))
            memories = self.unwrap_memories_response(response)
            self._set_generic_data(container, self.normalize_memories(memories, False))
            return container

        for llm_conversation in container.llm_conversations:
            args = extract_packet_identity(llm_conversation, exclude=MANAGED_IDENTITY_EXCLUDE_FIELDS)
            args.update(get_args)
            response = self.call_client_method("get_all", **self.build_managed_filters(args))
            memories = self.unwrap_memories_response(response)
            self.put_memories_into_packet(llm_conversation, memories)
        return container
