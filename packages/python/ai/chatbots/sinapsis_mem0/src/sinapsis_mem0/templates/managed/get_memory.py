from pydantic import BaseModel
from sinapsis.data_transport import DataContainer

from sinapsis_mem0.templates.managed.base import Mem0ManagedBase, Mem0ManagedBaseAttributes


class Mem0ManagedGetMemoryArgs(BaseModel):
    """Arguments for `mem0.MemoryClient.get`.

    Attributes:
        memory_id (str): Identifier of the memory to retrieve.
    """

    memory_id: str


class Mem0ManagedGetMemoryAttributes(Mem0ManagedBaseAttributes):
    """Attributes for retrieving one memory from managed Mem0.

    Attributes:
        get_args (Mem0ManagedGetMemoryArgs): Retrieval arguments.
    """

    get_args: Mem0ManagedGetMemoryArgs


class Mem0ManagedGetMemory(Mem0ManagedBase):
    """Template to retrieve one memory by id from managed Mem0.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0ManagedGetMemory
      class_name: Mem0ManagedGetMemory
      template_input: InputTemplate
      attributes:
        memory_config:
          host: null
          org_id: null
          project_id: null
        get_args:
          memory_id: "1234"
    """

    AttributesBaseModel = Mem0ManagedGetMemoryAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Retrieve one memory.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The input container with normalized memory results.
        """
        memory = self.call_client_method("get", **self.attributes.get_args.model_dump(exclude_none=True))
        if not isinstance(memory, dict):
            return container

        memories = [memory]
        if not container.llm_conversations:
            self._set_generic_data(container, self.normalize_memories(memories, False))
            return container

        for llm_conversation in container.llm_conversations:
            self.put_memories_into_packet(llm_conversation, memories)
        return container
