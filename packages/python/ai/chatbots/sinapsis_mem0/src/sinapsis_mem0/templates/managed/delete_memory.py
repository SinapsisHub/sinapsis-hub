from pydantic import BaseModel
from sinapsis.data_transport import DataContainer

from sinapsis_mem0.templates.managed.base import Mem0ManagedBase, Mem0ManagedBaseAttributes


class Mem0ManagedDeleteMemoryArgs(BaseModel):
    """Arguments for deleting one managed memory.

    Attributes:
        memory_id (str): Identifier of the memory to delete.
    """

    memory_id: str


class Mem0ManagedDeleteMemoryAttributes(Mem0ManagedBaseAttributes):
    """Attributes for deleting one memory from managed Mem0.

    Attributes:
        delete_args (Mem0ManagedDeleteMemoryArgs): Delete arguments.
    """

    delete_args: Mem0ManagedDeleteMemoryArgs


class Mem0ManagedDeleteMemory(Mem0ManagedBase):
    """Template to delete one memory by id from managed Mem0.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0ManagedDeleteMemory
      class_name: Mem0ManagedDeleteMemory
      template_input: InputTemplate
      attributes:
        memory_config:
          host: null
          org_id: null
          project_id: null
        delete_args:
          memory_id: "1234"
    """

    AttributesBaseModel = Mem0ManagedDeleteMemoryAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Delete a single memory.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The unmodified input container.
        """
        self.call_client_method("delete", **self.attributes.delete_args.model_dump(exclude_none=True))
        return container
