from pydantic import BaseModel, Field
from sinapsis.data_transport import DataContainer

from sinapsis_mem0.templates.managed.base import Mem0ManagedBase, Mem0ManagedBaseAttributes


class Mem0ManagedDeleteAllArgs(BaseModel):
    """Arguments for `mem0.MemoryClient.delete_all`.

    Attributes:
        user_id (str | None): Optional user scope.
        run_id (str | None): Optional run scope.
        app_id (str | None): Optional app scope.
    """

    user_id: str | None = None
    run_id: str | None = None
    app_id: str | None = None


class Mem0ManagedDeleteAllAttributes(Mem0ManagedBaseAttributes):
    """Attributes for deleting all scoped memories from managed Mem0.

    Attributes:
        delete_args (Mem0ManagedDeleteAllArgs): Explicit delete scope used
            directly for the managed delete operation.
    """

    delete_args: Mem0ManagedDeleteAllArgs = Field(default_factory=Mem0ManagedDeleteAllArgs)


class Mem0ManagedDeleteAll(Mem0ManagedBase):
    """Template to delete all scoped memories from managed Mem0.

    This template uses only the configured `delete_args` scope. It does not
    derive delete scope from packet identity.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0ManagedDeleteAll
      class_name: Mem0ManagedDeleteAll
      template_input: InputTemplate
      attributes:
        memory_config:
          host: null
          org_id: null
          project_id: null
        delete_args:
          user_id: null
          run_id: null
          app_id: null
    """

    AttributesBaseModel = Mem0ManagedDeleteAllAttributes
    attributes: AttributesBaseModel

    def execute(self, container: DataContainer) -> DataContainer:
        """Delete all scoped memories.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The unmodified input container.
        """
        self.call_client_method("delete_all", **self.attributes.delete_args.model_dump(exclude_none=True))
        return container
