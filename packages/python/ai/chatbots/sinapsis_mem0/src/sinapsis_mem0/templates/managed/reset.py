from sinapsis.data_transport import DataContainer

from sinapsis_mem0.templates.managed.base import Mem0ManagedBase


class Mem0ManagedReset(Mem0ManagedBase):
    """Template to reset the managed Mem0 client state.

    Usage example:
    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: Mem0ManagedReset
      class_name: Mem0ManagedReset
      template_input: InputTemplate
      attributes:
        memory_config:
          host: null
          org_id: null
          project_id: null
    """

    def execute(self, container: DataContainer) -> DataContainer:
        """Reset the managed client.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: The unmodified input container.
        """
        self.call_client_method("reset")
        return container
