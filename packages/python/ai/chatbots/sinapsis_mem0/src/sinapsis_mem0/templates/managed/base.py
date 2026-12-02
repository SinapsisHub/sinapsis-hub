from typing import Any

from mem0 import MemoryClient
from mem0.client.utils import APIError
from mem0.exceptions import MemoryError
from pydantic import BaseModel, Field
from sinapsis.template import TemplateAttributeType

from sinapsis_mem0.helpers.env_var_keys import MEM0_API_KEY
from sinapsis_mem0.templates.mem0_base import Mem0Base, Mem0BaseTemplateAttributes

MANAGED_IDENTITY_EXCLUDE_FIELDS = {"session_id", "agent_id"}


class Mem0ManagedMemoryConfig(BaseModel):
    """A configuration class for managing memory settings in a Mem0 environment.

    Attributes:
        host (str | None): The host address for the memory configuration. Defaults to None.
        org_id (str | None): The organization ID associated with the memory configuration. Defaults to None.
        project_id (str | None): The project ID associated with the memory configuration. Defaults to None.
    """

    host: str | None = None
    org_id: str | None = None
    project_id: str | None = None


class Mem0ManagedBaseAttributes(Mem0BaseTemplateAttributes):
    """Base attributes for managed Mem0 templates.

    Attributes:
        memory_config (Mem0ManagedMemoryConfig): Optional managed client
            connection settings.
    """

    memory_config: Mem0ManagedMemoryConfig = Field(default_factory=Mem0ManagedMemoryConfig)


class Mem0ManagedBase(Mem0Base):
    """Base template for managed Mem0 operations."""

    AttributesBaseModel = Mem0ManagedBaseAttributes
    attributes: AttributesBaseModel

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        self.mem0 = MemoryClient(api_key=MEM0_API_KEY, **self.attributes.memory_config.model_dump(exclude_none=True))

    def call_client_method(self, method_name: str, **kwargs: Any) -> list[dict[str, Any]] | dict[str, Any] | None:
        """Call a method on the managed Mem0 client.

        Args:
            method_name (str): The client method name.
            **kwargs (Any): Keyword arguments forwarded to the client method.

        Returns:
            list[dict[str, Any]] | dict[str, Any] | None: Client response, or
            `None` if the call fails.
        """
        if not hasattr(self.mem0, method_name):
            self.logger.error(f"{type(self.mem0).__name__} has no method '{method_name}'")
            return None

        method = getattr(self.mem0, method_name)
        self.logger.debug(f"Calling {type(self.mem0).__name__}.{method_name} with kwargs: {kwargs}")

        try:
            response = method(**kwargs)
            self.logger.debug(f"{type(self.mem0).__name__}.{method_name} response: {response}")
            return response
        except (ValueError, APIError, MemoryError) as e:
            self.logger.error(f"{type(self.mem0).__name__} {method_name} failed: {e}")
            return None

    @staticmethod
    def build_managed_filters(args: dict[str, Any]) -> dict[str, Any]:
        """Normalize managed query args to the Mem0 v2 filter shape.

        Args:
            args (dict[str, Any]): Raw managed request arguments.

        Returns:
            dict[str, Any]: Request arguments with identity scope merged into
                the `filters` payload when present.
        """
        request_args = args.copy()
        filters = request_args.pop("filters", None)

        scope_filters = [
            {field: value}
            for field in ("user_id", "run_id", "app_id")
            if (value := request_args.pop(field, None)) is not None
        ]

        if not scope_filters:
            if filters is not None:
                request_args["filters"] = filters
            return request_args

        if filters is None:
            request_args["filters"] = scope_filters[0] if len(scope_filters) == 1 else {"AND": scope_filters}
            return request_args

        request_args["filters"] = {"AND": [*scope_filters, filters]}
        return request_args

    @staticmethod
    def unwrap_memories_response(response: list[dict[str, Any]] | dict[str, Any] | None) -> list[dict[str, Any]]:
        """Normalize managed Mem0 list-like responses.

        Args:
            response (list[dict[str, Any]] | dict[str, Any] | None): Raw
                response returned by the client.

        Returns:
            list[dict[str, Any]]: Unwrapped memory records.
        """
        if response is None:
            return []
        if isinstance(response, list):
            return response
        if isinstance(response, dict):
            results = response.get("results")
            if isinstance(results, list):
                return results
        return []
