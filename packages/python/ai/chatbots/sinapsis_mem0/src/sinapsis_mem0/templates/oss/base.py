from mem0 import Memory
from mem0.configs.base import MemoryConfig
from pydantic import Field
from sinapsis.template import TemplateAttributeType

from sinapsis_mem0.templates.mem0_base import Mem0Base, Mem0BaseTemplateAttributes


class Mem0OSSBaseAttributes(Mem0BaseTemplateAttributes):
    """Base attributes for self-hosted Mem0 templates.

    Attributes:
        memory_config (MemoryConfig): Configuration used to initialize
            `mem0.Memory`.
    """

    memory_config: MemoryConfig = Field(default_factory=MemoryConfig)


class Mem0OSSBase(Mem0Base):
    """Template to provide shared functionality for self-hosted Mem0 operations."""

    AttributesBaseModel = Mem0OSSBaseAttributes
    attributes: AttributesBaseModel

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        self.mem0 = Memory(config=self.attributes.memory_config)
