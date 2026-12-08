"""Shared Sinapsis Template attribute models."""

from typing import Self

from pydantic import Field, model_validator
from sinapsis.template import TemplateAttributes


class CheckpointSourceAttributes(TemplateAttributes):
    """Select an official model, local checkpoint or upstream training result.

    Attributes:
        weights: Official model identifier or local PyTorch checkpoint.
        weights_generic_key: Upstream training Template instance name.
        device: PyTorch device, e.g. auto, cpu, or cuda:0.
        use_ema: Prefer EMA weights when available.
    """

    weights: str | None = Field(default=None, min_length=1)
    weights_generic_key: str | None = Field(default=None, min_length=1)
    device: str = "auto"
    use_ema: bool = True

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        """Require exactly one checkpoint source."""
        if (self.weights is None) == (self.weights_generic_key is None):
            raise ValueError("Set exactly one of weights and weights_generic_key.")
        return self
