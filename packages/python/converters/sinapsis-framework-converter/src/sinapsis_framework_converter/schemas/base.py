"""Package-specific artifact and conversion options; not Agent schemas."""
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ConversionPolicy(StrEnum):
    """Explicit conversion lifecycle policy."""

    REQUIRE_EXISTING = "require_existing"
    IF_MISSING = "if_missing"
    FORCE = "force"


class ConversionArtifact(BaseModel):
    """JSON-compatible local artifact reference published under the Template instance name."""

    path: Path
    route: str
    cached: bool = False
    revision: str | None = None


class ShapeProfile(BaseModel):
    """Positive min/opt/max input tensor dimensions, in network layout order."""

    model_config = ConfigDict(extra="forbid")
    min: list[int] = Field(min_length=1)
    opt: list[int] = Field(min_length=1)
    max: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def check_shapes(self) -> "ShapeProfile":
        if not len(self.min) == len(self.opt) == len(self.max):
            raise ValueError("Profile ranks must match")
        if any(not 0 < low <= mid <= high for low, mid, high in zip(self.min, self.opt, self.max, strict=True)):
            raise ValueError("Profile dimensions must satisfy 0 < min <= opt <= max")
        return self


class BackendOptions(BaseModel):
    """Base for strictly validated route-specific options."""

    model_config = ConfigDict(extra="forbid")

    def dependencies(self) -> list[Path]:
        """Return local files or directories that affect conversion cache identity."""
        return [value for value in self.__dict__.values() if isinstance(value, Path)]
