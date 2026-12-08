"""Shared checkpoint sources for detection, validation and export Templates."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from glassbox_yolo import PretrainedModel

BEST_MODEL_KEY = "best_model"


def require_existing_file(path: str | Path, description: str) -> Path:
    """Resolve an existing local file or raise a descriptive error."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise FileNotFoundError(f"{description} not found: {file}")
    return file.resolve()


def validate_weight_source(source: str) -> str:
    """Validate local paths without downloading official model identifiers."""
    path = Path(source).expanduser()
    if path.is_file():
        if path.suffix.lower() == ".onnx":
            raise ValueError("Expected PyTorch weights, not an ONNX model.")
        return str(path.resolve())
    if source in {model.value for model in PretrainedModel}:
        return source
    return str(require_existing_file(source, "Checkpoint"))


def checkpoint_from_upstream(upstream: object, generic_key: str) -> str:
    """Extract and validate the saved checkpoint from a training result."""
    best = upstream.get(BEST_MODEL_KEY) if isinstance(upstream, Mapping) else None
    if not isinstance(best, (str, Path)) or not best:
        raise ValueError(
            f"No valid {BEST_MODEL_KEY} in generic_data[{generic_key!r}]; training must save checkpoints."
        )
    return str(require_existing_file(best, "Upstream checkpoint"))


@dataclass(frozen=True, slots=True)
class CheckpointRevision:
    """Identify a checkpoint, including replacement at the same path."""

    path: Path
    modified_ns: int
    size: int
    inode: int

    @classmethod
    def from_path(cls, path: str | Path) -> Self:
        """Capture the filesystem revision of a saved checkpoint."""
        file = require_existing_file(path, "Checkpoint")
        stat = file.stat()
        return cls(file, stat.st_mtime_ns, stat.st_size, stat.st_ino)
