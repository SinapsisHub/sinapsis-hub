"""Training configuration and structured results independent of the Agent runtime."""

from typing import Self

from glassbox_yolo import SimplifiedConfig, TrainingResult, run_training
from pydantic import Field, model_validator

from sinapsis_glassbox_yolo.helpers.weights import require_existing_file, validate_weight_source


class TrainingConfig(SimplifiedConfig):
    """Upstream training settings with integration-friendly defaults.

    ONNX export is opt-in; the separate export Template reports export errors.
    Model identifiers and local checkpoints are both accepted for pretrained.
    """

    model: str = "yolo11.yaml"
    export_onnx: bool = False
    workers: int = 0
    imgsz: int = Field(default=640, gt=0, multiple_of=32)
    project: str | None = "runs"
    name: str | None = "exp"

    @model_validator(mode="after")
    def validate_class_count(self) -> Self:
        """Reject invalid custom class counts before training starts."""
        nc = self.extra.get("nc")
        if nc is not None and (type(nc) is not int or nc < 1):
            raise ValueError("extra.nc must be a positive integer.")
        return self


def train_detector(config: TrainingConfig) -> TrainingResult:
    """Run training, validate its result, and normalize checkpoint paths."""
    changes = {"data": str(require_existing_file(config.data, "Dataset YAML"))}
    if isinstance(config.resume, str):
        changes["resume"] = str(require_existing_file(config.resume, "Resume checkpoint"))
    elif not config.resume and config.pretrained is not None:
        changes["pretrained"] = validate_weight_source(config.pretrained)
    settings = config.updated(**changes)
    metrics = run_training(settings.model_dump(mode="json"))
    if metrics is None:
        raise RuntimeError("Glassbox YOLO training returned no result.")
    result = TrainingResult.model_validate(metrics)
    checkpoints = {
        key: require_existing_file(path, f"Training {key}")
        for key in ("best_model", "last_model")
        if (path := getattr(result, key)) is not None
    }
    if config.save and not checkpoints:
        raise RuntimeError("Training finished without a checkpoint although save is enabled.")
    return result.model_copy(update=checkpoints)
