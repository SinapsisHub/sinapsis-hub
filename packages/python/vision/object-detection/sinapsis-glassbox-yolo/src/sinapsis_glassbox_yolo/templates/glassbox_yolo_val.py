"""Validation Template for glassbox-yolo."""

from glassbox_yolo.val import validate
from pydantic import Field
from sinapsis.data_transport import DataContainer
from sinapsis.template import (
    OutputTypes,
    Template,
    TemplateAttributeType,
    UIPropertiesMetadata,
    execute_template_n_times_wrapper,
)

from sinapsis_glassbox_yolo.helpers.attributes import CheckpointSourceAttributes
from sinapsis_glassbox_yolo.helpers.tags import Tags
from sinapsis_glassbox_yolo.helpers.weights import (
    checkpoint_from_upstream,
    require_existing_file,
    validate_weight_source,
)


class GlassboxYOLOValAttributes(CheckpointSourceAttributes):
    """Attributes for the GlassboxYOLOVal template.

    Also takes `weights` and `weights_generic_key`; exactly one of them must be set.

    data (str | None): Dataset YAML with a `val` split. Defaults to None, which uses the dataset recorded in the
        checkpoint's training config.
    batch_size (int): Validation batch size. Defaults to 32.
    imgsz (int | None): Validation image size in pixels. Defaults to None, which uses the size used in training.
    device (str): `auto`, `cpu` or a CUDA device such as `cuda:0`. Defaults to `auto`.
    workers (int): Dataloader workers. Defaults to 0.
    use_ema (bool): Evaluate the EMA weights stored in the checkpoint (when it has them) instead of the raw weights.
        Defaults to True.
    per_class (bool): Also log per-class precision, recall and mAP. Defaults to False.
    """

    data: str | None = None
    batch_size: int = Field(default=32, ge=1)
    imgsz: int | None = Field(default=None, gt=0, multiple_of=32)
    workers: int = Field(default=0, ge=0)
    per_class: bool = False


@execute_template_n_times_wrapper
class GlassboxYOLOVal(Template):
    """Evaluates a glassbox-yolo checkpoint on the validation split of a dataset.

    Uses glassbox-yolo's own loss, NMS and mAP code, the same as validation during training. The metrics dict is
    stored under `generic_data[<instance name>]` with the keys `val_loss`, `val_box_loss`, `val_cls_loss`,
    `val_dfl_loss`, `precision`, `recall`, `mAP50`, `mAP50-95` and `fitness`. The input DataContainer is otherwise
    untouched and its images are not used.

    Set `weights` to an official model identifier or checkpoint file, or set `weights_generic_key` to the instance name of an upstream
    `GlassboxYOLOTrain` Template to validate the model it just trained.

    Validation runs once per Agent run (`n_times_execute`, default 1), so the Template is safe in loop-forever Agents.

    Usage example:

    agent:
      name: yolo_validation

    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}

    - template_name: GlassboxYOLOVal
      class_name: GlassboxYOLOVal
      template_input: InputTemplate
      attributes:
        weights: runs/my_detector/train/weights/best.pt
        data: dataset/data.yaml
        per_class: true
    """

    AttributesBaseModel = GlassboxYOLOValAttributes
    UIProperties = UIPropertiesMetadata(
        category="Object Detection",
        output_type=OutputTypes.MULTIMODAL,
        tags=[
            Tags.GLASSBOX_YOLO,
            Tags.YOLO,
            Tags.YOLO11,
            Tags.OBJECT_DETECTION,
            Tags.VALIDATION,
            Tags.PYTORCH,
        ],
    )
    attributes: GlassboxYOLOValAttributes

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        if self.attributes.weights is not None:
            validate_weight_source(self.attributes.weights)
        if self.attributes.data is not None:
            require_existing_file(self.attributes.data, "Dataset YAML")

    def _resolve_weights(self, container: DataContainer) -> str:
        if self.attributes.weights is not None:
            return validate_weight_source(self.attributes.weights)
        key = self.attributes.weights_generic_key
        if key is None:
            raise RuntimeError("No checkpoint source configured.")
        return checkpoint_from_upstream(self._get_generic_data(container, key), key)

    def execute(self, container: DataContainer) -> DataContainer:
        """Validates the checkpoint and stores the metrics in the container's `generic_data`.

        Args:
            container (DataContainer): Input data-container. It is returned unchanged apart from the new
                `generic_data` entry.

        Returns:
            DataContainer: The same data-container.
        """
        atts = self.attributes
        weights = self._resolve_weights(container)
        self.logger.info(f"Validating {weights}")
        metrics = validate(
            weights,
            data=str(require_existing_file(atts.data, "Dataset YAML"))
            if atts.data is not None
            else None,
            batch=atts.batch_size,
            imgsz=atts.imgsz,
            device=atts.device,
            workers=atts.workers,
            use_ema=atts.use_ema,
            per_class=atts.per_class,
        )
        self._set_generic_data(container, dict(metrics))
        return container
