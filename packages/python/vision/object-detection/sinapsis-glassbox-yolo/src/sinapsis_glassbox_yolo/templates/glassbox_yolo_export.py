"""Export a Glassbox YOLO checkpoint to ONNX as a separate Agent step."""

from glassbox_yolo import GlassboxYOLO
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


class GlassboxYOLOExportAttributes(CheckpointSourceAttributes):
    """Configure a dedicated ONNX export operation.

    Attributes:
        output: Destination ONNX file, separate from pretrained cache files.
        imgsz: Export resolution; defaults to the checkpoint resolution.
        opset: ONNX operator set version.
        dynamic: Enable dynamic axes.
        batch_size: Example batch size used for export.
        simplify: Simplify exported graph using onnxslim.
    """

    device: str = Field(default="cpu", pattern=r"^(cpu|cuda(?::[0-9]+)?)$")
    output: str = Field(min_length=1, pattern=r"(?i)\.onnx$")
    imgsz: int | None = Field(default=None, gt=0, multiple_of=32)
    opset: int = Field(default=12, gt=0)
    dynamic: bool = False
    batch_size: int = Field(default=1, gt=0)
    simplify: bool = False


@execute_template_n_times_wrapper
class GlassboxYOLOExport(Template):
    """Export an official or trained detector and publish its ONNX path.

    Install the export extra to use this Template. Errors propagate instead of
    being swallowed by training's optional post-training export.
    """

    AttributesBaseModel = GlassboxYOLOExportAttributes
    UIProperties = UIPropertiesMetadata(
        category="Object Detection",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.GLASSBOX_YOLO, Tags.YOLO, Tags.OBJECT_DETECTION, Tags.EXPORT, Tags.ONNX],
    )
    attributes: GlassboxYOLOExportAttributes

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        if self.attributes.weights is not None:
            validate_weight_source(self.attributes.weights)

    def execute(self, container: DataContainer) -> DataContainer:
        """Export the configured checkpoint and store the absolute output path."""
        atts = self.attributes
        if atts.weights is not None:
            source = validate_weight_source(atts.weights)
        else:
            key = atts.weights_generic_key
            if key is None:
                raise RuntimeError("No checkpoint source configured.")
            source = checkpoint_from_upstream(self._get_generic_data(container, key), key)
        model = GlassboxYOLO.from_pretrained(source, device=atts.device, use_ema=atts.use_ema)
        output = model.export(
            output=atts.output,
            imgsz=atts.imgsz,
            opset=atts.opset,
            dynamic=atts.dynamic,
            batch=atts.batch_size,
            simplify=atts.simplify,
            device=atts.device,
        )
        output = require_existing_file(output, "ONNX export")
        self._set_generic_data(
            container, {"onnx_model": str(output), "checkpoint": str(model.checkpoint)}
        )
        return container
