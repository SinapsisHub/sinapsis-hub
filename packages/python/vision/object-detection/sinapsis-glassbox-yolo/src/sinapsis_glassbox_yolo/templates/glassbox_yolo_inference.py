"""Batched Glassbox YOLO inference on Sinapsis image packets."""

from dataclasses import dataclass

import numpy as np
from glassbox_yolo import Detection, GlassboxYOLO, InferenceConfig
from pydantic import Field
from sinapsis.data_transport import BoundingBox, DataContainer, ImageAnnotations, ImagePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributeType, UIPropertiesMetadata

from sinapsis_glassbox_yolo.helpers.images import ColorSpace, to_bgr
from sinapsis_glassbox_yolo.helpers.attributes import CheckpointSourceAttributes
from sinapsis_glassbox_yolo.helpers.tags import Tags
from sinapsis_glassbox_yolo.helpers.weights import (
    CheckpointRevision,
    checkpoint_from_upstream,
    validate_weight_source,
)


class GlassboxYOLOInferenceAttributes(CheckpointSourceAttributes):
    """Configure batched detection using a pretrained or trained checkpoint.

    Attributes:
        imgsz: Inference resolution; defaults to the checkpoint resolution.
        conf_threshold: Minimum detection confidence.
        iou_threshold: Non-maximum suppression IoU threshold.
        max_detections: Maximum detections per image.
        batch_size: Maximum images per forward pass.
        labels_to_keep: Class names to retain; None retains all, [] retains none.
        default_color_space: Channel order when packet color metadata is absent.
    """

    imgsz: int | None = Field(default=None, gt=0, multiple_of=32)
    conf_threshold: float = Field(default=0.25, ge=0, le=1)
    iou_threshold: float = Field(default=0.45, ge=0, le=1)
    max_detections: int = Field(default=300, gt=0)
    batch_size: int = Field(default=8, gt=0)
    labels_to_keep: list[str] | None = None
    default_color_space: ColorSpace = ColorSpace.RGB

    def inference_options(self) -> InferenceConfig:
        """Translate Sinapsis-facing names into the upstream public options."""
        return InferenceConfig(
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            batch_size=self.batch_size,
        )


@dataclass(frozen=True, slots=True)
class LoadedDetector:
    """An inference model and its checkpoint revision."""

    model: GlassboxYOLO
    revision: CheckpointRevision
    labels: frozenset[str] | None


def to_annotation(detection: Detection) -> ImageAnnotations:
    """Translate original-image xyxy coordinates to Sinapsis pixel xywh."""
    x1, y1, x2, y2 = detection.xyxy
    width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return ImageAnnotations(
        label=detection.class_id,
        label_str=detection.class_name,
        confidence_score=detection.confidence,
        bbox=BoundingBox(x=x1, y=y1, w=width, h=height),
        area=width * height,
    )


class GlassboxYOLOInference(Template):
    """Append object detections to image packets without changing their pixels.

    The detector is loaded once on demand. An upstream training result can
    replace it, even when the new checkpoint uses the same filename. Containers
    without images pass through unchanged. Existing annotations are retained.
    """

    AttributesBaseModel = GlassboxYOLOInferenceAttributes
    UIProperties = UIPropertiesMetadata(
        category="Object Detection",
        output_type=OutputTypes.IMAGE,
        tags=[
            Tags.GLASSBOX_YOLO,
            Tags.YOLO,
            Tags.YOLO11,
            Tags.OBJECT_DETECTION,
            Tags.IMAGE,
            Tags.INFERENCE,
        ],
    )
    attributes: GlassboxYOLOInferenceAttributes

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        self._detector: LoadedDetector | None = None
        if self.attributes.weights is not None:
            validate_weight_source(self.attributes.weights)

    def _load(self, source: str) -> LoadedDetector:
        """Load and validate a replacement before publishing it to the Template."""
        model = GlassboxYOLO.from_pretrained(
            source, device=self.attributes.device, use_ema=self.attributes.use_ema
        )
        requested = self.attributes.labels_to_keep
        labels = None if requested is None else frozenset(requested)
        if labels is not None:
            unknown = labels.difference(model.names.values())
            if unknown:
                raise ValueError(
                    f"Unknown labels_to_keep: {sorted(unknown)}. Available: {sorted(model.names.values())}."
                )
        return LoadedDetector(model, CheckpointRevision.from_path(model.checkpoint), labels)

    def _detector_for(self, container: DataContainer) -> LoadedDetector:
        """Reuse the detector or resolve a newly supplied upstream checkpoint."""
        current = self._detector
        if self.attributes.weights is not None:
            if current is None:
                self._detector = self._load(self.attributes.weights)
        else:
            key = self.attributes.weights_generic_key
            if key is None:
                raise RuntimeError("No checkpoint source configured.")
            upstream = container.generic_data.get(key)
            if key in container.generic_data or current is None:
                source = checkpoint_from_upstream(upstream, key)
                revision = CheckpointRevision.from_path(source)
                if current is None or revision != current.revision:
                    self._detector = self._load(source)
        if self._detector is None:
            raise RuntimeError("Detector was not initialized.")
        return self._detector

    def _image(self, packet: ImagePacket) -> np.ndarray:
        """Convert a packet's declared colour order to the backend's BGR input."""
        color = packet.color_space
        return to_bgr(
            np.asarray(packet.content),
            color.name if color is not None else self.attributes.default_color_space,
        )

    def execute(self, container: DataContainer) -> DataContainer:
        """Run bounded batches and append annotations only after successful inference."""
        if not container.images:
            return container
        detector = self._detector_for(container)
        options = self.attributes.inference_options()
        pending: list[list[ImageAnnotations]] = []
        for start in range(0, len(container.images), options.batch_size):
            packets = container.images[start : start + options.batch_size]
            results = detector.model.predict(
                [self._image(packet) for packet in packets], options=options
            )
            for _, result in zip(packets, results, strict=True):
                pending.append(
                    [
                        to_annotation(detection)
                        for detection in result.detections
                        if detector.labels is None or detection.class_name in detector.labels
                    ]
                )
        for packet, annotations in zip(container.images, pending, strict=True):
            packet.annotations.extend(annotations)
        return container

    def reset_state(self, template_name: str | None = None) -> None:
        """Release the cached detector; the next nonempty input reloads it."""
        self._detector = None
