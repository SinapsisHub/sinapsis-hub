"""Training Template backed by Glassbox YOLO's validated configuration."""

from sinapsis.data_transport import DataContainer
from sinapsis.template import (
    OutputTypes,
    Template,
    TemplateAttributes,
    TemplateAttributeType,
    UIPropertiesMetadata,
    execute_template_n_times_wrapper,
)

from sinapsis_glassbox_yolo.helpers.tags import Tags
from sinapsis_glassbox_yolo.helpers.training import TrainingConfig, train_detector
from sinapsis_glassbox_yolo.helpers.weights import require_existing_file, validate_weight_source


class GlassboxYOLOTrainAttributes(TemplateAttributes):
    """Configure training without copying the detector library's schema.

    Attributes:
        config: Validated Glassbox YOLO training configuration. Set extra.nc
            for custom classes and pretrained to an official model or checkpoint.
    """

    config: TrainingConfig


@execute_template_n_times_wrapper
class GlassboxYOLOTrain(Template):
    """Train from scratch, fine-tune or resume, once per Agent run by default.

    Results are JSON-compatible and stored under the Template instance name in
    generic_data. best_model and last_model contain absolute checkpoint paths.
    Training reads its own YOLO dataset, not the incoming image packets.
    """

    AttributesBaseModel = GlassboxYOLOTrainAttributes
    UIProperties = UIPropertiesMetadata(
        category="Object Detection",
        output_type=OutputTypes.MULTIMODAL,
        tags=[
            Tags.GLASSBOX_YOLO,
            Tags.YOLO,
            Tags.YOLO11,
            Tags.OBJECT_DETECTION,
            Tags.TRAINING,
            Tags.PYTORCH,
        ],
    )
    attributes: GlassboxYOLOTrainAttributes

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        config = self.attributes.config
        require_existing_file(config.data, "Dataset YAML")
        if isinstance(config.resume, str):
            require_existing_file(config.resume, "Resume checkpoint")
        elif not config.resume and config.pretrained is not None:
            validate_weight_source(config.pretrained)

    def execute(self, container: DataContainer) -> DataContainer:
        """Train and publish the validated result for downstream Templates."""
        config = self.attributes.config
        self.logger.info(f"Training {config.model} for {config.epochs} epochs on {config.data}")
        result = train_detector(config)
        self._set_generic_data(container, result.model_dump(mode="json"))
        return container
