from enum import StrEnum


class Tags(StrEnum):
    """Enumeration for tags used by the glassbox-yolo templates."""

    GLASSBOX_YOLO = "glassbox_yolo"
    YOLO = "yolo"
    YOLO11 = "yolo11"
    OBJECT_DETECTION = "object_detection"
    IMAGE = "image"
    TRAINING = "training"
    VALIDATION = "validation"
    INFERENCE = "inference"
    PYTORCH = "pytorch"
    EXPORT = "export"
    ONNX = "onnx"
