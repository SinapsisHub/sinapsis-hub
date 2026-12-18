"""Composable numerical transformations on canonical packet contents."""
from abc import abstractmethod
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator
from sinapsis.data_transport import DataContainer
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata


class PacketAttributes(TemplateAttributes):
    """Select the packet collections to transform; preserve all other packets."""

    collections: list[Literal["images", "texts", "audios", "time_series"]] = Field(default_factory=lambda: ["images"], min_length=1)

    @model_validator(mode="after")
    def unique_collections(self) -> "PacketAttributes":
        if len(set(self.collections)) != len(self.collections):
            raise ValueError("Select each packet collection once")
        return self


class PacketTransform(Template):
    """Transform content, not the packet or its identity; no implicit split or merge."""

    AttributesBaseModel = PacketAttributes
    attributes: PacketAttributes

    @abstractmethod
    def transform(self, content: Any) -> Any:
        """Return one transformed numerical payload."""

    def execute(self, container: DataContainer) -> DataContainer:
        pending = [(p, self.transform(p.content)) for c in self.attributes.collections for p in getattr(container, c)]
        for packet, content in pending:
            packet.content = content
        return container


class DLPackToTorch(PacketTransform):
    """Import a local DLPack producer into Torch; no host transfer.

    Default shares storage. Enable copy for independent Torch storage. The
    producer must obey DLPack stream and ownership semantics.
    """

    class AttributesBaseModel(PacketAttributes):
        copy: bool = False

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "DLPack", "Torch"])

    def transform(self, content: Any) -> Any:
        import torch
        if not hasattr(content, "__dlpack__"):
            raise TypeError("Expected a DLPack producer")
        tensor = torch.from_dlpack(content)
        return tensor.clone() if self.attributes.copy else tensor


class DLPackToNumPy(PacketTransform):
    """Import CPU DLPack content. CUDA/Metal requires explicit device transfer."""

    class AttributesBaseModel(PacketAttributes):
        copy: bool = True

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "DLPack", "NumPy"])

    def transform(self, content: Any) -> np.ndarray:
        if not hasattr(content, "__dlpack_device__") or content.__dlpack_device__()[0] != 1:
            raise ValueError("NumPy requires CPU DLPack content; no implicit offload")
        array = np.from_dlpack(content)
        return array.copy() if self.attributes.copy else array


class NumPyToTorch(PacketTransform):
    """Convert NumPy content to Torch; copy opt-in, optional explicit device transfer."""

    class AttributesBaseModel(PacketAttributes):
        device: str = "cpu"
        copy: bool = False

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "NumPy", "Torch"])

    def transform(self, content: Any) -> Any:
        import torch
        if not isinstance(content, np.ndarray):
            raise TypeError("Expected NumPy content")
        if not self.attributes.copy and (not content.flags.writeable or any(s < 0 for s in content.strides)):
            raise ValueError("Read-only or negative-stride arrays require copy=True")
        source = content.copy() if self.attributes.copy else content
        return torch.from_numpy(source).to(self.attributes.device)


class TorchToNumPy(PacketTransform):
    """Explicitly detach, transfer to host and expose NumPy; copy by default."""

    class AttributesBaseModel(PacketAttributes):
        copy: bool = True

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "Torch", "NumPy"])

    def transform(self, content: Any) -> np.ndarray:
        import torch
        if not isinstance(content, torch.Tensor):
            raise TypeError("Expected Torch tensor")
        array = content.detach().cpu().numpy()
        return array.copy() if self.attributes.copy else array


class TensorToDevice(PacketTransform):
    """Move an existing Torch payload; no implicit representation conversion."""

    class AttributesBaseModel(PacketAttributes):
        device: str
        non_blocking: bool = False

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "Torch", "Device"])

    def transform(self, content: Any) -> Any:
        import torch
        if not isinstance(content, torch.Tensor):
            raise TypeError("Expected Torch tensor")
        return content.to(self.attributes.device, non_blocking=self.attributes.non_blocking)


def _torch_tensor(value: Any) -> bool:
    import sys
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(value, torch.Tensor)


class TensorCast(PacketTransform):
    """Cast NumPy or Torch content without moving devices."""

    class AttributesBaseModel(PacketAttributes):
        dtype: Literal["float16", "float32", "float64", "int8", "uint8", "int32", "int64", "bool"] = "float32"

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "Cast"])

    def transform(self, content: Any) -> Any:
        if isinstance(content, np.ndarray):
            return content.astype(self.attributes.dtype, copy=False)
        if _torch_tensor(content):
            import torch
            return content.to(dtype=getattr(torch, self.attributes.dtype))
        raise TypeError("Expected NumPy or Torch content; convert DLPack first")


class TensorPermute(PacketTransform):
    """Reorder axes; may return a view. Does not copy or change dtype."""

    class AttributesBaseModel(PacketAttributes):
        axes: list[int] = Field(min_length=1)

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "Layout"])

    def transform(self, content: Any) -> Any:
        if isinstance(content, np.ndarray):
            return content.transpose(self.attributes.axes)
        if _torch_tensor(content):
            return content.permute(*self.attributes.axes)
        raise TypeError("Expected NumPy or Torch content")


class TensorReshape(PacketTransform):
    """Reshape content; -1 is permitted once by the backend."""

    class AttributesBaseModel(PacketAttributes):
        shape: list[int] = Field(min_length=1)

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "Shape"])

    def transform(self, content: Any) -> Any:
        if isinstance(content, np.ndarray) or _torch_tensor(content):
            return content.reshape(self.attributes.shape)
        raise TypeError("Expected NumPy or Torch content")


class TensorNormalize(PacketTransform):
    """Apply (content * scale - mean) / std to floating NumPy or Torch content.

    Mean/std may be scalars or per-channel vectors; axis selects the channel dimension.
    Use TensorCast before normalization. No image-specific hidden color conversion.
    """

    class AttributesBaseModel(PacketAttributes):
        scale: float = 1.0
        mean: list[float] = Field(default_factory=lambda: [0.0], min_length=1)
        std: list[float] = Field(default_factory=lambda: [1.0], min_length=1)
        axis: int = -1

        @model_validator(mode="after")
        def validate_statistics(self) -> "TensorNormalize.AttributesBaseModel":
            if any(x <= 0 or not np.isfinite(x) for x in self.std) or not np.isfinite(self.scale) or not all(np.isfinite(self.mean)):
                raise ValueError("Require finite scale/mean and positive finite standard deviations")
            return self

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Tensor", "Normalize"])

    def transform(self, content: Any) -> Any:
        a = self.attributes
        if isinstance(content, np.ndarray):
            if content.dtype.kind != "f":
                raise TypeError("Cast to floating dtype before normalization")
            create = lambda values: np.asarray(values, dtype=content.dtype)
        elif _torch_tensor(content):
            if not content.is_floating_point():
                raise TypeError("Cast to floating dtype before normalization")
            create = content.new_tensor
        else:
            raise TypeError("Expected NumPy or Torch content")
        if not -content.ndim <= a.axis < content.ndim:
            raise ValueError("Channel axis out of range")
        axis = a.axis % content.ndim
        def stats(values: list[float]) -> Any:
            if len(values) not in (1, content.shape[axis]):
                raise ValueError("Statistics must be scalar or match the channel count")
            shape = [1] * content.ndim; shape[axis] = len(values)
            return create(values).reshape(shape)
        return (content * a.scale - stats(a.mean)) / stats(a.std)


class ImageResize(Template):
    """Resize unannotated HWC images with OpenCV; metadata and identity retained.

    Reject existing annotations instead of silently invalidating coordinates. Use
    a task-aware resize Template for annotated data. No letterbox or normalization.
    """

    class AttributesBaseModel(TemplateAttributes):
        height: int = Field(gt=0)
        width: int = Field(gt=0)
        interpolation: Literal["linear", "area", "nearest"] = "linear"

    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.IMAGE, tags=["Image", "Resize"])

    def execute(self, container: DataContainer) -> DataContainer:
        import cv2
        a = self.attributes
        pending = []
        for packet in container.images:
            if packet.annotations:
                raise ValueError("Resize of annotated images requires coordinate-aware processing")
            value = packet.content
            if not isinstance(value, np.ndarray) or value.ndim != 3:
                raise ValueError("Expected HWC NumPy image")
            resized = cv2.resize(value, (a.width, a.height), interpolation=getattr(cv2, f"INTER_{a.interpolation.upper()}"))
            if resized.ndim == 2:
                resized = resized[..., None]
            pending.append((packet, resized))
        for packet, value in pending:
            packet.content = value
        return container
