import base64
from dataclasses import asdict, is_dataclass
from io import BytesIO
from typing import Any

from PIL import Image 



def image_array_to_base64(image_array: Any, fmt: str = "JPEG") -> str:
    """Convert an image array into a base64 string.

    Args:
        image_array (Any): Image packet content, typically a numpy array.
        fmt (str): Output image format for encoding.

    Returns:
        str: Base64-encoded image bytes.
    """
    image = Image.fromarray(image_array)
    if fmt.upper() == "JPEG" and image.mode not in {"RGB", "L"}:
        image = image.convert("RGB")

    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def image_array_to_data_uri(image_array: Any, fmt: str = "JPEG") -> str:
    """Convert an image array into a base64 data URI.

    Args:
        image_array (Any): Image packet content, typically a numpy array.
        fmt (str): Output image format for encoding.

    Returns:
        str: Base64 data URI.
    """
    mime = f"image/{fmt.lower()}"
    encoded = image_array_to_base64(image_array, fmt=fmt)
    return f"data:{mime};base64,{encoded}"
