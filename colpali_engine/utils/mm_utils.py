from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_PLACEHOLDER = "<|image_1|>"


def clean_text(value: Any | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    value = value.replace(IMAGE_PLACEHOLDER, "").strip()
    return value or None


def is_pil_image(value: Any) -> bool:
    return isinstance(value, Image.Image)


def resolve_image(value: Any | None, image_root: str | Path | None = None) -> Image.Image | None:
    """Returns a loaded RGB image for `value`, which may already be an image or a path.

    Relative paths are resolved against `image_root`. Returns None for an absent value, and
    raises FileNotFoundError when a path is given but does not exist.
    """
    if is_pil_image(value):
        return value
    if value in (None, ""):
        return None

    path = Path(str(value))
    if not path.is_absolute() and image_root:
        path = Path(image_root) / path
    if path.exists():
        return Image.open(path).convert("RGB")
    raise FileNotFoundError(f"Unable to resolve image path: {value}")
