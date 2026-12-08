import re
import unicodedata
from typing import Literal

from PIL import Image

from .types import RenderableElement


_IMAGE_PLACEHOLDER = "<|image_1|>"


def normalize_rendering_text(text: str) -> str | None:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        character
        if character == "\n" or unicodedata.category(character) != "Cc"
        else " "
        for character in text
    )
    text = text.replace("\u00ad", "").replace("\u200b", "")
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.split("\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n")
    return normalized or None


def parse_renderable_elements(
    text: str | None,
    image: Image.Image | None,
    side: Literal["query", "candidate"],
) -> tuple[RenderableElement, ...]:
    placeholder_count = text.count(_IMAGE_PLACEHOLDER) if text is not None else 0
    if placeholder_count > 1:
        raise ValueError("retrieval unit contains multiple image placeholders")
    if placeholder_count and image is None:
        raise ValueError("image placeholder requires an image")

    contents: list[tuple[str | Image.Image, Literal["text", "image"]]] = []
    if placeholder_count:
        before, after = text.split(_IMAGE_PLACEHOLDER)
        normalized = normalize_rendering_text(before)
        if normalized is not None:
            contents.append((normalized, "text"))
        contents.append((image, "image"))
        normalized = normalize_rendering_text(after)
        if normalized is not None:
            contents.append((normalized, "text"))
    else:
        normalized = normalize_rendering_text(text) if text is not None else None
        if image is not None:
            contents.append((image, "image"))
        if normalized is not None:
            contents.append((normalized, "text"))

    if not contents:
        raise ValueError("retrieval unit cannot be empty")

    return tuple(
        RenderableElement(content, source_type, side)
        for content, source_type in contents
    )
