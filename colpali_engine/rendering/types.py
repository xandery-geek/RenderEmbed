from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from PIL import Image

if TYPE_CHECKING:
    from .fonts import FontRun


@dataclass(frozen=True)
class RenderableElement:
    content: str | Image.Image
    source_type: Literal["text", "image"]
    semantic_role: Literal["query", "candidate"]


@dataclass(frozen=True)
class TextLine:
    text: str
    runs: tuple["FontRun", ...]
    direction: Literal["ltr", "rtl"]
    width: float


def _required_mapping(mapping: dict[str, Any], fields: set[str], name: str) -> None:
    unknown = set(mapping) - fields
    missing = fields - set(mapping)
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(sorted(missing))}")


@dataclass(frozen=True)
class RenderingPolicy:
    packing_template: Literal["single_column"]
    min_width: int
    max_width: int
    font_family: str
    font_size: int
    label_font_size: int
    spacing: int
    text_columns: int
    missing_glyph_policy: Literal["error"]
    theme: str = "light"
    card_chrome: str = "full"

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> "RenderingPolicy":
        fields = {
            "packing_template",
            "min_width",
            "max_width",
            "font_family",
            "font_size",
            "label_font_size",
            "spacing",
            "text_columns",
            "missing_glyph_policy",
            "theme",
            "card_chrome",
        }
        normalized = dict(mapping)
        normalized.setdefault("label_font_size", normalized.get("font_size"))
        normalized.setdefault("theme", "light")
        normalized.setdefault("card_chrome", "full")
        _required_mapping(normalized, fields, cls.__name__)
        if mapping["packing_template"] != "single_column":
            raise ValueError("packing_template must be 'single_column'")
        if mapping["missing_glyph_policy"] != "error":
            raise ValueError("missing_glyph_policy must be 'error'")
        for field in ("min_width", "max_width", "font_size", "label_font_size", "spacing", "text_columns"):
            value = normalized[field]
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if mapping["min_width"] > mapping["max_width"]:
            raise ValueError("min_width must not exceed max_width")
        if mapping["min_width"] <= 2 * mapping["spacing"]:
            raise ValueError("min_width must exceed twice spacing")
        if mapping["text_columns"] != 1:
            raise ValueError("text_columns must be 1")
        if not isinstance(mapping["font_family"], str) or not mapping["font_family"].strip():
            raise ValueError("font_family must be a non-empty string")
        if normalized["theme"] not in THEMES:
            raise ValueError(f"theme must be one of {sorted(THEMES)}")
        if normalized["card_chrome"] not in CARD_CHROMES:
            raise ValueError(f"card_chrome must be one of {sorted(CARD_CHROMES)}")
        return cls(**normalized)


def _positive_integer(mapping: dict[str, Any], field: str, name: str) -> int:
    value = mapping.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name}.{field} must be a positive integer")
    return value


def _positive_number(mapping: dict[str, Any], field: str, name: str) -> float:
    value = mapping.get(field)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name}.{field} must be positive")
    return float(value)


@dataclass(frozen=True)
class Palette:
    substrate: tuple[int, int, int]
    card: tuple[int, int, int]
    border: tuple[int, int, int]
    label: tuple[int, int, int]
    body: tuple[int, int, int]


THEMES: dict[str, Palette] = {
    "light": Palette((243, 244, 246), (255, 255, 255), (203, 213, 225), (51, 65, 85), (17, 24, 39)),
    "high_contrast": Palette((255, 255, 255), (255, 255, 255), (0, 0, 0), (0, 0, 0), (0, 0, 0)),
    "dark": Palette((17, 24, 39), (31, 41, 55), (75, 85, 99), (156, 163, 175), (243, 244, 246)),
}

# full: card fill, border and label; plain: content only.
CARD_CHROMES = ("full", "plain")


@dataclass(frozen=True)
class SharedRenderingStyle:
    min_width: int
    max_width: int
    font_family: str
    font_size: int
    label_font_size: int
    line_leading: int
    padding: int
    gap: int
    theme: str
    card_chrome: str
    missing_glyph_policy: Literal["error"]
    image_upscale: Literal[False]
    image_crop: Literal[False]

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> "SharedRenderingStyle":
        if not isinstance(mapping, dict):
            raise ValueError("rendering.shared_style must be a mapping")
        normalized = dict(mapping)
        normalized.setdefault("label_font_size", normalized.get("font_size"))
        values = {
            field: _positive_integer(normalized, field, "shared_style")
            for field in (
                "min_width",
                "max_width",
                "font_size",
                "label_font_size",
                "line_leading",
                "padding",
                "gap",
            )
        }
        if values["min_width"] > values["max_width"]:
            raise ValueError("min_width must not exceed max_width")
        if values["min_width"] <= 2 * values["padding"]:
            raise ValueError("min_width must exceed twice padding")
        font_family = normalized.get("font_family")
        if not isinstance(font_family, str) or not font_family.strip():
            raise ValueError("shared_style.font_family must be a non-empty string")
        if normalized.get("missing_glyph_policy") != "error":
            raise ValueError("shared_style.missing_glyph_policy must be 'error'")
        for field in ("image_upscale", "image_crop"):
            if normalized.get(field) is not False:
                raise ValueError(f"shared_style.{field} must be false")
        theme = normalized.get("theme", "light")
        if theme not in THEMES:
            raise ValueError(f"shared_style.theme must be one of {sorted(THEMES)}")
        card_chrome = normalized.get("card_chrome", "full")
        if card_chrome not in CARD_CHROMES:
            raise ValueError(
                f"shared_style.card_chrome must be one of {sorted(CARD_CHROMES)}"
            )
        return cls(
            **values,
            font_family=font_family,
            theme=theme,
            card_chrome=card_chrome,
            missing_glyph_policy="error",
            image_upscale=False,
            image_crop=False,
        )


@dataclass(frozen=True)
class DynamicLayout:
    min_lane_width: int

    DEFAULT_MIN_LANE_WIDTH = 180

    @classmethod
    def from_dict(cls, mapping: dict[str, Any] | None, name: str) -> "DynamicLayout":
        if mapping is None:
            mapping = {}
        if not isinstance(mapping, dict):
            raise ValueError(f"rendering.layouts.{name} must be a mapping")
        if "min_lane_width" not in mapping:
            return cls(min_lane_width=cls.DEFAULT_MIN_LANE_WIDTH)
        return cls(min_lane_width=_positive_integer(mapping, "min_lane_width", name))


@dataclass(frozen=True)
class DynamicLayouts:
    text_two_column: DynamicLayout
    mixed_side_by_side: DynamicLayout

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> "DynamicLayouts":
        if not isinstance(mapping, dict):
            raise ValueError("rendering.layouts must be a mapping")
        single_stack = mapping.get("single_stack")
        if not isinstance(single_stack, dict):
            raise ValueError("rendering.layouts.single_stack must be a mapping")
        return cls(
            text_two_column=DynamicLayout.from_dict(
                mapping.get("text_two_column"), "text_two_column"
            ),
            mixed_side_by_side=DynamicLayout.from_dict(
                mapping.get("mixed_side_by_side"), "mixed_side_by_side"
            ),
        )


@dataclass(frozen=True)
class DynamicRouter:
    text_aspect_threshold: float
    mixed_balance_threshold: float

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> "DynamicRouter":
        if not isinstance(mapping, dict):
            raise ValueError("rendering.router must be a mapping")
        return cls(
            text_aspect_threshold=_positive_number(
                mapping, "text_aspect_threshold", "router"
            ),
            mixed_balance_threshold=_positive_number(
                mapping, "mixed_balance_threshold", "router"
            ),
        )


@dataclass(frozen=True)
class DynamicRenderingPolicy:
    mode: Literal["dynamic_rule_based"]
    shared_style: SharedRenderingStyle
    layouts: DynamicLayouts
    router: DynamicRouter

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> "DynamicRenderingPolicy":
        if mapping.get("mode") != "dynamic_rule_based":
            raise ValueError("rendering.mode must be 'dynamic_rule_based'")
        return cls(
            mode="dynamic_rule_based",
            shared_style=SharedRenderingStyle.from_dict(mapping.get("shared_style")),
            layouts=DynamicLayouts.from_dict(mapping.get("layouts")),
            router=DynamicRouter.from_dict(mapping.get("router")),
        )

    @property
    def min_width(self) -> int:
        return self.shared_style.min_width

    @property
    def max_width(self) -> int:
        return self.shared_style.max_width

    @property
    def font_family(self) -> str:
        return self.shared_style.font_family

    @property
    def font_size(self) -> int:
        return self.shared_style.font_size

    @property
    def label_font_size(self) -> int:
        return self.shared_style.label_font_size

    @property
    def spacing(self) -> int:
        return self.shared_style.padding


RendererPolicy = RenderingPolicy | DynamicRenderingPolicy

LayoutName = Literal["single_stack", "text_two_column", "mixed_side_by_side"]


@dataclass(frozen=True)
class RoutingDecision:
    layout: LayoutName
    aspect_ratio: float | None = None
    height_ratio: float | None = None
    estimated_pixels: int | None = None
    fallback_reason: str | None = None
