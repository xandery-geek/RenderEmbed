import math
import unicodedata
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from .fonts import FontRun, SystemFontResolver
from .parser import normalize_rendering_text, parse_renderable_elements
from .types import (
    THEMES,
    DynamicRenderingPolicy,
    RenderableElement,
    RendererPolicy,
    RoutingDecision,
    TextLine,
)


MAX_SUBSTRATE_PIXELS = 100_000_000
MAX_ASPECT_RATIO = 200


def _strong_direction(text: str) -> Literal["ltr", "rtl"] | None:
    for character in text:
        bidi_class = unicodedata.bidirectional(character)
        if bidi_class in {"R", "AL"}:
            return "rtl"
        if bidi_class == "L":
            return "ltr"
    return None


def _line_direction(text: str) -> Literal["ltr", "rtl"]:
    return _strong_direction(text) or "ltr"


def visual_run_order(
    runs: tuple[FontRun, ...],
    base_direction: Literal["ltr", "rtl"],
) -> list[FontRun]:
    # RAQM reorders bidi within one draw call, not across them.
    if len(runs) < 2:
        return list(runs)
    opposite = "rtl" if base_direction == "ltr" else "ltr"
    directions = [_strong_direction(run.text) or base_direction for run in runs]
    order = list(range(len(runs)))
    if base_direction == "rtl":
        order.reverse()
        directions.reverse()
    visual: list[FontRun] = []
    index = 0
    while index < len(order):
        if directions[index] != opposite:
            visual.append(runs[order[index]])
            index += 1
            continue
        end = index
        while end < len(order) and directions[end] == opposite:
            end += 1
        visual.extend(runs[position] for position in reversed(order[index:end]))
        index = end
    return visual


def _layout_line(
    draw: ImageDraw.ImageDraw,
    text: str,
    fonts: SystemFontResolver,
    font_size: int,
) -> TextLine:
    direction = _line_direction(text)
    runs = tuple(fonts.split_supported_runs(text, font_size))
    width = sum(
        draw.textlength(run.text, font=run.font, direction=direction) for run in runs
    )
    return TextLine(text=text, runs=runs, direction=direction, width=width)


def _split_token(
    draw: ImageDraw.ImageDraw,
    token: str,
    max_width: int,
    fonts: SystemFontResolver,
    font_size: int,
) -> list[TextLine]:
    chunks: list[TextLine] = []
    current = ""
    for character in token:
        candidate = _layout_line(draw, current + character, fonts, font_size)
        if current and candidate.width > max_width:
            chunks.append(_layout_line(draw, current, fonts, font_size))
            current = character
        else:
            current += character
    if current:
        chunks.append(_layout_line(draw, current, fonts, font_size))
    return chunks


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    fonts: SystemFontResolver,
    font_size: int,
) -> tuple[TextLine, ...]:
    if max_width <= 0:
        raise ValueError("max_width must be positive")
    if not text:
        return ()
    lines: list[TextLine] = []
    for source_line in text.split("\n"):
        if not source_line:
            lines.append(TextLine(text="", runs=(), direction="ltr", width=0.0))
            continue
        current = ""
        for token in source_line.split():
            candidate_text = token if not current else f"{current} {token}"
            candidate = _layout_line(draw, candidate_text, fonts, font_size)
            if candidate.width <= max_width:
                current = candidate_text
                continue
            if current:
                lines.append(_layout_line(draw, current, fonts, font_size))
                current = ""
            token_line = _layout_line(draw, token, fonts, font_size)
            if token_line.width <= max_width:
                current = token
                continue
            chunks = _split_token(draw, token, max_width, fonts, font_size)
            lines.extend(chunks[:-1])
            current = chunks[-1].text
        if current:
            lines.append(_layout_line(draw, current, fonts, font_size))
    return tuple(lines)


@dataclass(frozen=True)
class _CardLayout:
    source_type: Literal["text", "image"]
    label: str
    height: int
    lines: tuple[TextLine, ...] = ()
    columns: tuple[tuple[TextLine, ...], ...] = ()
    column_line_heights: tuple[tuple[int, ...], ...] = ()
    line_heights: tuple[int, ...] = ()
    image: Image.Image | None = None
    image_width: int = 0
    image_height: int = 0


@dataclass(frozen=True)
class _LayoutPlan:
    width: int
    height: int
    placements: tuple[tuple[tuple[int, int, int, int], _CardLayout], ...]
    decision: RoutingDecision


@dataclass(frozen=True)
class _RenderingContext:
    policy: RendererPolicy
    fonts: SystemFontResolver
    label_bboxes: dict[str, tuple[int, int, int, int]]
    label_heights: dict[str, int]
    label_fonts: dict[str, ImageFont.FreeTypeFont]

    @property
    def content_gap(self) -> int:
        if isinstance(self.policy, DynamicRenderingPolicy):
            return max(1, self.policy.shared_style.line_leading)
        return self.policy.spacing // 2

    @property
    def _style(self):
        if isinstance(self.policy, DynamicRenderingPolicy):
            return self.policy.shared_style
        return self.policy

    @property
    def palette(self):
        return THEMES[self._style.theme]

    @property
    def card_chrome(self) -> str:
        return self._style.card_chrome

    def label_width(self, label: str) -> int:
        if self.card_chrome == "plain":
            return 0
        return self.label_bboxes[label][2] - self.label_bboxes[label][0]

    def label_block_height(self, label: str) -> int:
        if self.card_chrome == "plain":
            return 0
        return self.label_heights[label] + self.content_gap

    @property
    def content_background(self) -> tuple[int, int, int]:
        if self.card_chrome == "plain":
            return self.palette.substrate
        return self.palette.card

    @property
    def card_gap(self) -> int:
        if isinstance(self.policy, DynamicRenderingPolicy):
            return self.policy.shared_style.gap
        return self.policy.spacing


class VisualSubstrateRenderer:
    def __init__(
        self,
        policy: RendererPolicy,
        fonts: SystemFontResolver,
    ) -> None:
        self.policy = policy
        self.fonts = fonts
        self._font_resolvers = {policy.font_family: fonts}
        context = self._build_context(policy, fonts)
        self._contexts = {policy: context}

    @staticmethod
    def _build_context(
        policy: RendererPolicy,
        fonts: SystemFontResolver,
    ) -> _RenderingContext:
        scratch = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        label_bboxes: dict[str, tuple[int, int, int, int]] = {}
        label_heights: dict[str, int] = {}
        label_fonts: dict[str, ImageFont.FreeTypeFont] = {}
        for side in ("QUERY", "CANDIDATE"):
            for source_type in ("IMAGE", "TEXT"):
                label = f"{side} · {source_type}"
                font = fonts.font_for_text(label, policy.label_font_size)
                label_bboxes[label] = scratch.textbbox(
                    (0, 0), label, font=font, direction="ltr"
                )
                ascent, descent = font.getmetrics()
                label_heights[label] = ascent + descent
                label_fonts[label] = font
        return _RenderingContext(
            policy, fonts, label_bboxes, label_heights, label_fonts
        )

    def _context_for(self, policy: RendererPolicy | None) -> _RenderingContext:
        active_policy = policy or self.policy
        context = self._contexts.get(active_policy)
        if context is not None:
            return context
        fonts = self._font_resolvers.get(active_policy.font_family)
        if fonts is None:
            fonts = SystemFontResolver.load(active_policy.font_family)
            self._font_resolvers[active_policy.font_family] = fonts
        context = self._build_context(active_policy, fonts)
        self._contexts[active_policy] = context
        return context

    def _plan(
        self,
        elements: tuple[RenderableElement, ...],
        side: Literal["query", "candidate"],
        context: _RenderingContext,
    ) -> _LayoutPlan:
        scratch = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        if isinstance(context.policy, DynamicRenderingPolicy):
            return self._dynamic_plan(scratch, elements, side, context)
        return self._stack_plan(scratch, elements, side, context)

    def _render_plan(
        self,
        plan: _LayoutPlan,
        context: _RenderingContext,
    ) -> Image.Image:
        return self._render_dynamic_plan(plan, context)

    def render(
        self,
        text: str | None,
        image: Image.Image | None,
        side: Literal["query", "candidate"],
        policy: RendererPolicy | None = None,
    ) -> Image.Image:
        context = self._context_for(policy)
        elements = parse_renderable_elements(text, image, side)
        return self._render_plan(self._plan(elements, side, context), context)

    def render_semantic_negative(
        self,
        positive_text: str | None,
        positive_image: Image.Image | None,
        negative_text: str | None,
        negative_image: Image.Image | None,
        side: Literal["query", "candidate"],
        replacement_source_type: Literal["text", "image"] | None,
    ) -> Image.Image:
        if replacement_source_type is None:
            return self.render(negative_text, negative_image, side)

        positive_elements = parse_renderable_elements(
            positive_text, positive_image, side
        )
        negative_elements = parse_renderable_elements(
            negative_text, negative_image, side
        )
        positive_match = next(
            (
                (index, element)
                for index, element in enumerate(positive_elements)
                if element.source_type == replacement_source_type
            ),
            None,
        )
        negative_element = next(
            (
                element
                for element in negative_elements
                if element.source_type == replacement_source_type
            ),
            None,
        )
        if positive_match is None or negative_element is None:
            raise ValueError(
                f"{replacement_source_type} replacement requires matching elements"
            )

        context = self._context_for(None)
        positive_index, positive_element = positive_match
        plan = self._plan(positive_elements, side, context)
        substrate = self._render_plan(plan, context)
        box, layout = plan.placements[positive_index]
        content_left, content_top, content_right, content_bottom = self._content_box(
            box, layout, context
        )
        content_width = content_right - content_left
        content_height = content_bottom - content_top
        patch = Image.new(
            "RGB", (content_width, content_height), context.content_background
        )

        if replacement_source_type == "text":
            assert isinstance(positive_element.content, str)
            assert isinstance(negative_element.content, str)
            original = normalize_rendering_text(positive_element.content) or ""
            replacement = normalize_rendering_text(negative_element.content) or ""
            replacement = replacement[: len(original)]
            patch_draw = ImageDraw.Draw(patch)
            column_gap = 0
            line_width = content_width
            if layout.columns:
                assert isinstance(context.policy, DynamicRenderingPolicy)
                column_gap = context.policy.shared_style.padding
                line_width = (content_width - column_gap) // 2
            lines = wrap_text(
                patch_draw,
                replacement,
                line_width,
                context.fonts,
                context.policy.font_size,
            )
            if layout.columns:
                split = (len(lines) + 1) // 2
                columns = (lines[:split], lines[split:])
            else:
                columns = (lines,)
            for index, column in enumerate(columns):
                x = index * (line_width + column_gap)
                y = 0
                for line in column:
                    line_height = self._line_height(line, context)
                    self._draw_text_line(
                        patch_draw,
                        x,
                        y,
                        line,
                        line_width,
                        context,
                    )
                    y += line_height
        else:
            assert isinstance(negative_element.content, Image.Image)
            converted = self._rgb_on_white(negative_element.content)
            scale = min(
                1.0,
                content_width / converted.width,
                content_height / converted.height,
            )
            target = (
                max(1, round(converted.width * scale)),
                max(1, round(converted.height * scale)),
            )
            if converted.size != target:
                converted = converted.resize(target, Image.Resampling.LANCZOS)
            patch.paste(converted, ((content_width - target[0]) // 2, 0))

        substrate.paste(patch, (content_left, content_top))
        return substrate

    def _content_box(
        self,
        box: tuple[int, int, int, int],
        layout: _CardLayout,
        context: _RenderingContext,
    ) -> tuple[int, int, int, int]:
        left, top, right, bottom = box
        content_left = left + context.policy.spacing
        content_top = (
            top + context.policy.spacing + context.label_block_height(layout.label)
        )
        return (
            content_left,
            content_top,
            right - context.policy.spacing,
            bottom - context.policy.spacing,
        )

    def _dynamic_plan(
        self,
        draw: ImageDraw.ImageDraw,
        elements: tuple[RenderableElement, ...],
        side: Literal["query", "candidate"],
        context: _RenderingContext,
    ) -> _LayoutPlan:
        assert isinstance(context.policy, DynamicRenderingPolicy)
        stack = self._stack_plan(draw, elements, side, context)
        source_types = tuple(element.source_type for element in elements)

        if source_types == ("text",):
            aspect_ratio = stack.height / stack.width
            columns = self._two_column_plan(draw, elements[0], side, stack.width, context)
            if columns is not None and aspect_ratio >= context.policy.router.text_aspect_threshold:
                return self._with_decision(
                    columns,
                    RoutingDecision(
                        layout="text_two_column",
                        aspect_ratio=aspect_ratio,
                        estimated_pixels=self._estimated_pixels(
                            columns.width, columns.height
                        ),
                    ),
                )
            reason = (
                "lane_too_narrow"
                if columns is None
                else "text_aspect_below_threshold"
            )
            return self._with_decision(
                stack,
                RoutingDecision(
                    layout="single_stack",
                    aspect_ratio=aspect_ratio,
                    estimated_pixels=self._estimated_pixels(stack.width, stack.height),
                    fallback_reason=reason,
                ),
            )

        if len(elements) == 2 and set(source_types) == {"text", "image"}:
            side_by_side = self._side_by_side_plan(draw, elements, side, context)
            if side_by_side is None:
                return self._with_decision(
                    stack,
                    RoutingDecision(
                        layout="single_stack",
                        estimated_pixels=self._estimated_pixels(
                            stack.width, stack.height
                        ),
                        fallback_reason="lane_too_narrow",
                    ),
                )
            heights = [layout.height for _, layout in side_by_side.placements]
            height_ratio = max(heights) / min(heights)
            side_pixels = self._estimated_pixels(
                side_by_side.width, side_by_side.height
            )
            stack_pixels = self._estimated_pixels(stack.width, stack.height)
            balanced = height_ratio <= context.policy.router.mixed_balance_threshold
            saves_pixels = side_pixels < stack_pixels
            if balanced and saves_pixels:
                return self._with_decision(
                    side_by_side,
                    RoutingDecision(
                        layout="mixed_side_by_side",
                        height_ratio=height_ratio,
                        estimated_pixels=side_pixels,
                    ),
                )
            return self._with_decision(
                stack,
                RoutingDecision(
                    layout="single_stack",
                    height_ratio=height_ratio,
                    estimated_pixels=stack_pixels,
                    fallback_reason=(
                        "height_imbalance" if not balanced else "no_token_reduction"
                    ),
                ),
            )

        fallback_reason = (
            None if source_types == ("image",) else "unsupported_composition"
        )
        return self._with_decision(
            stack,
            RoutingDecision(
                layout="single_stack",
                estimated_pixels=self._estimated_pixels(stack.width, stack.height),
                fallback_reason=fallback_reason,
            ),
        )

    def _stack_plan(
        self,
        draw: ImageDraw.ImageDraw,
        elements: tuple[RenderableElement, ...],
        side: Literal["query", "candidate"],
        context: _RenderingContext,
    ) -> _LayoutPlan:
        width = self._substrate_width(draw, elements, side, context)
        content_width = width - 2 * context.policy.spacing
        layouts = tuple(
            self._layout_element(
                draw,
                element.content,
                element.source_type,
                side,
                content_width,
                context,
            )
            for element in elements
        )
        gap = context.card_gap
        height = sum(layout.height for layout in layouts) + gap * (len(layouts) - 1)
        placements = []
        top = 0
        for layout in layouts:
            placements.append(((0, top, width, top + layout.height), layout))
            top += layout.height + gap
        return _LayoutPlan(
            width=width,
            height=height,
            placements=tuple(placements),
            decision=RoutingDecision(layout="single_stack"),
        )

    def _two_column_plan(
        self,
        draw: ImageDraw.ImageDraw,
        element: RenderableElement,
        side: Literal["query", "candidate"],
        stack_width: int,
        context: _RenderingContext,
    ) -> _LayoutPlan | None:
        assert isinstance(context.policy, DynamicRenderingPolicy)
        padding = context.policy.shared_style.padding
        min_lane_width = context.policy.layouts.text_two_column.min_lane_width
        natural_width = max(stack_width, 2 * min_lane_width + 3 * padding)
        width = min(
            context.policy.max_width,
            max(context.policy.min_width, natural_width),
        )
        content_width = width - 2 * padding
        column_width = (content_width - padding) // 2
        if column_width < min_lane_width:
            return None
        layout = self._layout_element(
            draw,
            element.content,
            "text",
            side,
            content_width,
            context,
            text_columns=2,
        )
        if not layout.columns[1]:
            return None
        return _LayoutPlan(
            width=width,
            height=layout.height,
            placements=(((0, 0, width, layout.height), layout),),
            decision=RoutingDecision(layout="text_two_column"),
        )

    def _side_by_side_plan(
        self,
        draw: ImageDraw.ImageDraw,
        elements: tuple[RenderableElement, ...],
        side: Literal["query", "candidate"],
        context: _RenderingContext,
    ) -> _LayoutPlan | None:
        assert isinstance(context.policy, DynamicRenderingPolicy)
        padding = context.policy.shared_style.padding
        gap = context.policy.shared_style.gap
        min_lane_width = context.policy.layouts.mixed_side_by_side.min_lane_width
        preferred_widths = []
        for element in elements:
            label = f"{side.upper()} · {element.source_type.upper()}"
            label_width = context.label_width(label)
            if element.source_type == "image":
                content_width = element.content.width
            else:
                content_width = math.ceil(
                    self._natural_text_width(draw, element.content, context)
                )
            preferred_widths.append(max(min_lane_width, content_width, label_width))
        natural_width = 2 * (max(preferred_widths) + 2 * padding) + gap
        width = min(
            context.policy.max_width,
            max(context.policy.min_width, natural_width),
        )
        lane_width = (width - gap) // 2
        content_width = lane_width - 2 * padding
        if content_width < min_lane_width:
            return None
        width = 2 * lane_width + gap
        layouts = tuple(
            self._layout_element(
                draw,
                element.content,
                element.source_type,
                side,
                content_width,
                context,
            )
            for element in elements
        )
        height = max(layout.height for layout in layouts)
        placements = (
            ((0, 0, lane_width, layouts[0].height), layouts[0]),
            (
                (lane_width + gap, 0, width, layouts[1].height),
                layouts[1],
            ),
        )
        return _LayoutPlan(
            width=width,
            height=height,
            placements=placements,
            decision=RoutingDecision(layout="mixed_side_by_side"),
        )

    @staticmethod
    def _with_decision(
        plan: _LayoutPlan,
        decision: RoutingDecision,
    ) -> _LayoutPlan:
        return _LayoutPlan(
            width=plan.width,
            height=plan.height,
            placements=plan.placements,
            decision=decision,
        )

    @staticmethod
    def _estimated_pixels(width: int, height: int) -> int:
        return width * height

    def _render_dynamic_plan(self, plan: _LayoutPlan, context: _RenderingContext) -> Image.Image:
        self._validate_dimensions(plan.width, plan.height)
        substrate = Image.new(
            "RGB", (plan.width, plan.height), context.palette.substrate
        )
        draw = ImageDraw.Draw(substrate)
        for box, layout in plan.placements:
            self._draw_card(substrate, draw, box, layout, context)
        substrate.info["rendering_layout"] = plan.decision.layout
        substrate.info["rendering_fallback_reason"] = (
            plan.decision.fallback_reason or ""
        )
        return substrate

    @staticmethod
    def _validate_dimensions(width: int, height: int) -> None:
        aspect_ratio = max(width / height, height / width)
        if aspect_ratio > MAX_ASPECT_RATIO:
            raise ValueError(
                f"Natural substrate aspect ratio {aspect_ratio:.3f} exceeds {MAX_ASPECT_RATIO}"
            )
        if width * height > MAX_SUBSTRATE_PIXELS:
            raise ValueError(
                f"Natural substrate exceeds safe pixel limit {MAX_SUBSTRATE_PIXELS}"
            )

    def _substrate_width(
        self,
        draw: ImageDraw.ImageDraw,
        elements: tuple[RenderableElement, ...],
        side: Literal["query", "candidate"],
        context: _RenderingContext,
    ) -> int:
        labels = tuple(
            f"{side.upper()} · {element.source_type.upper()}" for element in elements
        )
        widest_label = max(
            context.label_width(label) for label in labels
        )
        images = tuple(
            element.content
            for element in elements
            if element.source_type == "image"
        )
        has_text = any(element.source_type == "text" for element in elements)
        if images:
            image_width = max(image.width for image in images)
            natural_width = max(image_width, widest_label) + 2 * context.policy.spacing
            minimum = context.policy.min_width if has_text else 1
            return min(context.policy.max_width, max(minimum, natural_width))

        natural_text_width = max(
            self._natural_text_width(draw, element.content, context)
            for element in elements
            if element.source_type == "text"
        )
        natural_width = math.ceil(max(natural_text_width, widest_label)) + 2 * context.policy.spacing
        return min(context.policy.max_width, max(context.policy.min_width, natural_width))

    def _natural_text_width(
        self,
        draw: ImageDraw.ImageDraw,
        content: str | Image.Image,
        context: _RenderingContext,
    ) -> float:
        return max(
            _layout_line(draw, line, context.fonts, context.policy.font_size).width
            for line in content.split("\n")
        )

    def _line_height(self, line: TextLine, context: _RenderingContext) -> int:
        if not line.runs:
            return context.policy.spacing
        metrics = [run.font.getmetrics() for run in line.runs]
        ascent = max(value for value, _ in metrics)
        descent = max(value for _, value in metrics)
        return ascent + descent + context.content_gap

    def _layout_element(
        self,
        draw: ImageDraw.ImageDraw,
        content: str | Image.Image,
        source_type: Literal["text", "image"],
        side: Literal["query", "candidate"],
        content_width: int,
        context: _RenderingContext,
        text_columns: int = 1,
    ) -> _CardLayout:
        label = f"{side.upper()} · {source_type.upper()}"
        label_block = context.label_block_height(label)
        if source_type == "text":
            if not isinstance(content, str):
                raise TypeError("text element content must be a string")
            line_width = content_width
            if text_columns == 2:
                assert isinstance(context.policy, DynamicRenderingPolicy)
                line_width = (
                    content_width - context.policy.shared_style.padding
                ) // 2
            lines = wrap_text(
                draw,
                content,
                line_width,
                context.fonts,
                context.policy.font_size,
            )
            line_heights = tuple(self._line_height(line, context) for line in lines)
            columns: tuple[tuple[TextLine, ...], ...] = ()
            column_line_heights: tuple[tuple[int, ...], ...] = ()
            body_height = sum(line_heights)
            if text_columns == 2:
                split = (len(lines) + 1) // 2
                columns = (lines[:split], lines[split:])
                column_line_heights = (
                    line_heights[:split],
                    line_heights[split:],
                )
                body_height = max(
                    sum(heights) for heights in column_line_heights
                )
            height = 2 * context.policy.spacing + label_block + body_height
            return _CardLayout(
                source_type,
                label,
                height,
                lines=lines if text_columns == 1 else (),
                line_heights=line_heights if text_columns == 1 else (),
                columns=columns,
                column_line_heights=column_line_heights,
            )
        width, height = content.size
        if width <= 0 or height <= 0:
            raise ValueError("source image dimensions must be positive")
        if width > content_width:
            image_width = content_width
            image_height = max(1, round(height * content_width / width))
        else:
            image_width = width
            image_height = height
        card_height = 2 * context.policy.spacing + label_block + image_height
        return _CardLayout(
            source_type,
            label,
            card_height,
            image=content,
            image_width=image_width,
            image_height=image_height,
        )

    def _draw_card(
        self,
        substrate: Image.Image,
        draw: ImageDraw.ImageDraw,
        box: tuple[int, int, int, int],
        layout: _CardLayout,
        context: _RenderingContext,
    ) -> None:
        left, top, right, bottom = box
        if context.card_chrome == "full":
            draw.rectangle((left, top, right - 1, bottom - 1), fill=context.palette.card)
            draw.rectangle(
                (left, top, right - 1, bottom - 1), outline=context.palette.border, width=1
            )
        content_width = right - left - 2 * context.policy.spacing
        content_left = left + context.policy.spacing
        label_top = top + context.policy.spacing
        if context.card_chrome == "full":
            draw.text(
                (content_left, label_top),
                layout.label,
                font=context.label_fonts[layout.label],
                fill=context.palette.label,
                direction="ltr",
            )
        content_top = label_top + context.label_block_height(layout.label)
        if layout.source_type == "text":
            y = content_top
            if layout.columns:
                assert isinstance(context.policy, DynamicRenderingPolicy)
                column_gap = context.policy.shared_style.padding
                column_width = (content_width - column_gap) // 2
                for index, (lines, heights) in enumerate(
                    zip(layout.columns, layout.column_line_heights)
                ):
                    x = content_left + index * (column_width + column_gap)
                    y = content_top
                    for line, line_height in zip(lines, heights):
                        self._draw_text_line(draw, x, y, line, column_width, context)
                        y += line_height
                return
            for line, line_height in zip(layout.lines, layout.line_heights):
                self._draw_text_line(draw, content_left, y, line, content_width, context)
                y += line_height
            return
        assert layout.image is not None
        converted = self._rgb_on_white(layout.image)
        target_size = (layout.image_width, layout.image_height)
        if converted.size != target_size:
            converted = converted.resize(target_size, Image.Resampling.LANCZOS)
        image_left = content_left + (content_width - layout.image_width) // 2
        substrate.paste(converted, (image_left, content_top))

    def _draw_text_line(
        self,
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        line: TextLine,
        content_width: int,
        context: _RenderingContext,
    ) -> None:
        if not line.runs:
            return
        baseline = y + max(run.font.getmetrics()[0] for run in line.runs)
        cursor = float(x) if line.direction == "ltr" else x + content_width - line.width
        for run in visual_run_order(line.runs, line.direction):
            draw.text(
                (cursor, baseline),
                run.text,
                font=run.font,
                fill=context.palette.body,
                direction=line.direction,
                anchor="ls",
            )
            cursor += draw.textlength(
                run.text, font=run.font, direction=line.direction
            )

    @staticmethod
    def _rgb_on_white(image: Image.Image) -> Image.Image:
        if "A" not in image.getbands() and "transparency" not in image.info:
            return image.convert("RGB")
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(background, rgba).convert("RGB")
