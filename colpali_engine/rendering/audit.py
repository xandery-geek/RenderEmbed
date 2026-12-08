from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable, Literal, Mapping, Sequence

from PIL import Image


AuditSide = Literal["query", "candidate"]
AuditModality = Literal["text-only", "image-only", "mixed"]


@dataclass(frozen=True)
class ProcessorGeometry:
    output_size: tuple[int, int]
    raw_visual_token_count: int
    encoded_visual_token_count: int


@dataclass(frozen=True)
class AuditRecord:
    sample_id: str
    subset: str
    side: AuditSide
    modality: AuditModality
    raw_visual_token_count: int
    rendered_size: tuple[int, int]
    processor_output_size: tuple[int, int]
    encoded_visual_token_count: int


def _positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _edge_pixels(image_processor: object, name: str, size_name: str) -> int:
    value = getattr(image_processor, name, None)
    if value is None:
        size = getattr(image_processor, "size", None)
        if isinstance(size, Mapping):
            value = size.get(size_name)
    return _positive_int(value, f"processor.image_processor.{name}")


def _first_grid(output: object) -> tuple[int, int, int]:
    try:
        grid = output["image_grid_thw"]  # type: ignore[index]
    except (KeyError, TypeError) as error:
        raise ValueError("processor image output is missing image_grid_thw") from error
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    if not isinstance(grid, Sequence) or not grid:
        raise ValueError("processor image_grid_thw must contain one image grid")
    first = grid[0]
    if hasattr(first, "tolist"):
        first = first.tolist()
    if not isinstance(first, Sequence) or len(first) != 3:
        raise ValueError("processor image_grid_thw rows must contain (t, h, w)")
    temporal, height, width = (
        _positive_int(int(value), "processor image_grid_thw entry") for value in first
    )
    return temporal, height, width


def _processor_parameters(processor: object) -> tuple[object, int, int]:
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        raise ValueError("processor.image_processor is required for audit")
    patch_size = _positive_int(
        getattr(image_processor, "patch_size", None), "processor.image_processor.patch_size"
    )
    merge_size = _positive_int(
        getattr(image_processor, "merge_size", None), "processor.image_processor.merge_size"
    )
    return image_processor, patch_size, merge_size


def processor_max_visual_tokens(processor: object) -> int:
    image_processor, patch_size, merge_size = _processor_parameters(processor)
    max_pixels = _edge_pixels(image_processor, "max_pixels", "longest_edge")
    return max_pixels // (patch_size * merge_size) ** 2


def processor_geometry(processor: object, image: Image.Image) -> ProcessorGeometry:
    image_processor, patch_size, merge_size = _processor_parameters(processor)
    factor = patch_size * merge_size
    processor_output = image_processor(images=[image], return_tensors="pt")
    temporal, grid_height, grid_width = _first_grid(processor_output)
    patch_tokens = temporal * grid_height * grid_width
    merge_area = merge_size**2
    if patch_tokens % merge_area:
        raise ValueError("processor image_grid_thw is not divisible by merge_size squared")
    return ProcessorGeometry(
        output_size=(grid_width * patch_size, grid_height * patch_size),
        raw_visual_token_count=math.ceil(image.width / factor) * math.ceil(image.height / factor),
        encoded_visual_token_count=patch_tokens // merge_area,
    )



def _distribution(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": float(sum(values) / len(values)),
        "max": max(values),
    }


class AuditAccumulator:
    def __init__(self, max_visual_tokens: int) -> None:
        self.max_visual_tokens = _positive_int(max_visual_tokens, "max_visual_tokens")
        self._records: list[AuditRecord] = []

    def add(self, record: AuditRecord) -> None:
        self._records.append(record)

    def _summarize(self, records: Sequence[AuditRecord]) -> dict[str, object]:
        raw_values = [record.raw_visual_token_count for record in records]
        raw_distribution = _distribution(raw_values)
        raw_distribution["over_budget_ratio"] = sum(
            value > self.max_visual_tokens for value in raw_values
        ) / len(raw_values)
        return {
            "count": len(records),
            "raw_visual_token_count": raw_distribution,
            "rendered_size": {
                "width": _distribution([record.rendered_size[0] for record in records]),
                "height": _distribution([record.rendered_size[1] for record in records]),
            },
            "processor_output_size": {
                "width": _distribution(
                    [record.processor_output_size[0] for record in records]
                ),
                "height": _distribution(
                    [record.processor_output_size[1] for record in records]
                ),
                "pixels": _distribution(
                    [
                        record.processor_output_size[0]
                        * record.processor_output_size[1]
                        for record in records
                    ]
                ),
            },
            "encoded_visual_token_count": _distribution(
                [record.encoded_visual_token_count for record in records]
            ),
        }

    def summary(self) -> dict[str, object]:
        if not self._records:
            return {
                "max_visual_tokens": self.max_visual_tokens,
                "overall": {"count": 0},
                "by_subset": {},
            }
        by_subset: dict[str, list[AuditRecord]] = defaultdict(list)
        for record in self._records:
            by_subset[record.subset].append(record)
        return {
            "max_visual_tokens": self.max_visual_tokens,
            "overall": self._summarize(self._records),
            "by_subset": {
                key: self._summarize(records)
                for key, records in sorted(by_subset.items())
            },
        }


def build_manifest(
    *,
    rendering_policy: Mapping[str, object],
    max_visual_tokens: int,
    font_family: str,
    records: Iterable[AuditRecord],
    summary: Mapping[str, object],
) -> dict[str, object]:
    return {
        "header": {
            "schema_version": 1,
            "max_visual_tokens": max_visual_tokens,
            "rendering_policy": dict(rendering_policy),
            "font_family": font_family,
        },
        "summary": dict(summary),
        "samples": [asdict(record) for record in records],
    }
