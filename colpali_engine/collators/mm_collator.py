import ast
import hashlib
from dataclasses import dataclass
from itertools import zip_longest
from os import PathLike, fspath
from typing import Any, Dict, List, Literal

import torch
from PIL import Image

from colpali_engine.collators.visual_retriever_collator import prefix_keys
from colpali_engine.rendering import (
    AlternativePolicySampler,
    SystemFontError,
    VisualSubstrateRenderer,
    parse_renderable_elements,
)
from colpali_engine.rendering.types import RendererPolicy
from colpali_engine.utils.mm_utils import IMAGE_PLACEHOLDER, clean_text as _clean_text
from colpali_engine.utils.mm_utils import is_pil_image, resolve_image
from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor


def _parse_negatives(value: Any | None) -> list[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError(f"expected a list of negatives, got {type(parsed).__name__}: {value!r}")
    return parsed


@dataclass(frozen=True)
class _ParsedUnit:
    processor_text: str | None
    image: Image.Image | None
    render_text: Any | None
    image_identity: str | None


@dataclass(frozen=True)
class _ParsedExample:
    query: _ParsedUnit
    positive: _ParsedUnit
    negatives: tuple[_ParsedUnit, ...]
    target_id: int


@dataclass(frozen=True)
class _RenderedBatch:
    queries: list[Image.Image]
    positives: list[Image.Image]
    negatives: list[Image.Image]
    alternatives: list[Image.Image] | None


def _path_identity(value: Any | None) -> str | None:
    if not isinstance(value, (str, PathLike)):
        return None
    path = fspath(value)
    return path if path else None


def _same_image(positive: _ParsedUnit, negative: _ParsedUnit) -> bool:
    if positive.image_identity is not None and negative.image_identity is not None:
        return positive.image_identity == negative.image_identity
    return positive.image is negative.image


def _classify_semantic_negative(
    positive: _ParsedUnit,
    negative: _ParsedUnit,
) -> tuple[Literal["text", "image"] | None, bool]:
    positive_elements = parse_renderable_elements(
        positive.render_text, positive.image, "candidate"
    )
    negative_elements = parse_renderable_elements(
        negative.render_text, negative.image, "candidate"
    )
    replacement_source_type: Literal["text", "image"] | None = None
    for positive_element in positive_elements:
        negative_element = next(
            (
                element
                for element in negative_elements
                if element.source_type == positive_element.source_type
            ),
            None,
        )
        if negative_element is None:
            continue
        if positive_element.source_type == "text":
            if positive_element.content != negative_element.content:
                replacement_source_type = "text"
                break
        elif not _same_image(positive, negative):
            replacement_source_type = "image"
            break

    identical = len(positive_elements) == len(negative_elements)
    for positive_element, negative_element in zip(
        positive_elements, negative_elements
    ):
        if positive_element.source_type != negative_element.source_type:
            identical = False
            break
        if positive_element.source_type == "text":
            if positive_element.content != negative_element.content:
                identical = False
                break
        elif not _same_image(positive, negative):
            identical = False
            break
    return replacement_source_type, identical


def _contextual_error(
    error: Exception,
    example: dict[str, Any],
    side: str,
) -> RuntimeError:
    context = "\n".join(
        (
            f"dataset={example.get('__dataset_name__')}",
            f"subset={example.get('__subset__')}",
            f"row={example.get('__row_index__')}",
            f"side={side}",
        )
    )
    return RuntimeError(f"{error}\n{context}")


def _resolve_image(
    value: Any | None,
    image_path: Any | None,
    example: dict[str, Any],
    side: str,
) -> Image.Image | None:
    try:
        if is_pil_image(value):
            return value
        return resolve_image(image_path or value, example.get("__image_root__"))
    except OSError as error:
        raise _contextual_error(error, example, side) from error


def _normalize_mmeb_render_text(
    value: Any | None,
    image: Image.Image | None,
) -> Any | None:
    if image is not None or not isinstance(value, str):
        return value
    if value.count(IMAGE_PLACEHOLDER) != 1:
        return value
    text = value.replace(IMAGE_PLACEHOLDER, "").strip()
    return text or None


def target_identity(text: Any | None, image_path: Any | None) -> int:
    """
    Stable int64 id for a retrieval target, shared by every rank.

    Python's `hash()` is salted per process, so it cannot be used: ranks must agree for the
    gathered id vector to line up. Targets with no identifying content get a random id, which
    keeps them from being treated as duplicates of anything.
    """
    parts = [part for part in (_clean_text(text), _clean_text(image_path)) if part]
    if not parts:
        return int(torch.randint(-(2**62), 2**62, (1,)).item())
    digest = hashlib.blake2b("\x00".join(parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def filter_hard_negatives(values: list[Any], count: int) -> list[Any]:
    values = list(values)
    if not values:
        return []
    if len(values) < count:
        values.extend([values[-1]] * (count - len(values)))
    return values[:count]


class MultimodalRetrieverCollator:
    query_prefix = "query_"
    pos_doc_prefix = "doc_"
    neg_doc_prefix = "neg_doc_"
    alt_doc_prefix = "alt_doc_"
    # Rows here count images, not examples: a batch mixing image and text-only documents has
    # fewer of them than examples, so they cannot carry a (batch, negatives) axis.
    image_indexed_keys = ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")

    def __init__(
        self,
        processor: BaseVisualRetrieverProcessor,
        max_length: int = 2048,
        doc_max_length: int = 2048,
        num_negative: int | None = None,
        renderer: VisualSubstrateRenderer | None = None,
        semantic_negative_enabled: bool = False,
        alternative_policy_sampler: AlternativePolicySampler | None = None,
    ):
        if (
            semantic_negative_enabled or alternative_policy_sampler is not None
        ) and renderer is None:
            raise ValueError("interventional rendering requires renderer")
        if semantic_negative_enabled and num_negative != 1:
            raise ValueError("semantic negative rendering requires exactly one negative")
        self.processor = processor
        self.max_length = max_length
        self.doc_max_length = doc_max_length
        self.num_negative = num_negative
        self.renderer = renderer
        self.semantic_negative_enabled = semantic_negative_enabled
        self.alternative_policy_sampler = alternative_policy_sampler

    def _parse_mmeb_unit(
        self,
        raw_text: Any | None,
        image_value: Any | None,
        image_path: Any | None,
        example: dict[str, Any],
        side: str,
    ) -> _ParsedUnit:
        if isinstance(raw_text, str) and raw_text.count(IMAGE_PLACEHOLDER) > 1:
            error = ValueError(
                "retrieval unit contains multiple image placeholders"
            )
            raise _contextual_error(error, example, side) from error

        processor_text = _clean_text(raw_text)
        image = _resolve_image(image_value, image_path, example, side)
        return _ParsedUnit(
            processor_text=processor_text,
            image=image,
            render_text=_normalize_mmeb_render_text(raw_text, image),
            image_identity=(
                _path_identity(image_path)
                or _path_identity(image_value)
                or _path_identity(getattr(image, "filename", None))
            ),
        )

    def _parse_colpali_example(self, example: dict[str, Any]) -> _ParsedExample:
        query = _ParsedUnit(
            processor_text=_clean_text(example.get("query")),
            image=None,
            render_text=example.get("query"),
            image_identity=None,
        )
        image_value = example.get("image")
        image_path = example.get("image_path")
        doc_img = _resolve_image(image_value, image_path, example, "positive")
        positive = _ParsedUnit(
            processor_text=None,
            image=doc_img,
            render_text=None,
            image_identity=(
                _path_identity(image_path)
                or _path_identity(image_value)
                or _path_identity(getattr(doc_img, "filename", None))
            ),
        )
        return _ParsedExample(
            query=query,
            positive=positive,
            negatives=(),
            target_id=target_identity(None, image_path),
        )

    def _parse_mmeb_example(self, example: dict[str, Any]) -> _ParsedExample:
        query = self._parse_mmeb_unit(
            example.get("qry"),
            example.get("qry_image"),
            example.get("qry_image_path"),
            example,
            "query",
        )
        positive = self._parse_mmeb_unit(
            example.get("pos_text"),
            example.get("pos_image"),
            example.get("pos_image_path"),
            example,
            "positive",
        )

        negative_units: list[_ParsedUnit] = []
        if self.num_negative is not None and self.num_negative > 0:
            try:
                raw_texts = _parse_negatives(example.get("neg_text"))
                image_paths = _parse_negatives(example.get("neg_image_path"))
            except (SyntaxError, TypeError, ValueError) as error:
                raise _contextual_error(error, example, "negative") from error

            for index, (raw_text, image_path) in enumerate(
                zip_longest(raw_texts, image_paths, fillvalue=None)
            ):
                unit = self._parse_mmeb_unit(
                    raw_text,
                    None,
                    image_path,
                    example,
                    f"negative[{index}]",
                )
                if unit.processor_text is not None or unit.image is not None:
                    negative_units.append(unit)

            if self.semantic_negative_enabled:
                for unit in negative_units:
                    _, identical = _classify_semantic_negative(positive, unit)
                    if not identical:
                        negative_units = [unit]
                        break

            negative_units = filter_hard_negatives(
                negative_units,
                self.num_negative,
            )

        return _ParsedExample(
            query=query,
            positive=positive,
            negatives=tuple(negative_units),
            target_id=target_identity(
                example.get("pos_text"), example.get("pos_image_path")
            ),
        )

    def _parse_example(self, example: dict[str, Any]) -> _ParsedExample:
        source_format = example.get("__source_format__")
        if source_format == "colpali":
            return self._parse_colpali_example(example)
        if source_format == "mmeb":
            return self._parse_mmeb_example(example)
        raise ValueError(f"Unknown source format: {source_format!r}")

    def _render(
        self,
        text: str | None,
        image: Image.Image | None,
        example: dict[str, Any],
        side: str,
        policy: RendererPolicy | None = None,
    ) -> Image.Image:
        if self.renderer is None:
            raise RuntimeError("renderer is not configured")
        renderer_side = "query" if side == "query" else "candidate"
        try:
            return self.renderer.render(text, image, renderer_side, policy=policy)
        except (SystemFontError, TypeError, ValueError) as error:
            raise _contextual_error(error, example, side) from error

    def _render_semantic_negative(
        self,
        positive: _ParsedUnit,
        negative: _ParsedUnit,
        example: dict[str, Any],
    ) -> Image.Image:
        replacement_source_type, identical = _classify_semantic_negative(
            positive, negative
        )
        if identical:
            error = ValueError("labeled negative is identical to the positive candidate")
            raise _contextual_error(error, example, "negative[0]") from error
        try:
            return self.renderer.render_semantic_negative(
                positive.render_text,
                positive.image,
                negative.render_text,
                negative.image,
                "candidate",
                replacement_source_type,
            )
        except (SystemFontError, TypeError, ValueError) as error:
            raise _contextual_error(error, example, "negative[0]") from error

    def _render_batch(
        self,
        examples: list[dict[str, Any]],
        parsed_examples: list[_ParsedExample],
    ) -> _RenderedBatch:
        queries = [
            self._render(parsed.query.render_text, parsed.query.image, source, "query")
            for source, parsed in zip(examples, parsed_examples)
        ]
        positives = [
            self._render(
                parsed.positive.render_text,
                parsed.positive.image,
                source,
                "positive",
            )
            for source, parsed in zip(examples, parsed_examples)
        ]
        if self.semantic_negative_enabled:
            negatives = [
                self._render_semantic_negative(
                    parsed.positive,
                    parsed.negatives[0],
                    source,
                )
                for source, parsed in zip(examples, parsed_examples)
            ]
        else:
            negatives = [
                self._render(
                    negative.render_text,
                    negative.image,
                    source,
                    f"negative[{index}]",
                )
                for source, parsed in zip(examples, parsed_examples)
                for index, negative in enumerate(parsed.negatives)
            ]

        alternatives = None
        if self.alternative_policy_sampler is not None:
            alternative_policy = self.alternative_policy_sampler.sample()
            alternatives = [
                self._render(
                    parsed.positive.render_text,
                    parsed.positive.image,
                    source,
                    "positive",
                    policy=alternative_policy,
                )
                for source, parsed in zip(examples, parsed_examples)
            ]
        return _RenderedBatch(queries, positives, negatives, alternatives)

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        parsed_examples = [self._parse_example(example) for example in examples]
        expected_negatives = self.num_negative or 0
        if any(
            len(parsed.negatives) != expected_negatives
            for parsed in parsed_examples
        ):
            raise ValueError(
                f"every example must yield {expected_negatives} negatives"
            )

        query_texts = [parsed.query.processor_text for parsed in parsed_examples]
        query_imgs = [parsed.query.image for parsed in parsed_examples]
        doc_texts = [parsed.positive.processor_text for parsed in parsed_examples]
        doc_imgs = [parsed.positive.image for parsed in parsed_examples]
        alt_doc_imgs: list[Image.Image] | None = None

        if self.renderer is not None:
            rendered = self._render_batch(examples, parsed_examples)
            query_imgs = rendered.queries
            doc_imgs = rendered.positives
            flat_neg_imgs = rendered.negatives
            alt_doc_imgs = rendered.alternatives
            query_texts = [None] * len(query_imgs)
            doc_texts = [None] * len(doc_imgs)
            flat_neg_texts = [None] * len(flat_neg_imgs)
            query_kwargs = {"suffix": ""}
        else:
            flat_neg_texts = [
                negative.processor_text
                for parsed in parsed_examples
                for negative in parsed.negatives
            ]
            flat_neg_imgs = [
                negative.image
                for parsed in parsed_examples
                for negative in parsed.negatives
            ]
            query_kwargs = {}

        batch_query = self.processor.process_mm_queries(
            queries=query_texts,
            query_images=query_imgs,
            max_length=self.max_length,
            **query_kwargs,
        )
        batch_doc = self.processor.process_mm_documents(
            docs=doc_texts,
            doc_images=doc_imgs,
            max_length=self.doc_max_length,
        )

        batch_all = prefix_keys(batch_query, self.query_prefix)
        batch_all.update(prefix_keys(batch_doc, self.pos_doc_prefix))
        if alt_doc_imgs is not None:
            batch_alt_doc = self.processor.process_mm_documents(
                docs=[None] * len(alt_doc_imgs),
                doc_images=alt_doc_imgs,
                max_length=self.doc_max_length,
            )
            batch_all.update(prefix_keys(batch_alt_doc, self.alt_doc_prefix))
        # Unprefixed: the trainer routes batch entries to the model by prefix, and this is loss input.
        batch_all["target_ids"] = torch.tensor(
            [parsed.target_id for parsed in parsed_examples], dtype=torch.int64
        )

        if expected_negatives > 0:
            neg_batch_doc = self.processor.process_mm_documents(
                docs=flat_neg_texts,
                doc_images=flat_neg_imgs,
                max_length=self.doc_max_length,
            )
            batch_size = len(parsed_examples)
            for key, value in neg_batch_doc.items():
                if isinstance(value, torch.Tensor) and key not in self.image_indexed_keys:
                    neg_batch_doc[key] = value.view(
                        batch_size,
                        expected_negatives,
                        *value.shape[1:],
                    )
            batch_all.update(prefix_keys(neg_batch_doc, self.neg_doc_prefix))

        return batch_all
