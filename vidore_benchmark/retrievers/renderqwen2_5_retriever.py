from __future__ import annotations

from typing import Any, List, Optional, Union, cast

import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers.utils.import_utils import is_flash_attn_2_available

from colpali_engine.models.qwen2_5 import MMQwen2_5_Processor, RenderQwen2_5
from colpali_engine.rendering.factory import build_renderer, validate_rendering_config
from colpali_engine.rendering.types import RendererPolicy
from colpali_engine.utils.mm_utils import resolve_image
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever
from vidore_benchmark.retrievers.registry_utils import register_vision_retriever
from vidore_benchmark.utils.data_utils import ListDataset
from vidore_benchmark.utils.torch_utils import get_torch_device


def _resolve_torch_dtype(dtype: str | torch.dtype | None) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    if dtype in {"auto", "none", "None"}:
        return None
    if not hasattr(torch, dtype):
        raise ValueError(f"Unknown torch dtype: {dtype}")
    resolved = getattr(torch, dtype)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"`torch.{dtype}` is not a torch dtype")
    return resolved


def _resolve_rendering_policy(
    rendering_config: dict[str, Any] | None,
) -> RendererPolicy | None:
    if rendering_config is None:
        return None
    policy = validate_rendering_config(rendering_config)
    if policy is None:
        raise ValueError("Rendering policy overrides must be enabled")
    return policy


@register_vision_retriever("renderqwen2_5")
class RenderQwen2_5Retriever(BaseVisionRetriever):
    """
    ViDoRe retriever adapter for the RenderQwen2.5 anchor-token retriever.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: Optional[str] = None,
        base_model: Optional[str] = None,
        adapter_path: Optional[str] = None,
        processor_name_or_path: Optional[str] = None,
        device: str = "auto",
        num_workers: int = 0,
        num_query_meta_tokens: int = 16,
        num_doc_meta_tokens: int = 64,
        query_anchor_layout: str = "append",
        doc_anchor_layout: str = "append",
        anchor_tokens_per_group: int = 1,
        torch_dtype: str | torch.dtype | None = "bfloat16",
        attn_implementation: Optional[str] = "flash_attention_2",
        processor_config: Optional[dict[str, Any]] = None,
        rendering_config: Optional[dict[str, Any]] = None,
        query_rendering_config: Optional[dict[str, Any]] = None,
        document_rendering_config: Optional[dict[str, Any]] = None,
        **model_kwargs,
    ):
        super().__init__(use_visual_embedding=True)

        if rendering_config is None:
            rendering_config = {"enabled": False}
        self.renderer = build_renderer(rendering_config)
        self.query_rendering_policy = _resolve_rendering_policy(query_rendering_config)
        self.document_rendering_policy = _resolve_rendering_policy(document_rendering_config)
        if self.renderer is None and (
            self.query_rendering_policy is not None
            or self.document_rendering_policy is not None
        ):
            raise ValueError("Rendering policy overrides require `rendering.enabled: true`")
        if (
            "interleave" in {query_anchor_layout, doc_anchor_layout}
            and self.renderer is None
        ):
            raise ValueError(
                "An interleaved query/doc anchor layout requires `rendering.enabled: true`: the layout "
                "splits a visual token span, which only a rendered substrate guarantees."
            )

        # Truncation lengths are per-call arguments, not processor constructor arguments.
        processor_kwargs = dict(processor_config or {})
        self.max_length = processor_kwargs.pop("max_length", 2048)
        self.doc_max_length = processor_kwargs.pop("doc_max_length", 2048)

        self.device = get_torch_device(device)
        self.num_workers = num_workers
        dtype = _resolve_torch_dtype(torch_dtype)
        model_path = pretrained_model_name_or_path or base_model or adapter_path
        if model_path is None:
            raise ValueError("One of `pretrained_model_name_or_path`, `base_model`, or `adapter_path` must be set.")

        if attn_implementation == "flash_attention_2" and not is_flash_attn_2_available():
            attn_implementation = None

        model_kwargs = {
            "torch_dtype": dtype,
            "attn_implementation": attn_implementation,
            "num_query_meta_tokens": num_query_meta_tokens,
            "num_doc_meta_tokens": num_doc_meta_tokens,
            "query_anchor_layout": query_anchor_layout,
            "doc_anchor_layout": doc_anchor_layout,
            "anchor_tokens_per_group": anchor_tokens_per_group,
            **model_kwargs,
        }
        model_kwargs = {key: value for key, value in model_kwargs.items() if value is not None}

        self.model = cast(RenderQwen2_5, RenderQwen2_5.from_pretrained(model_path, **model_kwargs))
        if adapter_path is not None and (
            pretrained_model_name_or_path is None or adapter_path != pretrained_model_name_or_path
        ):
            from peft import PeftModel

            self.model = cast(RenderQwen2_5, PeftModel.from_pretrained(self.model, adapter_path))
        self.model.to(self.device)
        self.model.eval()

        processor_path = processor_name_or_path or adapter_path or pretrained_model_name_or_path or base_model
        self.processor = cast(
            MMQwen2_5_Processor,
            MMQwen2_5_Processor.from_pretrained(processor_path, **processor_kwargs),
        )

    def _render(
        self,
        text: str | None,
        image: Image.Image | None,
        side: str,
    ) -> Image.Image:
        if self.renderer is None:
            raise RuntimeError("renderer is not configured")
        policy = (
            self.query_rendering_policy
            if side == "query"
            else self.document_rendering_policy
        )
        if policy is None:
            return self.renderer.render(text, image, side)
        return self.renderer.render(text, image, side, policy=policy)

    def process_images(self, images: List[Image.Image], **kwargs):
        if self.renderer is None:
            return self.processor.process_images(images=images)
        substrates = [
            self._render(None, image, "candidate")
            for image in images
        ]
        return self.processor.process_mm_documents(
            docs=[None] * len(substrates),
            doc_images=substrates,
            max_length=self.doc_max_length,
        )

    def process_queries(self, queries: List[str], **kwargs):
        if self.renderer is None:
            return self.processor.process_queries(queries=queries)
        substrates = [
            self._render(query, None, "query")
            for query in queries
        ]
        return self.processor.process_mm_queries(
            queries=[None] * len(substrates),
            query_images=substrates,
            max_length=self.max_length,
            suffix="",
        )

    def _move_batch_to_device(self, batch):
        if hasattr(batch, "to"):
            return batch.to(self.device)
        return {key: value.to(self.device) if hasattr(value, "to") else value for key, value in batch.items()}

    @staticmethod
    def _row_value(row: dict[str, Any], column_name: str) -> Any | None:
        value = row.get(column_name)
        return None if value == "" else value

    @staticmethod
    def _row_image(row: dict[str, Any], column_name: str, image_root: str | None) -> Any | None:
        return resolve_image(row.get(column_name), image_root)

    @staticmethod
    def _as_modality_list(tgt_modalities: Optional[list[str] | str]) -> list[str]:
        if tgt_modalities is None:
            return ["text", "image"]
        if isinstance(tgt_modalities, str):
            return [modality.strip() for modality in tgt_modalities.split(",") if modality.strip()]
        return tgt_modalities

    def _collate_mm_queries(self, batch, text_column_name: str, img_column_name: str, image_root: Optional[str] = None):
        texts = []
        images = []
        for row in batch:
            text = self._row_value(row, text_column_name)
            image = self._row_image(row, img_column_name, image_root)
            if self.renderer is not None:
                image = self._render(text, image, "query")
                text = None
            texts.append(text)
            images.append(image)

        return self.processor.process_mm_queries(
            queries=texts,
            query_images=images,
            max_length=self.max_length,
            suffix="" if self.renderer is not None else None,
        )

    def _collate_mm_passages(
        self,
        batch,
        text_column_name: str,
        img_column_name: str,
        tgt_modalities: Optional[list[str] | str] = None,
        image_root: Optional[str] = None,
    ):
        modalities = self._as_modality_list(tgt_modalities)
        texts = []
        images = []
        for row in batch:
            text = self._row_value(row, text_column_name) if "text" in modalities else None
            image = self._row_image(row, img_column_name, image_root) if "image" in modalities else None
            if self.renderer is not None:
                image = self._render(text, image, "candidate")
                text = None
            texts.append(text)
            images.append(image)

        return self.processor.process_mm_documents(
            docs=texts, doc_images=images, max_length=self.doc_max_length
        )

    def _embed(self, dataset, collate_fn, batch_size: int, desc: str, is_query: Optional[bool]) -> List[torch.Tensor]:
        """Runs the model over `dataset` and returns one embedding tensor per row.

        `is_query` selects the query/document meta tokens. Leave it None only for inputs the
        model can classify on its own (it falls back to "has visual inputs => document").
        """
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=self.num_workers,
        )
        model_kwargs = {} if is_query is None else {"is_query": is_query}

        embeddings: List[torch.Tensor] = []
        with torch.inference_mode():
            for batch in tqdm(dataloader, desc=desc, leave=False):
                batch = self._move_batch_to_device(batch)
                batch_embeddings = self.model(**model_kwargs, **batch).detach().cpu()
                embeddings.extend(list(torch.unbind(batch_embeddings)))
        return embeddings

    def forward_mm_queries(
        self,
        ds_queries,
        text_column_name: str,
        img_column_name: str,
        batch_size: int,
        image_root: Optional[str] = None,
        **kwargs,
    ) -> List[torch.Tensor]:
        return self._embed(
            dataset=ds_queries,
            collate_fn=lambda batch: self._collate_mm_queries(batch, text_column_name, img_column_name, image_root),
            batch_size=batch_size,
            desc="Forward pass MMEB queries...",
            is_query=True,
        )

    def forward_mm_passages(
        self,
        ds_passages,
        text_column_name: str,
        img_column_name: str,
        batch_size: int,
        tgt_modalities: Optional[list[str] | str] = None,
        image_root: Optional[str] = None,
        **kwargs,
    ) -> List[torch.Tensor]:
        return self._embed(
            dataset=ds_passages,
            collate_fn=lambda batch: self._collate_mm_passages(
                batch, text_column_name, img_column_name, tgt_modalities, image_root
            ),
            batch_size=batch_size,
            desc="Forward pass MMEB passages...",
            is_query=False,
        )

    def forward_queries(
        self,
        queries: Optional[List[str]] = None,
        batch_size: int = 32,
        ds_queries=None,
        column_name: Optional[str] = None,
        **kwargs,
    ) -> List[torch.Tensor]:
        if ds_queries is not None:
            if column_name is None:
                raise ValueError("`column_name` must be provided with `ds_queries`")
            dataset = ds_queries
            collate_fn = lambda batch: self.process_queries(
                [row[column_name] for row in batch]
            )
        else:
            if queries is None:
                raise ValueError("`queries` or `ds_queries` must be provided")
            dataset = ListDataset[str](queries)
            collate_fn = self.process_queries
        return self._embed(
            dataset=dataset,
            collate_fn=collate_fn,
            batch_size=batch_size,
            desc="Forward pass queries...",
            is_query=True,
        )

    def forward_passages(
        self,
        passages: Optional[List[Image.Image]] = None,
        batch_size: int = 32,
        ds_passages=None,
        column_name: Optional[str] = None,
        **kwargs,
    ) -> List[torch.Tensor]:
        if ds_passages is not None:
            if column_name is None:
                raise ValueError("`column_name` must be provided with `ds_passages`")
            dataset = ds_passages
            collate_fn = lambda batch: self.process_images(
                [row[column_name] for row in batch]
            )
        else:
            if passages is None:
                raise ValueError("`passages` or `ds_passages` must be provided")
            dataset = ListDataset[Image.Image](passages)
            collate_fn = self.process_images
        return self._embed(
            dataset=dataset,
            collate_fn=collate_fn,
            batch_size=batch_size,
            desc="Forward pass passages...",
            is_query=False,
        )

    def get_scores(
        self,
        query_embeddings: Union[torch.Tensor, List[torch.Tensor]],
        passage_embeddings: Union[torch.Tensor, List[torch.Tensor]],
        batch_size: Optional[int] = 128,
    ) -> torch.Tensor:
        if batch_size is None:
            raise ValueError("`batch_size` must be provided for RenderQwen2_5Retriever scoring")
        return self.processor.score_multi_vector(
            query_embeddings,
            passage_embeddings,
            batch_size=batch_size,
            device=self.device,
        )
