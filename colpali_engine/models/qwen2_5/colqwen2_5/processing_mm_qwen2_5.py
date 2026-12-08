from typing import Any, ClassVar, List, Optional, Union

from PIL import Image
from transformers import BatchEncoding, BatchFeature

from colpali_engine.models.qwen2_5.colqwen2_5.processing_colqwen2_5 import ColQwen2_5_Processor


class MMQwen2_5_Processor(ColQwen2_5_Processor):  # noqa: N801
    """
    ColQwen2.5 processor extended with the query/document formatting used by
    MultimodalRetrieverCollator: mixed text/image queries and documents (MMEB-style),
    as opposed to ColQwen2_5_Processor's image-only document encoding.
    """

    mm_query_prefix: ClassVar[str] = "Query: "
    mm_text_prompt: ClassVar[str] = "<|im_start|>user\n{query_prefix}{text}<|im_end|><|endoftext|>"
    # mm_image_prompt: ClassVar[str] = (
    #     "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{query_prefix}Describe the image.<|im_end|><|endoftext|>"
    # )
    mm_image_prompt: ClassVar[str] = (
        "<|im_start|>user\n{query_prefix}Describe the following image:<|vision_start|><|image_pad|><|vision_end|><|im_end|><|endoftext|>"
    )
    mm_interleaved_prompt: ClassVar[str] = (
        "<|im_start|>user\n{query_prefix}{text}<|vision_start|><|image_pad|><|vision_end|><|im_end|><|endoftext|>"
    )

    @classmethod
    def from_pretrained(
        cls,
        *args,
        device_map: Optional[str] = None,
        **kwargs,
    ):
        processor_max_length = kwargs.pop("processor_max_length", None)
        max_num_visual_tokens = kwargs.get("max_num_visual_tokens")
        if processor_max_length is not None and max_num_visual_tokens is not None:
            # Truncating at processor_max_length must not cut into the visual tokens, or the
            # image grid no longer matches the token sequence and the model forward fails with
            # an opaque size mismatch.
            if processor_max_length < max_num_visual_tokens:
                raise ValueError(
                    f"processor_max_length ({processor_max_length}) must be >= max_num_visual_tokens "
                    f"({max_num_visual_tokens}), otherwise visual tokens get truncated."
                )
        instance = super().from_pretrained(
            *args,
            device_map=device_map,
            **kwargs,
        )
        instance.processor_max_length = processor_max_length
        return instance

    def _process_mm_inputs(
        self,
        texts: List[str | None],
        images: List[Image.Image | None],
        max_length: int,
        query_prefix: str,
        suffix: str = "",
    ) -> Union[BatchFeature, BatchEncoding]:
        if len(texts) != len(images):
            raise ValueError(f"texts and images must have the same length. Got {len(texts)} and {len(images)}.")

        batch_texts: list[str] = []
        batch_images: list[Image.Image] = []
        for text, image in zip(texts, images):
            text = text.strip() if isinstance(text, str) else None
            if text == "":
                text = None
            if image is not None:
                image = image.convert("RGB")

            if text is not None and image is not None:
                batch_texts.append(self.mm_interleaved_prompt.format(query_prefix=query_prefix, text=text) + suffix)
                batch_images.append(image)
            elif text is not None:
                batch_texts.append(self.mm_text_prompt.format(query_prefix=query_prefix, text=text) + suffix)
            elif image is not None:
                batch_texts.append(self.mm_image_prompt.format(query_prefix=query_prefix) + suffix)
                batch_images.append(image)
            else:
                raise ValueError("Either text or image must be provided for each multimodal item")

        processor_kwargs: dict[str, Any] = {
            "text": batch_texts,
            "images": batch_images or None,
            "padding": "longest",
            "return_tensors": "pt",
            "pad_to_multiple_of": 32,
        }
        processor_max_length = getattr(self, "processor_max_length", None)
        if processor_max_length is not None:
            processor_kwargs.update(max_length=processor_max_length, truncation=True)
        elif max_length is not None:
            processor_kwargs.update(max_length=max_length, truncation=True)
        return self._pad_multimodal_pixel_values(self(**processor_kwargs))

    def process_mm_queries(
        self,
        queries: List[str | None],
        query_images: List[Image.Image | None],
        max_length: int = 2048,
        suffix: Optional[str] = None,
    ) -> Union[BatchFeature, BatchEncoding]:
        if suffix is None:
            suffix = self.query_augmentation_token * 10
        return self._process_mm_inputs(
            texts=queries,
            images=query_images,
            max_length=max_length,
            query_prefix=self.mm_query_prefix,
            suffix=suffix,
        )

    def process_mm_documents(
        self,
        docs: List[str | None],
        doc_images: List[Image.Image | None],
        max_length: int = 2048,
    ) -> Union[BatchFeature, BatchEncoding]:
        return self._process_mm_inputs(
            texts=docs,
            images=doc_images,
            max_length=max_length,
            query_prefix="",
        )
