from typing import ClassVar

import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.models.qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLModel

from ...render.anchor_layout import apply_anchor_layout
from ...render.layer_fusion import MLPLayerFusion, ScalarLayerMix


def resolve_fused_hidden_state_indices(
    num_hidden_layers: int,
    fused_hidden_layers: list[int] | tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """
    Map `fused_hidden_layers` to indices into the backbone's `hidden_states`.

    `hidden_states` holds `num_hidden_layers + 1` entries: index 0 is the embedding output, index i
    the raw output of decoder layer i, and the last entry the final-normed output. That final entry
    is always selected and always last, since the fusion heads treat the last state as the residual
    base. `fused_hidden_layers` lists the additional entries (negative indices allowed); `None` or
    an empty list selects only the final entry, which disables fusion.
    """
    num_states = num_hidden_layers + 1
    if fused_hidden_layers is None:
        return (num_hidden_layers,)
    if not isinstance(fused_hidden_layers, (list, tuple)):
        raise TypeError("fused_hidden_layers must be a list of hidden_states indices")

    extra_indices = []
    for index in fused_hidden_layers:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"fused_hidden_layers entries must be integers, got {index!r}")
        resolved = index + num_states if index < 0 else index
        if not 0 <= resolved < num_hidden_layers:
            raise ValueError(
                f"fused_hidden_layers entry {index} is out of range: the final hidden state "
                f"({num_hidden_layers} or -1) is always fused, so entries must lie in "
                f"0..{num_hidden_layers - 1} or {-num_states}..-2"
            )
        extra_indices.append(resolved)
    if len(set(extra_indices)) != len(extra_indices):
        raise ValueError(f"fused_hidden_layers selects the same hidden state twice: {list(fused_hidden_layers)}")
    return (*sorted(extra_indices), num_hidden_layers)


class RenderQwen2_5(Qwen2_5_VLModel):  # noqa: N801
    """
    Qwen2.5-VL multimodal retriever with query and document anchor tokens.

    Query and document forwards place role-specific learnable anchors according to
    the configured layout and return only their projected embeddings.
    """

    main_input_name: ClassVar[str] = "doc_input_ids"

    _checkpoint_conversion_mapping = {
        r"^base_model\.model\.custom_text_proj": "custom_text_proj",
        r"^base_model\.model\.query_meta_tokens$": "query_meta_tokens.weight",
        r"^base_model\.model\.doc_meta_tokens$": "doc_meta_tokens.weight",
        r"^base_model\.model\.layer_fusion": "layer_fusion",
        r"^base_model\.model\.query_meta_tokens": "query_meta_tokens",
        r"^base_model\.model\.doc_meta_tokens": "doc_meta_tokens",
        r"^model\.layers": "language_model.layers",
    }

    def __init__(
        self,
        config: Qwen2_5_VLConfig,
        num_query_meta_tokens: int = 16,
        num_doc_meta_tokens: int = 64,
        query_anchor_layout: str = "append",
        doc_anchor_layout: str = "append",
        anchor_tokens_per_group: int = 1,
        fused_hidden_layers: list[int] | None = None,
        layer_fusion_init: str = "last_dominant",
        layer_fusion_init_alpha: float = 1.0,
        hidden_fusion_type: str = "scalar_mix",
        hidden_fusion_mlp_ratio: float = 1.0,
        dim: int = 128,
    ):
        if dim != -1 and dim <= 0:
            raise ValueError("dim must be strictly positive, or -1 to disable custom_text_proj")
        if num_query_meta_tokens <= 0:
            raise ValueError("num_query_meta_tokens must be strictly positive")
        if num_doc_meta_tokens <= 0:
            raise ValueError("num_doc_meta_tokens must be strictly positive")
        role_layouts = (
            ("query_anchor_layout", query_anchor_layout),
            ("doc_anchor_layout", doc_anchor_layout),
        )
        for name, layout in role_layouts:
            if layout not in {"append", "interleave"}:
                raise ValueError(f"{name} must be either 'append' or 'interleave'")
        if anchor_tokens_per_group <= 0:
            raise ValueError("anchor_tokens_per_group must be strictly positive")
        if query_anchor_layout == "interleave" and num_query_meta_tokens % anchor_tokens_per_group:
            raise ValueError("query anchor count must be divisible by anchor_tokens_per_group")
        if doc_anchor_layout == "interleave" and num_doc_meta_tokens % anchor_tokens_per_group:
            raise ValueError(
                "document anchor count must be divisible by anchor_tokens_per_group"
            )
        if hidden_fusion_type not in {"scalar_mix", "mlp"}:
            raise ValueError("hidden_fusion_type must be either 'scalar_mix' or 'mlp'")
        if hidden_fusion_mlp_ratio <= 0:
            raise ValueError("hidden_fusion_mlp_ratio must be strictly positive")

        super().__init__(config=config)
        hidden_size = getattr(self.config, "hidden_size", None)
        if hidden_size is None and hasattr(self.config, "text_config"):
            hidden_size = getattr(self.config.text_config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError(f"Unable to determine text hidden size for {type(self.config).__name__}.")
        num_hidden_layers = getattr(self.config, "num_hidden_layers", None)
        if num_hidden_layers is None and hasattr(self.config, "text_config"):
            num_hidden_layers = getattr(self.config.text_config, "num_hidden_layers", None)
        if num_hidden_layers is None:
            raise ValueError(f"Unable to determine text backbone depth for {type(self.config).__name__}.")
        fused_hidden_state_indices = resolve_fused_hidden_state_indices(
            int(num_hidden_layers), fused_hidden_layers
        )

        # -1 rather than None disables the projection: the training and eval entry points drop
        # None-valued model kwargs, which would silently restore the default.
        if dim == -1:
            self.dim = hidden_size
            self.custom_text_proj = None
        else:
            self.dim = dim
            self.custom_text_proj = nn.Linear(hidden_size, dim)
        self.query_meta_tokens = nn.Embedding(num_query_meta_tokens, hidden_size)
        self.doc_meta_tokens = nn.Embedding(num_doc_meta_tokens, hidden_size)

        if len(fused_hidden_state_indices) > 1:
            if hidden_fusion_type == "mlp":
                self.layer_fusion = MLPLayerFusion(
                    num_layers=len(fused_hidden_state_indices),
                    hidden_size=hidden_size,
                    mlp_ratio=hidden_fusion_mlp_ratio,
                )
            elif hidden_fusion_type == "scalar_mix":
                self.layer_fusion = ScalarLayerMix(
                    len(fused_hidden_state_indices),
                    init=layer_fusion_init,
                    init_alpha=layer_fusion_init_alpha,
                )
            else:
                raise ValueError(f"Unsupported hidden_fusion_type: {hidden_fusion_type}")
        else:
            self.layer_fusion = None
        self.num_query_meta_tokens = num_query_meta_tokens
        self.num_doc_meta_tokens = num_doc_meta_tokens
        self.query_anchor_layout = query_anchor_layout
        self.doc_anchor_layout = doc_anchor_layout
        self.anchor_tokens_per_group = anchor_tokens_per_group
        self.fused_hidden_state_indices = fused_hidden_state_indices
        self.layer_fusion_init = layer_fusion_init
        self.layer_fusion_init_alpha = float(layer_fusion_init_alpha)
        self.hidden_fusion_type = hidden_fusion_type
        self.hidden_fusion_mlp_ratio = float(hidden_fusion_mlp_ratio)
        self.padding_side = "left"
        self.post_init()
        if isinstance(self.layer_fusion, ScalarLayerMix):
            self.layer_fusion.reset_parameters()

    def _init_weights(self, module):
        if isinstance(module, (ScalarLayerMix, MLPLayerFusion)):
            module.reset_parameters()
            return
        return super()._init_weights(module)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        key_mapping = kwargs.pop("key_mapping", None)
        if key_mapping is None:
            key_mapping = dict(getattr(super(), "_checkpoint_conversion_mapping", {}))
            key_mapping.update(cls._checkpoint_conversion_mapping)
        return super().from_pretrained(*args, **kwargs, key_mapping=key_mapping)

    def _unpad_image_pixel_values(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 3:
            return pixel_values
        offsets = image_grid_thw[:, 1] * image_grid_thw[:, 2]
        # Selecting with a mask keeps the row-major order of the per-row slices it
        # replaces, without reading `offsets` back to the host once per row.
        patch_positions = torch.arange(pixel_values.size(1), device=pixel_values.device)
        return pixel_values[patch_positions.unsqueeze(0) < offsets.unsqueeze(1)]

    def _meta_token_id(self) -> int:
        token_id = self.config.text_config.eos_token_id
        if token_id is None:
            token_id = self.config.text_config.pad_token_id
        if token_id is None:
            token_id = 0
        return int(token_id)

    def _gather_anchor_hidden_states(
        self, hidden_states: torch.Tensor, anchor_positions: torch.Tensor
    ) -> torch.Tensor:
        batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch_indices[:, None], anchor_positions]

    def _select_meta_hidden_states(
        self,
        last_hidden_state: torch.Tensor,
        all_hidden_states: tuple[torch.Tensor, ...] | None,
        anchor_positions: torch.Tensor,
    ) -> torch.Tensor:
        if self.layer_fusion is None:
            return self._gather_anchor_hidden_states(last_hidden_state, anchor_positions)

        if all_hidden_states is None:
            raise ValueError("Layer fusion requires language_model output_hidden_states")

        meta_hidden_states = [
            self._gather_anchor_hidden_states(all_hidden_states[index], anchor_positions)
            for index in self.fused_hidden_state_indices
        ]
        return self.layer_fusion(meta_hidden_states)

    def _project_embeddings(self, hidden_states: torch.Tensor) -> torch.Tensor:
        proj = hidden_states if self.custom_text_proj is None else self.custom_text_proj(hidden_states)
        return proj / proj.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(proj.dtype).eps)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        if args:
            raise ValueError("RenderQwen2_5 forwards must use keyword arguments")

        input_ids = kwargs.pop("input_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        position_ids = kwargs.pop("position_ids", None)
        past_key_values: Cache | None = kwargs.pop("past_key_values", None)
        inputs_embeds = kwargs.pop("inputs_embeds", None)
        kwargs.pop("use_cache", None)
        output_attentions = kwargs.pop("output_attentions", None)
        output_hidden_states = kwargs.pop("output_hidden_states", None)
        kwargs.pop("return_dict", True)
        pixel_values = kwargs.pop("pixel_values", None)
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        mm_token_type_ids = kwargs.pop("mm_token_type_ids", None)
        cache_position = kwargs.pop("cache_position", None)
        second_per_grid_ts = kwargs.pop("second_per_grid_ts", None)
        is_query = kwargs.pop("is_query", None)
        if isinstance(is_query, torch.Tensor):
            is_query = bool(is_query.item())

        if past_key_values is None:
            self.rope_deltas = None

        has_visual_inputs = pixel_values is not None or pixel_values_videos is not None
        is_document = has_visual_inputs if is_query is None else not bool(is_query)
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            pixel_values = self._unpad_image_pixel_values(pixel_values, image_grid_thw)
            image_embeds = self.get_image_features(pixel_values, image_grid_thw, return_dict=True).pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True).pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        anchor_tokens = self.doc_meta_tokens if is_document else self.query_meta_tokens
        anchor_ids = torch.arange(anchor_tokens.num_embeddings, device=inputs_embeds.device)
        anchor_embeds = anchor_tokens(anchor_ids)

        anchor_layout = self.doc_anchor_layout if is_document else self.query_anchor_layout
        if anchor_layout == "interleave" and position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        visual_token_id = None
        if anchor_layout == "interleave":
            if pixel_values is not None and pixel_values_videos is not None:
                raise ValueError("interleave anchor layout supports one visual modality per forward")
            if pixel_values is not None:
                visual_token_id = self.config.image_token_id
            elif pixel_values_videos is not None:
                visual_token_id = self.config.video_token_id

        layout = apply_anchor_layout(
            layout=anchor_layout,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            anchor_embeds=anchor_embeds,
            replacement_token_id=self._meta_token_id(),
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=position_ids,
            visual_token_id=visual_token_id,
            anchor_tokens_per_group=self.anchor_tokens_per_group,
        )
        input_ids = layout.input_ids
        inputs_embeds = layout.inputs_embeds
        attention_mask = layout.attention_mask
        mm_token_type_ids = layout.mm_token_type_ids
        position_ids = layout.position_ids

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states or self.layer_fusion is not None,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = self._select_meta_hidden_states(
            last_hidden_state=outputs.last_hidden_state,
            all_hidden_states=outputs.hidden_states,
            anchor_positions=layout.anchor_positions,
        )
        return self._project_embeddings(hidden_states)

    @property
    def patch_size(self) -> int:
        return self.visual.config.patch_size

    @property
    def spatial_merge_size(self) -> int:
        return self.visual.config.spatial_merge_size
