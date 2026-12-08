from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AnchorLayoutOutput:
    input_ids: torch.Tensor | None
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor | None
    mm_token_type_ids: torch.Tensor | None
    position_ids: torch.Tensor | None
    visual_pos_mask: torch.Tensor | None
    anchor_positions: torch.Tensor


def append_anchor_tokens(
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor,
    anchor_embeds: torch.Tensor,
    replacement_token_id: int,
    attention_mask: torch.Tensor | None = None,
    mm_token_type_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    visual_pos_mask: torch.Tensor | None = None,
) -> AnchorLayoutOutput:
    batch_size, seq_len, _ = inputs_embeds.shape
    num_anchors = anchor_embeds.size(0)
    expanded_anchors = anchor_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    expanded_anchors = expanded_anchors.unsqueeze(0).expand(batch_size, -1, -1)
    new_inputs_embeds = torch.cat([inputs_embeds, expanded_anchors], dim=1)

    new_input_ids = input_ids
    if input_ids is not None:
        anchor_ids = torch.full(
            (batch_size, num_anchors),
            replacement_token_id,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        new_input_ids = torch.cat([input_ids, anchor_ids], dim=1)

    new_attention_mask = attention_mask
    if attention_mask is not None:
        anchor_mask = torch.ones(
            batch_size,
            num_anchors,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        new_attention_mask = torch.cat([attention_mask, anchor_mask], dim=1)

    new_mm_token_type_ids = mm_token_type_ids
    if mm_token_type_ids is not None:
        anchor_types = torch.zeros(
            batch_size,
            num_anchors,
            dtype=mm_token_type_ids.dtype,
            device=mm_token_type_ids.device,
        )
        new_mm_token_type_ids = torch.cat([mm_token_type_ids, anchor_types], dim=1)

    new_position_ids = position_ids
    if position_ids is not None:
        offsets = torch.arange(1, num_anchors + 1, dtype=position_ids.dtype, device=position_ids.device)
        anchor_position_ids = position_ids[:, :, -1:] + offsets.view(1, 1, -1)
        new_position_ids = torch.cat([position_ids, anchor_position_ids], dim=2)

    new_visual_pos_mask = visual_pos_mask
    if visual_pos_mask is not None:
        anchor_visual_mask = torch.zeros(
            batch_size,
            num_anchors,
            dtype=visual_pos_mask.dtype,
            device=visual_pos_mask.device,
        )
        new_visual_pos_mask = torch.cat([visual_pos_mask, anchor_visual_mask], dim=1)

    anchor_positions = torch.arange(seq_len, seq_len + num_anchors, device=inputs_embeds.device)
    anchor_positions = anchor_positions.unsqueeze(0).expand(batch_size, -1)
    return AnchorLayoutOutput(
        input_ids=new_input_ids,
        inputs_embeds=new_inputs_embeds,
        attention_mask=new_attention_mask,
        mm_token_type_ids=new_mm_token_type_ids,
        position_ids=new_position_ids,
        visual_pos_mask=new_visual_pos_mask,
        anchor_positions=anchor_positions,
    )


def interleave_anchor_tokens(
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor,
    anchor_embeds: torch.Tensor,
    replacement_token_id: int,
    visual_token_id: int | None,
    anchor_tokens_per_group: int,
    attention_mask: torch.Tensor | None = None,
    mm_token_type_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    visual_pos_mask: torch.Tensor | None = None,
) -> AnchorLayoutOutput:
    if input_ids is None:
        raise ValueError("interleave anchor layout requires input_ids")
    if visual_token_id is None:
        raise ValueError("interleave anchor layout requires a visual token id")
    if anchor_tokens_per_group <= 0:
        raise ValueError("anchor_tokens_per_group must be strictly positive")

    num_anchors = anchor_embeds.size(0)
    if num_anchors % anchor_tokens_per_group != 0:
        raise ValueError("the number of anchor tokens must be divisible by anchor_tokens_per_group")

    batch_size, seq_len = input_ids.shape
    num_groups = num_anchors // anchor_tokens_per_group
    device = input_ids.device
    positions = torch.arange(seq_len, device=device)
    is_visual = input_ids == visual_token_id
    counts = is_visual.sum(dim=1)
    start = torch.where(is_visual, positions, seq_len).amin(dim=1)
    end = torch.where(is_visual, positions, -1).amax(dim=1) + 1
    has_visual_span = counts > 0
    contiguous = counts == end - start

    if not bool(has_visual_span.all()):
        raise ValueError("interleave anchor layout expects one visual token span per sample")
    if not bool(contiguous.all()):
        raise ValueError("interleave anchor layout supports one contiguous visual token span per sample")
    if not bool((counts >= num_groups).all()):
        raise ValueError("visual token spans must contain at least one token per anchor group")

    span_len = end - start
    start_col = start.unsqueeze(1)
    end_col = end.unsqueeze(1)
    span_len_col = span_len.unsqueeze(1)
    row_positions = positions.unsqueeze(0)
    offset_in_span = row_positions - start_col
    group_of_position = (
        torch.div(
            (offset_in_span + 1) * num_groups + span_len_col - 1,
            span_len_col,
            rounding_mode="floor",
        )
        - 1
    )
    group_of_position = group_of_position.clamp(min=0, max=num_groups - 1)
    anchors_before_position = group_of_position * anchor_tokens_per_group
    shift = torch.where(
        row_positions < start_col,
        torch.zeros_like(anchors_before_position),
        torch.where(
            row_positions >= end_col,
            torch.full_like(anchors_before_position, num_anchors),
            anchors_before_position,
        ),
    )

    src_index = input_ids.new_zeros((batch_size, seq_len + num_anchors), dtype=torch.long)
    src_index.scatter_(1, row_positions + shift, row_positions.expand(batch_size, -1))
    anchor_ids = torch.arange(num_anchors, device=device).unsqueeze(0).expand(batch_size, -1)
    group_of_anchor = torch.div(anchor_ids, anchor_tokens_per_group, rounding_mode="floor")
    group_end = start_col + torch.div(
        (group_of_anchor + 1) * span_len_col,
        num_groups,
        rounding_mode="floor",
    )
    anchor_positions = group_end + anchor_ids

    hidden_size = inputs_embeds.size(-1)
    expanded_anchors = anchor_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    expanded_anchors = expanded_anchors.unsqueeze(0).expand(batch_size, -1, -1)
    new_inputs_embeds = inputs_embeds.gather(
        1, src_index.unsqueeze(-1).expand(-1, -1, hidden_size)
    ).scatter(1, anchor_positions.unsqueeze(-1).expand(-1, -1, hidden_size), expanded_anchors)
    new_input_ids = input_ids.gather(1, src_index).scatter(
        1,
        anchor_positions,
        torch.full_like(anchor_positions, replacement_token_id, dtype=input_ids.dtype),
    )

    new_attention_mask = None
    if attention_mask is not None:
        new_attention_mask = attention_mask.gather(1, src_index).scatter(
            1, anchor_positions, torch.ones_like(anchor_positions, dtype=attention_mask.dtype)
        )

    new_mm_token_type_ids = None
    if mm_token_type_ids is not None:
        new_mm_token_type_ids = mm_token_type_ids.gather(1, src_index).scatter(
            1, anchor_positions, torch.zeros_like(anchor_positions, dtype=mm_token_type_ids.dtype)
        )

    new_visual_pos_mask = None
    if visual_pos_mask is not None:
        new_visual_pos_mask = visual_pos_mask.gather(1, src_index).scatter(
            1, anchor_positions, torch.zeros_like(anchor_positions, dtype=visual_pos_mask.dtype)
        )

    new_position_ids = None
    if position_ids is not None:
        num_axes = position_ids.size(0)
        in_span = (row_positions >= start_col) & (row_positions < end_col)
        # Anchors take the text convention of one value shared by every mrope axis, past the
        # visual extent: mrope's temporal axis owns the high-frequency bands, and a visual
        # token's grid coordinates hold it constant, so anchors given those would share it.
        visual_max = position_ids.masked_fill(~in_span.unsqueeze(0), -1).amax(dim=0).amax(dim=1, keepdim=True)
        anchor_position_ids = (visual_max + 1 + anchor_ids).unsqueeze(0).expand(num_axes, -1, -1)
        shifted = position_ids.gather(2, src_index.unsqueeze(0).expand(num_axes, -1, -1))
        shifted = shifted + (src_index >= end_col).to(position_ids.dtype).unsqueeze(0) * num_anchors
        new_position_ids = shifted.scatter(
            2, anchor_positions.unsqueeze(0).expand(num_axes, -1, -1), anchor_position_ids
        )

    return AnchorLayoutOutput(
        input_ids=new_input_ids,
        inputs_embeds=new_inputs_embeds,
        attention_mask=new_attention_mask,
        mm_token_type_ids=new_mm_token_type_ids,
        position_ids=new_position_ids,
        visual_pos_mask=new_visual_pos_mask,
        anchor_positions=anchor_positions,
    )


def apply_anchor_layout(
    *,
    layout: str,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor,
    anchor_embeds: torch.Tensor,
    replacement_token_id: int,
    attention_mask: torch.Tensor | None = None,
    mm_token_type_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    visual_pos_mask: torch.Tensor | None = None,
    visual_token_id: int | None = None,
    anchor_tokens_per_group: int = 1,
) -> AnchorLayoutOutput:
    common = {
        "input_ids": input_ids,
        "inputs_embeds": inputs_embeds,
        "anchor_embeds": anchor_embeds,
        "replacement_token_id": replacement_token_id,
        "attention_mask": attention_mask,
        "mm_token_type_ids": mm_token_type_ids,
        "position_ids": position_ids,
        "visual_pos_mask": visual_pos_mask,
    }
    if layout == "append":
        return append_anchor_tokens(**common)
    if layout == "interleave":
        return interleave_anchor_tokens(
            **common,
            visual_token_id=visual_token_id,
            anchor_tokens_per_group=anchor_tokens_per_group,
        )
    raise ValueError("anchor_layout must be either 'append' or 'interleave'")

