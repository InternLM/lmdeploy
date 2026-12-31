# Copyright (c) OpenMMLab. All rights reserved.

from typing import TYPE_CHECKING

import numpy as np
import torch

from lmdeploy.pytorch.model_inputs import ModelInputs

from ..base.model_inputs import MakeDummyMeta, ModelInputsStrategy, make_dummy_inputs

if TYPE_CHECKING:
    from lmdeploy.pytorch.compact_state import SSMStateCursor


def get_model_inputs_next_decoding(inputs: ModelInputs, input_ids: torch.Tensor, max_q_seqlen: int,
                                   model_metas, *, ssm_state_cursor: 'SSMStateCursor | None' = None) -> ModelInputs:
    """Next decoding step."""
    if input_ids.dim() == 1:
        input_ids = input_ids[None, :]
    state_offsets = inputs.state_offsets
    if state_offsets is not None:
        state_offsets = state_offsets.clone()

    # mrope
    mrope_pos_ids = inputs.mrope_pos_ids
    if mrope_pos_ids is not None:
        index = inputs.seq_length.cumsum(0) - 1
        mrope_pos_ids = mrope_pos_ids[:, index] + 1
    ssm_state_meta = inputs.ssm_state_meta
    if ssm_state_meta is not None:
        consumed = (inputs.seq_length > 0).long()
        if ssm_state_cursor is None:
            raise ValueError('Compact state advancement requires the worker cursor.')
        ssm_state_meta = ssm_state_cursor.advance(ssm_state_meta, inputs.state_offsets, consumed, width=max_q_seqlen)
    return ModelInputs(
        input_ids=input_ids,
        seq_length=torch.full_like(inputs.seq_length, max_q_seqlen),
        history_lengths=inputs.history_lengths + inputs.seq_length,
        block_offsets=inputs.block_offsets,
        is_decoding=True,
        num_ignored_history=inputs.num_ignored_history.clone(),
        max_q_seqlen=max_q_seqlen,
        max_kv_seqlen=inputs.max_kv_seqlen + max_q_seqlen,
        sum_kv_seqlen=inputs.sum_kv_seqlen + inputs.seq_length.numel() * inputs.max_q_seqlen,
        local_adapter_ids=inputs.local_adapter_ids,
        model_metas=model_metas,
        state_offsets=state_offsets,
        mrope_pos_ids=mrope_pos_ids,
        ssm_state_meta=ssm_state_meta,
    )


def merge_model_inputs(inputs: ModelInputs, other: ModelInputs) -> ModelInputs:
    """Merge model inputs."""

    def __try_pad_block_offsets(block_offsets: torch.Tensor, target_size: int):
        """Try pad block offsets to target size."""
        cur_size = block_offsets.size(1)
        if cur_size < target_size:
            pad_size = target_size - cur_size
            pad_tensor = torch.zeros((block_offsets.size(0), pad_size),
                                     dtype=block_offsets.dtype,
                                     device=block_offsets.device)
            block_offsets = torch.cat([block_offsets, pad_tensor], dim=1)
        return block_offsets

    assert inputs.is_decoding and other.is_decoding, 'Only support merge in decoding.'
    input_ids = torch.cat([inputs.input_ids, other.input_ids], dim=-1)
    seq_length = torch.cat([inputs.seq_length, other.seq_length], dim=0)
    history_lengths = torch.cat([inputs.history_lengths, other.history_lengths], dim=0)

    # block offsets
    max_blocks = max(inputs.block_offsets.size(1), other.block_offsets.size(1))
    block_offsets0 = __try_pad_block_offsets(inputs.block_offsets, max_blocks)
    block_offsets1 = __try_pad_block_offsets(other.block_offsets, max_blocks)
    block_offsets = torch.cat([block_offsets0, block_offsets1], dim=0)
    num_ignored_history = torch.cat([inputs.num_ignored_history, other.num_ignored_history], dim=0)

    # lora adapter ids
    local_adapter_ids = inputs.local_adapter_ids
    if local_adapter_ids is not None and other.local_adapter_ids is not None:
        local_adapter_ids = torch.cat([local_adapter_ids, other.local_adapter_ids], dim=0)

    # model metas for vl models
    model_metas = None
    if inputs.model_metas is not None and other.model_metas is not None:
        model_metas = inputs.model_metas + other.model_metas

    # ssm
    state_offsets = None
    if inputs.state_offsets is not None:
        state_offsets = torch.cat([inputs.state_offsets, other.state_offsets], dim=0)

    # mrope
    mrope_pos_ids = None
    if inputs.mrope_pos_ids is not None:
        assert other.mrope_pos_ids is not None
        mrope_pos_ids = torch.cat([inputs.mrope_pos_ids, other.mrope_pos_ids], dim=1)

    if (inputs.ssm_state_meta is None) != (other.ssm_state_meta is None):
        raise ValueError('Cannot merge compact and legacy state batches.')
    ssm_state_meta = (inputs.ssm_state_meta.merge(other.ssm_state_meta)
                     if inputs.ssm_state_meta is not None else None)

    return ModelInputs(
        input_ids=input_ids,
        seq_length=seq_length,
        history_lengths=history_lengths,
        block_offsets=block_offsets,
        is_decoding=inputs.is_decoding,
        num_ignored_history=num_ignored_history,
        max_q_seqlen=max(inputs.max_q_seqlen, other.max_q_seqlen),
        max_kv_seqlen=max(inputs.max_kv_seqlen, other.max_kv_seqlen),
        sum_kv_seqlen=inputs.sum_kv_seqlen + other.sum_kv_seqlen,
        local_adapter_ids=local_adapter_ids,
        model_metas=model_metas,
        state_offsets=state_offsets,
        ssm_state_meta=ssm_state_meta,
        mrope_pos_ids=mrope_pos_ids,
    )


class ARModelInputsStrategy(ModelInputsStrategy):

    def make_dummy(self,
                   batch_size: int,
                   is_decoding: bool,
                   device: str = 'cpu',
                   dummy_block_id: int = 0,
                   vocab_size: int = 1,
                   max_q_seqlen: int = 1,
                   meta: MakeDummyMeta | None = None) -> ModelInputs:
        """Create dummy model inputs."""
        return make_dummy_inputs(batch_size,
                                 max_q_seqlen=max_q_seqlen,
                                 is_decoding=is_decoding,
                                 device=device,
                                 dummy_block_id=dummy_block_id,
                                 vocab_size=vocab_size,
                                 meta=meta)


def index_select_model_inputs(inputs: ModelInputs,
                              indices: torch.Tensor,
                              indice_cpu: np.ndarray = None,
                              block_offsets: torch.Tensor = None,
                              max_q_seqlen: int | None = None,
                              max_kv_seqlen: int | None = None,
                              sum_kv_seqlen: int | None = None,
                              num_ignored_history: torch.Tensor | None = None):
    """Index select model inputs by indices."""
    assert inputs.is_decoding, 'Only support index_select in decoding.'

    if len(indices) == len(inputs.seq_length):
        # we will not change the order of indices
        # so same length means no change
        indices = Ellipsis

    # required inputs
    input_ids = inputs.input_ids[..., indices]
    seq_length = inputs.seq_length[indices]
    history_lengths = inputs.history_lengths[indices]
    if block_offsets is None:
        block_offsets = inputs.block_offsets[indices]
    if num_ignored_history is None:
        num_ignored_history = inputs.num_ignored_history[indices]
    max_q_seqlen = max_q_seqlen or inputs.max_q_seqlen
    max_kv_seqlen = max_kv_seqlen or inputs.max_kv_seqlen
    sum_kv_seqlen = sum_kv_seqlen or inputs.sum_kv_seqlen

    # lora adapter ids
    local_adapter_ids = inputs.local_adapter_ids
    if local_adapter_ids is not None:
        local_adapter_ids = local_adapter_ids[indices]

    # model metas for vl models
    model_metas = inputs.model_metas
    if model_metas is not None and indice_cpu is not None:
        model_metas = [model_metas[i] for i in indice_cpu]

    # for ssm
    state_offsets = inputs.state_offsets
    if state_offsets is not None:
        state_offsets = state_offsets[indices]

    # spec decoding
    target_hidden_states = inputs.target_hidden_states
    if target_hidden_states is not None:
        target_hidden_states = target_hidden_states[indices]
    target_position_ids = inputs.target_position_ids
    if target_position_ids is not None:
        target_position_ids = target_position_ids[indices]

    # mrope
    mrope_pos_ids = inputs.mrope_pos_ids
    if mrope_pos_ids is not None:
        mrope_pos_ids = mrope_pos_ids[:, indices]

    # return new inputs
    return ModelInputs(
        input_ids=input_ids,
        seq_length=seq_length,
        history_lengths=history_lengths,
        block_offsets=block_offsets,
        is_decoding=inputs.is_decoding,
        num_ignored_history=num_ignored_history,
        max_q_seqlen=max_q_seqlen,
        max_kv_seqlen=max_kv_seqlen,
        sum_kv_seqlen=sum_kv_seqlen,
        local_adapter_ids=local_adapter_ids,
        model_metas=model_metas,
        state_offsets=state_offsets,
        ssm_state_meta=(inputs.ssm_state_meta.index_select(indices) if inputs.ssm_state_meta is not None else None),
        target_hidden_states=target_hidden_states,
        target_position_ids=target_position_ids,
        mrope_pos_ids=mrope_pos_ids,
    )


def pack_mixed_model_inputs(decode: ModelInputs, prefill: ModelInputs) -> ModelInputs:
    """Join worker-resident verification rows and fresh prompt chunks for one
    target forward."""
    k = decode.seq_length.numel()
    m = prefill.seq_length.numel()
    layout = prefill.prefill_layout
    if not k or not m or prefill.num_decode_seqs != k or len(layout.lengths) != m:
        raise ValueError('Mixed row counts disagree with the decode delta or prompt layout.')
    tokens = decode.input_ids.numel()
    device = decode.input_ids.device
    width = max(decode.block_offsets.size(1), prefill.block_offsets.size(1))

    def padded(table):
        return torch.nn.functional.pad(table, (0, width - table.size(1))) if table.size(1) < width else table

    def cat(name):
        left, right = getattr(decode, name), getattr(prefill, name)
        if left is None and right is None:
            return None
        if left is None or right is None:
            raise ValueError(f'Inconsistent mixed field {name}')
        return torch.cat((left, right))

    # Per-request device fields use full batch coordinates. Host prompt
    # geometry remains suffix-relative, including ragged verifier batches.
    def prepend(value):
        if value is None:
            return None
        return torch.cat((value.new_zeros((k, *value.shape[1:])), value))

    # Host offsets are known before H2D. Slice the device ends without
    # boolean indexing (nonzero) or a synchronous host-to-device index copy.
    projection = torch.arange(tokens, device=device)
    if layout.final_rows:
        ends = prefill.seq_length.cumsum(0) + tokens - 1
        projection = torch.cat([projection] + [ends[i:i + 1] for i in layout.final_rows])
    return ModelInputs(
        input_ids=torch.cat((decode.input_ids, prefill.input_ids), dim=1),
        seq_length=cat('seq_length'), history_lengths=cat('history_lengths'),
        block_offsets=torch.cat((padded(decode.block_offsets), padded(prefill.block_offsets))),
        is_decoding=False, is_mixed_batch=True, num_decode_seqs=k,
        mixed_decode_max_q=decode.max_q_seqlen, may_cross_swa_boundary=decode.may_cross_swa_boundary,
        swa_kv_floor=prepend(prefill.swa_kv_floor), swa_write_floor=prepend(prefill.swa_write_floor),
        swa_decoder_start=prepend(prefill.swa_decoder_start), swa_attach_pos=prepend(prefill.swa_attach_pos),
        swa_hot_restore=prepend(prefill.swa_hot_restore),
        swa_seed_replica=prefill.swa_seed_replica, swa_seed_pos=prepend(prefill.swa_seed_pos),
        swa_q_lengths=prefill.swa_q_lengths, swa_start_pos=prefill.swa_start_pos,
        swa_skip_lengths=prefill.swa_skip_lengths,
        swa_save_offsets=(0,) * k + prefill.swa_save_offsets if prefill.swa_save_offsets else None,
        swa_force_exact=prefill.swa_force_exact, swa_sum_uncompressed_kv=prefill.swa_sum_uncompressed_kv,
        engram_prefix_ids=prepend(prefill.engram_prefix_ids), engram_prefix_len=prepend(prefill.engram_prefix_len),
        engram_prefix_image_mask=prepend(prefill.engram_prefix_image_mask),
        num_ignored_history=cat('num_ignored_history'),
        max_q_seqlen=max(decode.max_q_seqlen, prefill.max_q_seqlen),
        max_kv_seqlen=max(decode.max_kv_seqlen, prefill.max_kv_seqlen),
        sum_kv_seqlen=decode.sum_kv_seqlen + prefill.sum_kv_seqlen,
        local_adapter_ids=cat('local_adapter_ids'), state_offsets=cat('state_offsets'),
        model_metas=(decode.model_metas or [None] * k) + (prefill.model_metas or [None] * m),
        prefill_is_last_chunk=torch.nn.functional.pad(prefill.prefill_is_last_chunk, (k, 0), value=False),
        seq_emits_token_mask=torch.nn.functional.pad(prefill.seq_emits_token_mask, (k, 0), value=True),
        remaining_prompt_tokens=torch.nn.functional.pad(prefill.remaining_prompt_tokens, (k, 0)),
        prefill_next_token_ids=(torch.nn.functional.pad(prefill.prefill_next_token_ids, (k, 0))
                                if prefill.prefill_next_token_ids is not None else None),
        prefill_layout=layout, logits_indices=projection, seq_logit_length=None)


def select_prompt_rows(inputs: ModelInputs, *, decode_rows: int = 0, final: bool = True,
                       skip_safe_tail: int = 0, context_window: int = 0):
    """Return a dense request view and its packed token slices without a GPU
    length read.

    Input can be a suffix-only wire packet (decode_rows=0) or an assembled forward. Preserve the entire packed verifier
    prefix when selecting emitters.
    """
    layout = inputs.prefill_layout
    start = inputs.input_ids.numel() - sum(layout.lengths)
    rows = list(range(decode_rows)) if final else []
    spans = [slice(0, start)] if rows else []
    for j, size in enumerate(layout.lengths):
        skip = not final and skip_safe_tail > 0 and layout.remaining[j] >= skip_safe_tail
        if not skip and (j in layout.final_rows) == final:
            rows.append(decode_rows + j)
            length = min(context_window, size) if context_window else size
            spans.append(slice(start + size - length, start + size))
        start += size
    if not rows:
        return None, ()
    row_slices = [slice(0, decode_rows)] if final and decode_rows else []
    row_slices.extend(slice(i, i + 1) for i in rows if i >= decode_rows)

    def select(tensor):
        if tensor is None or len(rows) == tensor.size(0):
            return tensor
        return torch.cat([tensor[s] for s in row_slices])

    view = ModelInputs(
        input_ids=(inputs.input_ids if not context_window and len(rows) == inputs.seq_length.numel()
                   else torch.cat([inputs.input_ids[:, span] for span in spans], dim=1)),
        seq_length=select(inputs.seq_length), history_lengths=select(inputs.history_lengths),
        block_offsets=select(inputs.block_offsets), is_decoding=False,
        num_ignored_history=select(inputs.num_ignored_history),
        max_q_seqlen=inputs.max_q_seqlen, max_kv_seqlen=inputs.max_kv_seqlen,
        sum_kv_seqlen=inputs.sum_kv_seqlen, local_adapter_ids=select(inputs.local_adapter_ids),
        state_offsets=select(inputs.state_offsets), dp_meta=inputs.dp_meta,
        model_metas=[inputs.model_metas[i] for i in rows] if inputs.model_metas is not None else None)
    if context_window:
        # Advance the history rather than relabelling a tail as the first
        # tokens of a prompt. Decode q is already bounded by verify width.
        trimmed = (view.seq_length - context_window).clamp_min(0)
        view.history_lengths = view.history_lengths + trimmed
        view.seq_length = view.seq_length - trimmed
        view.max_q_seqlen = min(view.max_q_seqlen, context_window)
    return view, spans
