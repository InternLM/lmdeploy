# Copyright (c) OpenMMLab. All rights reserved.

from typing import TYPE_CHECKING

import numpy as np
import torch

from lmdeploy.pytorch.model_inputs import ModelInputs, VisionModelInputs

from ..base.model_inputs import MakeDummyMeta, ModelInputsStrategy, make_dummy_inputs

if TYPE_CHECKING:
    from lmdeploy.pytorch.compact_state import SSMStateCursor


def get_model_inputs_next_decoding(inputs: ModelInputs, input_ids: torch.Tensor, max_q_seqlen: int,
                                   model_metas, *, ssm_state_cursor: 'SSMStateCursor | None' = None,
                                   advance_ssm_state: bool = True) -> ModelInputs:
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
    if ssm_state_meta is not None and advance_ssm_state:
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
        sum_kv_seqlen=inputs.sum_kv_seqlen + inputs.seq_length.numel() * max_q_seqlen,
        local_adapter_ids=inputs.local_adapter_ids,
        model_metas=model_metas,
        is_dummy=inputs.is_dummy,
        sequence_info=inputs.sequence_info.advance(max_q_seqlen) if inputs.sequence_info is not None else None,
        state_offsets=state_offsets,
        mrope_pos_ids=mrope_pos_ids,
        ssm_state_meta=ssm_state_meta,
    )


def _prefill_host_lengths(inputs: ModelInputs, seq_lengths=None, history_lengths=None):
    """Resolve packed prefill row lengths from host metadata (no device readback)."""
    batch = int(inputs.seq_length.numel())
    if seq_lengths is None:
        if inputs.prefill_seq_lengths is not None:
            seq_lengths = inputs.prefill_seq_lengths
        elif inputs.sequence_info is not None:
            seq_lengths = inputs.sequence_info.query_lengths
        elif inputs.seq_length.device.type == 'cpu':
            seq_lengths = tuple(int(v) for v in inputs.seq_length)
        else:
            raise ValueError(
                'Selecting prefill rows requires host seq_lengths metadata; '
                'provide prefill_seq_lengths/sequence_info instead of a device readback.')
    if history_lengths is None:
        if inputs.prefill_history_lengths is not None:
            history_lengths = inputs.prefill_history_lengths
        elif inputs.sequence_info is not None:
            history_lengths = inputs.sequence_info.history_lengths
        elif inputs.history_lengths.device.type == 'cpu':
            history_lengths = tuple(int(v) for v in inputs.history_lengths)
        else:
            raise ValueError(
                'Selecting prefill rows requires host history_lengths metadata; '
                'provide prefill_history_lengths/sequence_info instead of a device readback.')
    seq_lengths = tuple(int(v) for v in seq_lengths)
    history_lengths = tuple(int(v) for v in history_lengths)
    if len(seq_lengths) != batch or len(history_lengths) != batch:
        raise ValueError('Prefill host row lengths must match the batch size.')
    return seq_lengths, history_lengths


def select_prefill_model_inputs(inputs: ModelInputs, indices: list[int], *, seq_lengths=None,
                                history_lengths=None) -> ModelInputs:
    """Select rows from packed prefill inputs before decode conversion.

    ``input_ids`` and ``mrope_pos_ids`` pack every row's query tokens along the
    last dimension; row tensors use dim 0. Kept rows preserve row order. Row
    lengths come from host metadata (``prefill_seq_lengths``/``SequenceInfo``)
    so mixed scoring-only batches never trigger a device-to-host sync.
    """
    keep = [int(i) for i in indices]
    if not keep:
        raise ValueError('Cannot select an empty prefill batch.')
    batch = int(inputs.seq_length.numel())
    if any(i < 0 or i >= batch for i in keep):
        raise ValueError(f'Prefill row index out of range: {keep} for batch {batch}.')
    seq_lengths, history_lengths = _prefill_host_lengths(inputs, seq_lengths, history_lengths)
    offsets = [0]
    for length in seq_lengths:
        offsets.append(offsets[-1] + length)

    def _select_rows(tensor):
        if tensor is None:
            return None
        index = torch.tensor(keep, dtype=torch.long, device=tensor.device)
        return tensor[index]

    def _select_packed(tensor):
        if tensor is None:
            return None
        if tensor.size(-1) != offsets[-1]:
            raise ValueError(
                f'Packed prefill tensor width {tensor.size(-1)} does not match '
                f'sum(seq_length)={offsets[-1]}.')
        return torch.cat([tensor[..., offsets[i]:offsets[i + 1]] for i in keep], dim=-1)

    sequence_info = inputs.sequence_info.select(keep) if inputs.sequence_info is not None else None

    model_metas = inputs.model_metas
    if model_metas is not None and len(model_metas) == batch:
        model_metas = [model_metas[i] for i in keep]

    vision_inputs = inputs.vision_inputs
    if vision_inputs is not None:

        def _select_vision(value):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return _select_rows(value)
            if isinstance(value, list) and len(value) == batch:
                return [value[i] for i in keep]
            return value

        vision_inputs = VisionModelInputs(
            history_lengths=_select_vision(vision_inputs.history_lengths),
            input_embeddings=_select_vision(vision_inputs.input_embeddings),
            input_embedding_ranges=_select_vision(vision_inputs.input_embedding_ranges),
            input_embedding_indexing=_select_vision(vision_inputs.input_embedding_indexing),
            input_multimodals=_select_vision(vision_inputs.input_multimodals),
        )

    ssm_state_meta = inputs.ssm_state_meta
    if ssm_state_meta is not None:
        index = torch.tensor(keep, dtype=torch.long, device=ssm_state_meta.state_ids.device)
        ssm_state_meta = ssm_state_meta.index_select(index)

    kept_q = [seq_lengths[i] for i in keep]
    kept_kv = [seq_lengths[i] + history_lengths[i] for i in keep]
    return inputs.clone(
        input_ids=_select_packed(inputs.input_ids),
        seq_length=_select_rows(inputs.seq_length),
        history_lengths=_select_rows(inputs.history_lengths),
        block_offsets=_select_rows(inputs.block_offsets),
        num_ignored_history=_select_rows(inputs.num_ignored_history),
        max_q_seqlen=max(kept_q),
        max_kv_seqlen=max(kept_kv),
        sum_kv_seqlen=sum(kept_kv),
        local_adapter_ids=_select_rows(inputs.local_adapter_ids),
        vision_inputs=vision_inputs,
        model_metas=model_metas,
        sequence_info=sequence_info,
        prefill_seq_lengths=tuple(seq_lengths[i] for i in keep),
        prefill_history_lengths=tuple(history_lengths[i] for i in keep),
        state_offsets=_select_rows(inputs.state_offsets),
        mrope_pos_ids=_select_packed(inputs.mrope_pos_ids),
        ssm_state_meta=ssm_state_meta,
    )



def merge_model_inputs(inputs: ModelInputs, other: ModelInputs, *, mixed: bool = False) -> ModelInputs:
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

    if mixed:
        if (not inputs.is_decoding or other.is_decoding or other.logits_indices is not None
                or inputs.vision_inputs is not None or other.vision_inputs is not None
                or inputs.ssm_state_meta is not None or other.ssm_state_meta is not None
                or (other.is_chunk and not other.is_last_chunk)):
            raise ValueError('Mixed AR merge requires decode and final text-generation prefill inputs.')
    else:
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

    if (inputs.sequence_info is None) != (other.sequence_info is None):
        raise ValueError('Cannot merge batches with different host sequence metadata contracts.')
    sequence_info = (inputs.sequence_info.merge(other.sequence_info) if inputs.sequence_info is not None else None)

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
        is_decoding=not mixed,
        num_decode_requests=len(inputs.seq_length) if mixed else 0,
        num_ignored_history=num_ignored_history,
        max_q_seqlen=max(inputs.max_q_seqlen, other.max_q_seqlen),
        max_kv_seqlen=max(inputs.max_kv_seqlen, other.max_kv_seqlen),
        sum_kv_seqlen=inputs.sum_kv_seqlen + other.sum_kv_seqlen,
        local_adapter_ids=local_adapter_ids,
        model_metas=model_metas,
        is_dummy=inputs.is_dummy,
        sequence_info=sequence_info,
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

    sequence_info = inputs.sequence_info
    if sequence_info is not None and indice_cpu is None:
        if indices.device.type != 'cpu':
            raise ValueError('Reindexing host sequence metadata requires host indices.')
        indice_cpu = indices.tolist()
    identity = (indice_cpu is not None and len(indice_cpu) == len(inputs.seq_length)
                and all(index == row for row, index in enumerate(indice_cpu)))
    if identity:
        # Preserve the no-copy path only when host indices prove the order is
        # unchanged. Equal batch sizes alone also allow real permutations.
        indices = Ellipsis
    elif sequence_info is not None:
        sequence_info = sequence_info.select(indice_cpu)

    # required inputs
    input_ids = inputs.input_ids[..., indices]
    seq_length = inputs.seq_length[indices]
    history_lengths = inputs.history_lengths[indices]
    if block_offsets is None:
        block_offsets = inputs.block_offsets[indices]
    if num_ignored_history is None:
        num_ignored_history = inputs.num_ignored_history[indices]
    max_q_seqlen = inputs.max_q_seqlen if max_q_seqlen is None else max_q_seqlen
    max_kv_seqlen = inputs.max_kv_seqlen if max_kv_seqlen is None else max_kv_seqlen
    sum_kv_seqlen = inputs.sum_kv_seqlen if sum_kv_seqlen is None else sum_kv_seqlen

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
        is_dummy=inputs.is_dummy,
        sequence_info=sequence_info,
        state_offsets=state_offsets,
        ssm_state_meta=(inputs.ssm_state_meta.index_select(indices) if inputs.ssm_state_meta is not None else None),
        target_hidden_states=target_hidden_states,
        target_position_ids=target_position_ids,
        mrope_pos_ids=mrope_pos_ids,
    )
