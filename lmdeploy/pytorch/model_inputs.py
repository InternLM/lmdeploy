# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from math import gcd
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as torch_dist
from torch.profiler import record_function

# from torch import distributed as dist
import lmdeploy.pytorch.distributed as dist
from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.config import CacheConfig, DLLMConfig, ModelConfig, QuantizationConfig
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from lmdeploy.pytorch.utils import CtxMgrBase, singleton

if TYPE_CHECKING:
    from lmdeploy.pytorch.compact_state import SSMStateCursor
    from lmdeploy.pytorch.strategies.base import StrategyFactoryBase

_DECODE_ONES_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_DECODE_ARANGE_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _is_cuda_capturing(device: torch.device) -> bool:
    return device.type == 'cuda' and torch.cuda.is_current_stream_capturing()


def _get_cached_ones(device: torch.device, dtype: torch.dtype, length: int) -> torch.Tensor:
    """Return a read-only 1D ones tensor slice without per-step allocation."""
    if _is_cuda_capturing(device):
        return torch.ones(length, dtype=dtype, device=device)
    key = (device, dtype)
    buf = _DECODE_ONES_CACHE.get(key)
    if buf is None or buf.numel() < length:
        cap = max(256, 1 << (max(1, length) - 1).bit_length())
        buf = torch.ones(cap, dtype=dtype, device=device)
        _DECODE_ONES_CACHE[key] = buf
    return buf[:length]


def _get_cached_arange(device: torch.device, count: int, step: int = 1) -> torch.Tensor:
    """Return a contiguous read-only ``int64`` arange slice without per-step
    allocation."""
    if step <= 0 or step > 8 or count > 4096 or _is_cuda_capturing(device):
        return torch.arange(0, count * step, step, dtype=torch.long, device=device)
    key = (device, step)
    buf = _DECODE_ARANGE_CACHE.get(key)
    if buf is None or buf.numel() < count:
        cap = max(256, 1 << (max(1, count) - 1).bit_length())
        buf = torch.arange(0, cap * step, step, dtype=torch.long, device=device)
        _DECODE_ARANGE_CACHE[key] = buf
    return buf[:count]


@dataclass
class DPMeta:
    tp_sizes: list[int] = None
    moe_tp_sizes: list[int] = None
    # added extra info for spec decoding
    dp_is_decoding: bool = False
    dp_batches: list[int] = None
    dp_draft_num_tokens: list[int] = None
    # Immutable host plan for DFlash-family phases; never graph-mutated.
    block_plan: Any = None
    max_kv_seqlen: int | None = None
    dp_token_counts: tuple[int, ...] | None = None
    dp_is_mixed_batch: bool = False
    dp_post_cut_num_tokens: tuple[int, ...] | None = None
    dp_num_decode_seqs: tuple[int, ...] | None = None
    dp_num_final_prefill_seqs: tuple[int, ...] | None = None
    # Diagnostics only. Idle replicas do not turn a prefill into a mixed step.
    has_active_decode: bool = False

    @staticmethod
    def _gather_tp_sizes(tp: int, seqlen: int, num_tokens: list[int], dist_ctx: dist.DistContext, layer_type: str):
        """Gather tp size."""
        attn_tp = dist_ctx.dist_config.attn_tp
        if tp > 1 and tp != attn_tp:
            dist_group = dist.get_dist_group(layer_type=layer_type)
            gather_group = dist_group.gpu_gather_group
            ranks = torch_dist.get_process_group_ranks(gather_group)
            tp_sizes = [num_tokens[r] for r in ranks]
            assert all(size >= 0 for size in tp_sizes), (f'Invalid tp sizes: {tp_sizes}')
        else:
            tp_sizes = [seqlen]
        return tp_sizes

    @classmethod
    def build(cls, seqlen: int, num_tokens: list[int]):
        """Get dp meta."""
        dist_ctx = dist.get_dist_manager().current_context()
        dist_config = dist_ctx.dist_config

        mlp_tp = dist_config.mlp_tp
        tp_sizes = cls._gather_tp_sizes(mlp_tp, seqlen, num_tokens, dist_ctx, layer_type='mlp')

        moe_tp = dist_config.moe_tp
        if moe_tp == mlp_tp:
            moe_tp_sizes = tp_sizes
        else:
            moe_tp_sizes = cls._gather_tp_sizes(moe_tp, seqlen, num_tokens, dist_ctx, layer_type='moe')

        return DPMeta(tp_sizes=tp_sizes, moe_tp_sizes=moe_tp_sizes, dp_token_counts=tuple(num_tokens))

    def sync_tp_size(self, tp_size: int):
        self.tp_sizes = [tp_size] * len(self.tp_sizes)
        self.moe_tp_sizes = [tp_size] * len(self.moe_tp_sizes)


@dataclass
class VisionModelInputs:
    """Vision model inputs."""
    history_lengths: torch.LongTensor = None
    input_embeddings: list[list[torch.Tensor]] = None
    input_embedding_ranges: list[torch.LongTensor] = None
    input_embedding_indexing: torch.BoolTensor = None
    input_multimodals: list[MultiModalData] = None

    def to_device(self, device: str, non_blocking: bool = False):
        """To device."""
        out_dict = dict()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.to(device, non_blocking=non_blocking)
            elif k == 'input_embedding_ranges':
                v = [e.to(device, non_blocking=non_blocking) for e in v]
            elif k == 'input_embeddings':
                v = [[e.to(device, non_blocking=non_blocking) for e in li] for li in v]
            elif k == 'input_multimodals':
                new_v = []
                for mm_datas in v:
                    new_mm_datas = dict()
                    for modal_type, data in mm_datas.items():
                        data = [d.to_device(device, non_blocking=non_blocking) for d in data]
                        new_mm_datas[modal_type] = data
                    new_v.append(new_mm_datas)
                v = new_v
            out_dict[k] = v

        return VisionModelInputs(**out_dict)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Record forward-stream use of vision tensor fields."""
        for f in fields(self):
            key = f.name
            value = getattr(self, key)
            if isinstance(value, torch.Tensor):
                if value.is_cuda:
                    value.record_stream(stream)
            elif key == 'input_embedding_ranges':
                for tensor in value or ():
                    if tensor.is_cuda:
                        tensor.record_stream(stream)
            elif key == 'input_embeddings':
                for tensors in value or ():
                    for tensor in tensors:
                        if tensor.is_cuda:
                            tensor.record_stream(stream)
            elif key == 'input_multimodals':
                for multimodals in value or ():
                    for items in multimodals.values():
                        for item in items:
                            item.record_stream(stream)

    def get_inputs(self, history_lengths: torch.Tensor, seq_lengths: torch.Tensor):
        """Get vision embedding inputs."""
        input_embeddings = None
        input_embedding_indexing = None
        if self.input_embeddings is not None and len(self.input_embeddings) > 0:
            input_embedding_li = []
            for (his_len, seq_len, embeddings, emb_ranges) in zip(history_lengths, seq_lengths, self.input_embeddings,
                                                                  self.input_embedding_ranges):
                for emb, (emb_start, emb_end) in zip(embeddings, emb_ranges):
                    start = max(emb_start, his_len) - emb_start
                    end = min(emb_end, his_len + seq_len) - emb_start
                    if 0 <= start < end:
                        input_embedding_li.append(emb[start:end])
            # has embeddings
            if len(input_embedding_li) > 0:
                input_embeddings = torch.cat(input_embedding_li, dim=0)
                device = input_embeddings.device
                starts = history_lengths - self.history_lengths
                ends = starts + seq_lengths
                input_embedding_indexing = torch.cat(
                    [indexing[s:e] for indexing, s, e in zip(self.input_embedding_indexing, starts, ends)], dim=0)
                index_ranges = torch.arange(input_embedding_indexing.numel(), device=device)
                input_embedding_indexing = index_ranges[input_embedding_indexing]
        return input_embeddings, input_embedding_indexing


@dataclass
class ModelInputsDelta:
    """Delta of ModelInputs."""
    # valid indices
    indices: torch.Tensor | None
    # Absent when retaining the previous table.
    block_offsets: torch.Tensor | None
    # cpu copy of indices
    indice_cpu: np.ndarray | None
    max_q_seqlen: int
    max_kv_seqlen: int
    sum_kv_seqlen: int
    is_decoding: bool = True
    # sliding window
    num_ignored_history: torch.Tensor | None = None
    # This forward's owner-held write permissions, in post-reindex row order.
    # Current boundary IDs remain device-owned; no host acceptance readback.
    ssm_state_ids: torch.Tensor | None = None
    # One-forward AR checkpoint destination in post-reindex order; -1 uses the bank.
    ssm_checkpoint_state_ids: torch.Tensor | None = None
    may_cross_swa_boundary: bool = False
    is_identity: bool = False
    batch_size: int = 0
    block_table_version: int = 0
    # Only a proven append from this exact version permits a partial graph refresh.
    block_table_parent_version: int = 0
    block_copy_col_start: int = 0

    # Host upper bounds on retained sampling history, including prefetch slack.
    max_generated_len: int | None = None
    max_all_len: int | None = None

    def __post_init__(self):
        ids = self.ssm_checkpoint_state_ids
        if ids is not None and (ids.ndim != 1 or ids.dtype != torch.int64 or not ids.is_contiguous()):
            raise ValueError('Compact decode binding requires contiguous per-request int64 IDs.')

    def _num_rows(self) -> int:
        if self.batch_size:
            return self.batch_size
        if self.block_offsets is not None:
            return self.block_offsets.size(0)
        if self.indices is not None:
            return self.indices.numel()
        return len(self.indice_cpu) if self.indice_cpu is not None else 0

    @property
    def seq_length(self):
        """Get seq_length."""
        return torch.full((self._num_rows(), ), self.max_q_seqlen, dtype=torch.long)

    def fill_tensors(self):
        """Fill tensor fields."""
        if self.indices is None and not self.is_identity:
            self.indice_cpu = self.indice_cpu.copy()
            self.indices = torch.as_tensor(self.indice_cpu)

    @torch.inference_mode()
    def to_device(self, device: str, non_blocking: bool = False):
        """To device."""
        self.fill_tensors()
        indices = self.indices.to(device, non_blocking=non_blocking) if self.indices is not None else None
        block_offsets = (self.block_offsets.to(device, non_blocking=non_blocking)
                         if self.block_offsets is not None else None)
        num_ignored_history = (self.num_ignored_history.to(device, non_blocking=non_blocking)
                               if self.num_ignored_history is not None else None)
        ssm_state_ids = (self.ssm_state_ids.to(device, non_blocking=non_blocking)
                         if self.ssm_state_ids is not None else None)
        ssm_checkpoint_state_ids = (self.ssm_checkpoint_state_ids.to(device, non_blocking=non_blocking)
                                    if self.ssm_checkpoint_state_ids is not None else None)
        return ModelInputsDelta(
            indices=indices,
            block_offsets=block_offsets,
            indice_cpu=self.indice_cpu,
            max_q_seqlen=self.max_q_seqlen,
            max_kv_seqlen=self.max_kv_seqlen,
            sum_kv_seqlen=self.sum_kv_seqlen,
            is_decoding=self.is_decoding,
            num_ignored_history=num_ignored_history,
            ssm_state_ids=ssm_state_ids,
            ssm_checkpoint_state_ids=ssm_checkpoint_state_ids,
            may_cross_swa_boundary=self.may_cross_swa_boundary,
            is_identity=self.is_identity,
            batch_size=self.batch_size,
            block_table_version=self.block_table_version,
            block_table_parent_version=self.block_table_parent_version,
            max_generated_len=self.max_generated_len,
            max_all_len=self.max_all_len,
            block_copy_col_start=self.block_copy_col_start,
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Record forward-stream use of tensor fields."""
        for value in (self.indices, self.block_offsets, self.num_ignored_history,
                      self.ssm_state_ids, self.ssm_checkpoint_state_ids):
            if value is not None and value.is_cuda:
                value.record_stream(stream)

    def log_info(self):
        """Get log info."""
        bs = self._num_rows()
        return f'num_tokens={bs * self.max_q_seqlen}, batch_size={bs}, is_decoding={self.is_decoding}'


@dataclass(frozen=True)
class PrefillLayout:
    """Small host mirror for shape decisions without synchronizing GPU
    masks."""
    lengths: tuple[int, ...]
    final_rows: tuple[int, ...]
    remaining: tuple[int, ...]
    keys: tuple[tuple[int, int], ...] = ()
    active_keys: tuple[tuple[int, int], ...] = ()


def _is_nonfinal_with_safe_tail(batch: 'ModelInputs | StepContext', floor: int = 0) -> bool:
    """Only skip intermediate work when the host can prove the remaining tail
    is sufficient."""
    if batch.is_mixed_batch or not batch.is_chunk or batch.is_last_chunk:
        return False
    if not floor:
        floor = getattr(getattr(batch, 'cache_config', None), 'mixed_prefill_min_final_chunk_tokens', 0) or 128
    if batch.prefill_layout is not None:
        remaining = batch.prefill_layout.remaining
    else:
        tokens = batch.remaining_prompt_tokens
        if tokens is None or tokens.is_cuda or tokens.device.type != 'cpu':
            return False
        remaining = tokens.tolist()
    return bool(remaining) and all(r >= floor for r in remaining)


@dataclass
class ModelInputs:
    """Input of the model."""
    input_ids: torch.Tensor
    seq_length: torch.Tensor
    history_lengths: torch.Tensor
    block_offsets: torch.Tensor
    is_decoding: bool
    num_ignored_history: torch.Tensor
    max_q_seqlen: int
    max_kv_seqlen: int
    sum_kv_seqlen: int
    local_adapter_ids: torch.Tensor | None = None
    vision_inputs: VisionModelInputs | None = None
    model_metas: list[dict[str, Any]] | None = None
    dp_meta: DPMeta | None = None
    enable_microbatch: bool = False
    is_dummy: bool = False
    # Runtime SSM state slot ids for each sequence in the batch.
    state_offsets: torch.Tensor | None = None
    # Per-sequence internal prefill checkpoint target slot (-1 if none) and
    # local save offset within this forward (0 < offset < q_len, else 0).
    # Shape [B], dtype int64, contiguous.
    state_save_dst_slots: torch.Tensor | None = None
    state_save_offsets: torch.Tensor | None = None
    target_hidden_states: torch.Tensor | None = None
    target_position_ids: torch.Tensor | None = None
    target_inputs_embeds: torch.Tensor | None = None
    # Known prompt token immediately after a non-final prefill chunk, per request.
    prefill_next_token_ids: torch.Tensor | None = None
    # Hidden-state positions requiring lm-head projection.
    logits_indices: torch.LongTensor | None = None
    # Number of compact logprob rows emitted for each sequence.
    seq_logit_length: torch.LongTensor | None = None
    is_chunk: bool = False
    is_first_chunk: bool = False
    is_last_chunk: bool = False
    is_chunk_multimodal: bool = False
    # mrope, shape(3, sum_seqlens)
    mrope_pos_ids: torch.Tensor | None = None

    # Persistent unit IDs; auxiliary slot identity stays in state_offsets.
    ssm_state_meta: SSMStateMetadata | None = None
    # One-forward prefill layout and source override; never retained for decode.
    ssm_prefill_meta: SSMPrefillMetadata | None = None
    # -1 keeps the cursor, 0 resets to zero state, >0 reads a checkpoint.
    ssm_source_state_ids: torch.Tensor | None = None
    mixed_decode_max_q: int = 0
    moe_valid_token_count: torch.Tensor | None = None
    may_cross_swa_boundary: bool = True
    # False for zero-generation prefill batches so worker step_inputs stays aligned with host running_seqs.
    merge_into_decode: bool = True
    # Prefill only. Prefix IDs and image flags are right-aligned [B, lookback].
    engram_prefix_ids: torch.Tensor | None = None
    engram_prefix_len: torch.Tensor | None = None
    engram_prefix_image_mask: torch.Tensor | None = None
    swa_kv_floor: torch.Tensor | None = None
    swa_write_floor: torch.Tensor | None = None
    swa_attach_pos: torch.Tensor | None = None
    swa_decoder_start: torch.Tensor | None = None
    swa_hot_restore: torch.Tensor | None = None
    swa_skip_lengths: tuple[int, ...] | None = None
    swa_force_exact: bool = False
    swa_seed_replica: bool = False
    swa_seed_pos: torch.Tensor | None = None
    swa_sum_uncompressed_kv: int | None = None
    swa_q_lengths: tuple[int, ...] | None = None
    swa_start_pos: tuple[int, ...] | None = None
    swa_save_offsets: tuple[int, ...] | None = None
    block_table_version: int = 0
    # Only a proven append from this exact version permits a partial graph refresh.
    block_table_parent_version: int = 0
    block_copy_col_start: int = 0

    num_decode_seqs: int = 0
    is_mixed_batch: bool = False
    prefill_is_last_chunk: torch.BoolTensor | None = None
    seq_emits_token_mask: torch.BoolTensor | None = None
    remaining_prompt_tokens: torch.LongTensor | None = None
    prefill_layout: PrefillLayout | None = None
    # Each packed AV query is a one-token causal attention row. Keep the
    # original request boundaries for recurrent states and raw KPool writes.
    packed_q_lengths: torch.Tensor | None = None
    # Shared physical capacities (request state rows, packed target queries).
    packed_graph_shape: tuple[int, int] | None = None

    def __post_init__(self):
        if self.is_mixed_batch:
            self.is_decoding = False
            # Direct CPU producers may only supply the public masks. Production
            # packets carry this immutable sidecar through H2D and worker clones.
            if self.prefill_layout is None:
                if self.seq_length.device.type != 'cpu':
                    raise ValueError('Mixed device inputs require host prefill layout.')
                last = self.prefill_is_last_chunk
                emit = self.seq_emits_token_mask
                if last is None or emit is None:
                    raise ValueError('Mixed inputs require prompt and emission masks.')
                start = self.num_decode_seqs if self.logits_indices is not None else 0
                finals = tuple(i for i, flag in enumerate((last & emit)[start:].tolist()) if flag)
                remaining = self.remaining_prompt_tokens
                if remaining is None:
                    raise ValueError('Mixed inputs require remaining prompt lengths.')
                self.prefill_layout = PrefillLayout(tuple(self.seq_length[start:].tolist()), finals,
                                                    tuple(remaining[start:].tolist()))
        ids = self.ssm_source_state_ids
        if ids is not None and (ids.ndim != 1 or ids.dtype != torch.int64 or not ids.is_contiguous()):
            raise ValueError('Compact source binding requires contiguous per-request int64 IDs.')

    @property
    def is_nonfinal_with_safe_tail(self) -> bool:
        return _is_nonfinal_with_safe_tail(self)

    def has_safe_nonfinal_tail(self, floor: int) -> bool:
        """Check the draft cache's configured floor against the same host
        metadata."""
        return _is_nonfinal_with_safe_tail(self, floor)

    def draft_batch_size(self) -> int:
        """Real draft queries, excluding scoring, dummy and unfinished prompt
        rows."""
        if self.is_dummy or self.seq_logit_length is not None or (self.is_chunk and not self.is_last_chunk):
            return 0
        if self.prefill_layout is not None and not self.is_decoding:
            return self.num_decode_seqs + len(self.prefill_layout.final_rows)
        return self.seq_length.numel()

    def step(self,
             input_ids: torch.Tensor,
             step_seqlens: torch.Tensor = None,
             *,
             next_q_seqlen: int | None = None,
             ssm_state_cursor: 'SSMStateCursor | None' = None):
        """Update input ids."""
        assert self.is_decoding
        if step_seqlens is None:
            step_seqlens = self.seq_length

        if input_ids.dim() == 1:
            input_ids = input_ids[None, :]

        mrope_pos_ids = self.mrope_pos_ids
        if mrope_pos_ids is not None:
            if next_q_seqlen is not None and mrope_pos_ids.size(1) != self.seq_length.numel() * next_q_seqlen:
                starts = self.seq_length.cumsum(0) - self.seq_length
                base = mrope_pos_ids.index_select(1, starts.clamp_max(mrope_pos_ids.size(1) - 1))
                offsets = torch.arange(next_q_seqlen, device=base.device, dtype=base.dtype)
                mrope_pos_ids = base[:, :, None] + offsets
            else:
                mrope_pos_ids = mrope_pos_ids.unflatten(1, (-1, self.max_q_seqlen))
            mrope_pos_ids = (mrope_pos_ids + step_seqlens[None, :, None]).flatten(1, 2)

        ssm_state_meta = self.ssm_state_meta
        if ssm_state_meta is not None:
            if ssm_state_cursor is None:
                raise ValueError('Compact state advancement requires the worker cursor.')
            ssm_state_meta = ssm_state_cursor.advance(ssm_state_meta, self.state_offsets, step_seqlens)
        # A packed AV verify can be shorter than the rectangular next step.
        width = self.max_q_seqlen if next_q_seqlen is None else next_q_seqlen
        next_lengths = self.seq_length
        if next_q_seqlen is not None and (self.max_q_seqlen != width
                                          or self.input_ids.numel() != width * self.seq_length.numel()):
            next_lengths = torch.full_like(self.seq_length, width)
        # Construct only persistent decode fields. Prefill-only metadata
        # returns to its defaults without reflecting over every dataclass field.
        return ModelInputs(
            input_ids=input_ids,
            seq_length=next_lengths,
            block_offsets=self.block_offsets,
            is_decoding=True,
            num_ignored_history=self.num_ignored_history,
            local_adapter_ids=self.local_adapter_ids,
            vision_inputs=self.vision_inputs,
            model_metas=self.model_metas,
            dp_meta=self.dp_meta,
            enable_microbatch=self.enable_microbatch,
            is_dummy=self.is_dummy,
            state_offsets=self.state_offsets,
            target_hidden_states=self.target_hidden_states,
            target_position_ids=self.target_position_ids,
            target_inputs_embeds=self.target_inputs_embeds,
            prefill_next_token_ids=None,
            may_cross_swa_boundary=self.may_cross_swa_boundary,
            merge_into_decode=self.merge_into_decode,
            max_q_seqlen=width,
            history_lengths=self.history_lengths + step_seqlens,
            max_kv_seqlen=self.max_kv_seqlen + width,
            sum_kv_seqlen=self.sum_kv_seqlen + width * self.seq_length.numel(),
            num_decode_seqs=0,
            is_mixed_batch=False,
            prefill_is_last_chunk=None,
            seq_emits_token_mask=None,
            remaining_prompt_tokens=None,
            prefill_layout=None,
            logits_indices=None,
            seq_logit_length=None,
            is_chunk=self.is_chunk,
            is_first_chunk=self.is_first_chunk,
            is_last_chunk=self.is_last_chunk,
            is_chunk_multimodal=self.is_chunk_multimodal,
            mrope_pos_ids=mrope_pos_ids,
            ssm_state_meta=ssm_state_meta,
            ssm_prefill_meta=None,
            block_table_version=self.block_table_version,
            block_table_parent_version=self.block_table_parent_version,
            block_copy_col_start=self.block_copy_col_start,
        )

    @torch.inference_mode()
    def to_device(self, device: str, non_blocking: bool = False):
        """To device."""
        out_dict = dict()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, torch.Tensor):
                v = v.to(device, non_blocking=non_blocking)
            elif isinstance(v, (VisionModelInputs, SSMStateMetadata, SSMPrefillMetadata)):
                v = v.to_device(device, non_blocking=non_blocking)
            out_dict[k] = v

        return ModelInputs(**out_dict)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Record forward-stream use of model tensor fields."""
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor):
                if value.is_cuda:
                    value.record_stream(stream)
            elif isinstance(value, (VisionModelInputs, SSMStateMetadata, SSMPrefillMetadata)):
                value.record_stream(stream)

    def build_dp_meta(self, num_tokens: list[int]):
        """Build dp meta."""
        self.dp_meta = DPMeta.build(self.input_ids.numel(), num_tokens)

    def global_is_decoding(self) -> bool:
        """Check whether all DP ranks are decoding."""
        if self.dp_meta is None:
            return self.is_decoding
        return self.dp_meta.dp_is_decoding

    def log_info(self):
        """Get log info."""
        ret = (f'num_tokens={self.input_ids.numel()}, batch_size={self.seq_length.numel()}'
               f', is_decoding={self.is_decoding}, has_vision={self.vision_inputs is not None}')
        return ret

    def clone(self, **kwargs):
        """Get new ModelInputs with updated fields."""
        out_dict = {f.name: getattr(self, f.name) for f in fields(self)}
        out_dict.update(kwargs)
        return ModelInputs(**out_dict)


@dataclass
class StepContext:
    """Context of Model.

    patched model might need extra information to perform inference. This dataclass provide these infos and tools.
    """
    input_ids: torch.LongTensor
    model_config: ModelConfig
    cache_config: CacheConfig
    block_offsets: torch.IntTensor
    position_ids: torch.LongTensor
    attention_mask: torch.LongTensor
    q_seqlens: torch.LongTensor
    kv_seqlens: torch.IntTensor
    q_start_loc: torch.LongTensor
    kv_caches: list
    is_decoding: bool
    sum_kv_seqlen: int
    max_kv_seqlen: int | None = None
    max_q_seqlen: int | None = None
    local_adapter_ids: torch.LongTensor | None = None
    input_embeddings: torch.Tensor | None = None
    input_embedding_indexing: torch.Tensor | None = None
    input_multimodals: list[MultiModalData] | None = None
    vision_inputs: VisionModelInputs | None = None
    attn_metadata: Any = None
    kv_quant_policy: QuantPolicy = QuantPolicy.NONE
    model_metas: list[dict[str, Any]] | None = None
    dp_meta: DPMeta | None = None
    enable_microbatch: bool = False
    # for draft model
    target_hidden_states: torch.Tensor | None = None
    target_inputs_embeds: torch.Tensor | None = None

    # states for ssm
    state_caches: list | None = None
    state_offsets: torch.LongTensor | None = None
    state_save_dst_slots: torch.LongTensor | None = None
    state_save_offsets: torch.LongTensor | None = None

    # named views for operator-owned block caches and configured state caches
    block_caches: Mapping[str, torch.Tensor] | None = None
    named_state_caches: Mapping[str, torch.Tensor] | None = None
    # Per-row standard ReplaySSM checkpoint publication request. CUDA graphs
    # replace this runtime tensor with a fixed-address padded input buffer.
    replayssm_force_flush: torch.BoolTensor | None = None

    # mrope
    mrope_position_ids: torch.Tensor | None = None

    # chunk with multimodal
    is_chunk_multimodal: bool = False
    is_dummy: bool = False
    is_chunk: bool = False
    is_first_chunk: bool = False
    is_last_chunk: bool = False
    require_all_logits: bool = False
    has_logits_indices: bool = False

    ssm_state_meta: SSMStateMetadata | None = None
    ssm_prefill_meta: SSMPrefillMetadata | None = None

    # Full-graph device scalar: zero for dummy DP steps, otherwise the
    # unpadded token count. Its address stays fixed while replay values change.
    moe_valid_token_count: torch.Tensor | None = None
    # Draft accepted context lengths.
    accepted_lengths: torch.Tensor | None = None
    _deferred_meta: bool = False
    block_table_version: int = 0
    # Only a proven append from this exact version permits a partial graph refresh.
    block_table_parent_version: int = 0
    block_copy_col_start: int = 0
    packed_q_lengths: torch.Tensor | None = None
    # Shared physical capacities (request state rows, packed target queries).
    packed_graph_shape: tuple[int, int] | None = None

    # Prefill only. Prefix IDs and image flags are right-aligned [B, lookback].
    engram_prefix_ids: torch.Tensor | None = None
    engram_prefix_len: torch.Tensor | None = None
    engram_prefix_image_mask: torch.Tensor | None = None
    swa_kv_floor: torch.Tensor | None = None
    swa_write_floor: torch.Tensor | None = None
    swa_attach_pos: torch.Tensor | None = None
    swa_decoder_start: torch.Tensor | None = None
    swa_hot_restore: torch.Tensor | None = None
    swa_skip_lengths: tuple[int, ...] | None = None
    swa_force_exact: bool = False
    swa_seed_replica: bool = False
    swa_seed_pos: torch.Tensor | None = None
    swa_sum_uncompressed_kv: int | None = None
    swa_q_lengths: tuple[int, ...] | None = None
    swa_start_pos: tuple[int, ...] | None = None
    swa_save_offsets: tuple[int, ...] | None = None

    swa_replica_buf: torch.Tensor | None = None
    mixed_decode_max_q: int = 0

    num_decode_seqs: int = 0
    is_mixed_batch: bool = False
    prefill_is_last_chunk: torch.BoolTensor | None = None
    seq_emits_token_mask: torch.BoolTensor | None = None
    remaining_prompt_tokens: torch.LongTensor | None = None
    prefill_layout: PrefillLayout | None = None

    @property
    def is_nonfinal_with_safe_tail(self) -> bool:
        return _is_nonfinal_with_safe_tail(self)

    @classmethod
    def new(
        cls,
        inputs: ModelInputs,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        kv_caches: list | None = None,
        state_caches: list | None = None,
        kv_quant_policy: QuantPolicy = QuantPolicy.NONE,
        require_all_logits: bool = False,
        *,
        skip_meta_prepare: bool = False,
    ):
        """Build step context.

        Args:
            inputs (ModelInputs): packaged model inputs.
            device (str): The device of the tensors.
        """
        q_seqlens = inputs.seq_length
        history_seqlens = inputs.history_lengths

        input_multimodals = None
        if inputs.vision_inputs is not None:
            input_multimodals = inputs.vision_inputs.input_multimodals

        # for vlm
        input_embeddings, input_embedding_indexing = None, None
        if (inputs.vision_inputs is not None and inputs.vision_inputs.input_embeddings is not None):
            input_embeddings, input_embedding_indexing = \
                inputs.vision_inputs.get_inputs(history_seqlens, q_seqlens)

        # position ids
        backend = get_backend()
        defer = (skip_meta_prepare and inputs.is_decoding and not inputs.is_dummy
                 and inputs.vision_inputs is None and inputs.target_position_ids is None
                 and inputs.dp_meta is None and not inputs.enable_microbatch
                 and getattr(backend, 'supports_deferred_step_meta', False))
        q_start_loc = cls._get_q_start_loc(inputs)
        if defer:
            attention_mask = None
            width, tokens = inputs.max_q_seqlen, inputs.input_ids.numel()
            if width == 1:
                position_ids = history_seqlens.unsqueeze(0)
            elif tokens == q_seqlens.numel() * width:
                cols = _get_cached_arange(q_seqlens.device, width)
                position_ids = (history_seqlens[:, None] + cols).reshape(1, -1)
            else:
                # Explicit output_size avoids reading the sum of device lengths.
                bases = torch.repeat_interleave(history_seqlens - q_start_loc, q_seqlens, output_size=tokens)
                position_ids = (bases + _get_cached_arange(q_seqlens.device, tokens)).unsqueeze(0)
        else:
            attention_mask, position_ids = cls.get_mask_and_position_ids(inputs)

        # seq_len + history_length
        kv_seqlens = q_seqlens + history_seqlens
        if cache_config.window_size > 0:
            kv_seqlens -= inputs.num_ignored_history

        ret = StepContext(
            input_ids=inputs.input_ids,
            model_config=model_config,
            cache_config=cache_config,
            block_offsets=inputs.block_offsets,
            position_ids=position_ids,
            input_embeddings=input_embeddings,
            input_embedding_indexing=input_embedding_indexing,
            input_multimodals=input_multimodals,
            attention_mask=attention_mask,
            q_seqlens=q_seqlens,
            kv_seqlens=kv_seqlens,
            q_start_loc=q_start_loc,
            kv_caches=kv_caches,
            is_decoding=inputs.is_decoding,
            sum_kv_seqlen=inputs.sum_kv_seqlen,
            max_kv_seqlen=inputs.max_kv_seqlen,
            max_q_seqlen=inputs.max_q_seqlen,
            local_adapter_ids=inputs.local_adapter_ids,
            vision_inputs=inputs.vision_inputs,
            kv_quant_policy=kv_quant_policy,
            model_metas=inputs.model_metas,
            dp_meta=inputs.dp_meta,
            enable_microbatch=inputs.enable_microbatch,
            state_caches=state_caches,
            state_offsets=inputs.state_offsets,
            state_save_dst_slots=inputs.state_save_dst_slots,
            state_save_offsets=inputs.state_save_offsets,
            engram_prefix_ids=inputs.engram_prefix_ids,
            engram_prefix_len=inputs.engram_prefix_len,
            engram_prefix_image_mask=inputs.engram_prefix_image_mask,
            swa_kv_floor=inputs.swa_kv_floor,
            swa_write_floor=inputs.swa_write_floor,
            swa_attach_pos=inputs.swa_attach_pos,
            swa_decoder_start=inputs.swa_decoder_start,
            swa_hot_restore=inputs.swa_hot_restore,
            swa_skip_lengths=inputs.swa_skip_lengths,
            swa_force_exact=inputs.swa_force_exact,
            swa_seed_replica=inputs.swa_seed_replica,
            swa_seed_pos=inputs.swa_seed_pos,
            swa_sum_uncompressed_kv=inputs.swa_sum_uncompressed_kv,
            swa_q_lengths=inputs.swa_q_lengths,
            swa_start_pos=inputs.swa_start_pos,
            swa_save_offsets=inputs.swa_save_offsets,
            mixed_decode_max_q=inputs.mixed_decode_max_q,
            moe_valid_token_count=inputs.moe_valid_token_count,
            ssm_state_meta=inputs.ssm_state_meta,
            ssm_prefill_meta=inputs.ssm_prefill_meta,
            packed_q_lengths=inputs.packed_q_lengths,
            packed_graph_shape=inputs.packed_graph_shape,
            target_hidden_states=inputs.target_hidden_states,
            target_inputs_embeds=inputs.target_inputs_embeds,
            mrope_position_ids=inputs.mrope_pos_ids,
            is_chunk_multimodal=inputs.is_chunk_multimodal,
            is_dummy=inputs.is_dummy,
            is_chunk=inputs.is_chunk,
            is_first_chunk=inputs.is_first_chunk,
            is_last_chunk=inputs.is_last_chunk,
            num_decode_seqs=inputs.num_decode_seqs,
            is_mixed_batch=inputs.is_mixed_batch,
            prefill_is_last_chunk=inputs.prefill_is_last_chunk,
            seq_emits_token_mask=inputs.seq_emits_token_mask,
            remaining_prompt_tokens=inputs.remaining_prompt_tokens,
            prefill_layout=inputs.prefill_layout,
            require_all_logits=require_all_logits,
            has_logits_indices=inputs.logits_indices is not None,
            block_table_version=inputs.block_table_version,
            block_table_parent_version=inputs.block_table_parent_version,
            block_copy_col_start=inputs.block_copy_col_start,
        )

        if defer:
            return backend.update_step_context(ret, defer_prepare=True)
        return backend.update_step_context(ret)

    def global_is_decoding(self) -> bool:
        """Check whether all DP ranks are decoding."""
        if self.dp_meta is None:
            return self.is_decoding
        return self.dp_meta.dp_is_decoding

    @staticmethod
    def _get_q_start_loc(inputs: ModelInputs):
        """Build query offsets, avoiding a scan for uniform layouts."""
        q_seqlens = inputs.seq_length
        num_tokens = inputs.input_ids.numel()
        max_q_seqlen = inputs.max_q_seqlen
        batch_size = q_seqlens.numel()
        if max_q_seqlen * batch_size == num_tokens:
            return _get_cached_arange(q_seqlens.device, batch_size, max_q_seqlen)

        return q_seqlens.cumsum(0) - q_seqlens

    @classmethod
    def get_mask_and_position_ids(cls, inputs: ModelInputs):
        """Get position ids."""
        q_seqlens = inputs.seq_length
        history_seqlens = inputs.history_lengths
        max_q_seqlen = inputs.max_q_seqlen
        target_position_ids = inputs.target_position_ids
        # decoding
        if max_q_seqlen == 1:
            attention_mask = _get_cached_ones(q_seqlens.device, q_seqlens.dtype, q_seqlens.numel())[:, None]
            if target_position_ids is not None:
                position_ids = target_position_ids
            else:
                position_ids = history_seqlens.unsqueeze(0)
            return attention_mask, position_ids

        num_tokens = inputs.input_ids.numel()
        batch_size = inputs.seq_length.numel()
        device = q_seqlens.device

        # batch with same seqlens
        if max_q_seqlen * batch_size == num_tokens:
            attention_mask = None
            if target_position_ids is not None:
                return attention_mask, target_position_ids

            ranges = torch.arange(0, max_q_seqlen, device=device)
            position_ids = history_seqlens[:, None] + ranges[None, :]
            position_ids = position_ids.flatten()
            return attention_mask, position_ids[None]

        # get mask
        mask_range = torch.arange(max_q_seqlen, device=device)[None, :]
        attention_mask = (mask_range < q_seqlens[:, None]).long()
        if target_position_ids is not None:
            return attention_mask, target_position_ids

        # position_ids
        indices = attention_mask.long().cumsum(-1) - 1
        position_ids = indices + history_seqlens.unsqueeze(-1)
        indices[1:] += q_seqlens.cumsum(0)[:-1, None]
        position_ids_1d = position_ids.new_empty(num_tokens)
        position_ids_1d[indices.flatten()] = position_ids.flatten()
        position_ids = position_ids_1d[None]
        return attention_mask, position_ids


@dataclass(frozen=True)
class SpecModelBuildContext:
    """Speculative-decoding metadata needed while building models."""

    target_aux_hidden_state_layers: tuple[int, ...] = ()
    speculative_mask_token_id: int | None = None


@dataclass
class BuildModelContext:
    """Context for building model."""
    language_model_only: bool = False
    state_cache_is_indexed: bool = False
    enable_deterministic: bool = False
    dllm_config: DLLMConfig = None
    strategy_factory: 'StrategyFactoryBase' = None
    enable_return_routed_experts: bool = False
    quant_config: QuantizationConfig = field(default_factory=QuantizationConfig)
    fp32_lm_head: bool = False
    tie_word_embeddings: bool = False
    num_spec_tokens: int = 0
    max_batch_size: int = 0
    spec_model_ctx: SpecModelBuildContext = field(default_factory=SpecModelBuildContext)
    replayssm_buffer_len: int = 16
    moe_backend: str = 'default'
    max_prefill_token_num: int = 0
    has_adapters: bool = False

    @property
    def deep_ep_max_tokens_per_rank(self) -> int:
        """Infer DeepEP low-latency max dispatch tokens per rank."""
        if self.max_batch_size <= 0:
            return 128
        num_tokens = self.max_batch_size * (1 + self.num_spec_tokens)
        ep_size, _ = dist.get_ep_world_rank()
        # DeepGEMM masked TMA tiles must not cross expert M partitions.
        # Smallest per-rank alignment making capacity * ep_size a multiple of 128.
        alignment = 128 // gcd(ep_size, 128)
        return (num_tokens + alignment - 1) // alignment * alignment


class StepContextManager(CtxMgrBase[StepContext]):

    def __init__(self, build_ctx: BuildModelContext = None):
        super().__init__(None)
        build_ctx = build_ctx or BuildModelContext()
        self.build_ctx = build_ctx
        self.backend_step_meta_plan: object | None = None

    @record_function('build_step_context')
    def build_context(
        self,
        inputs: ModelInputs,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        kv_caches: list | None = None,
        state_caches: list | None = None,
        kv_quant_policy: QuantPolicy = QuantPolicy.NONE,
        require_all_logits: bool = False,
        *,
        skip_meta_prepare: bool = False,
    ):
        """Build context."""
        return StepContext.new(
            inputs,
            model_config,
            cache_config,
            kv_caches,
            state_caches,
            kv_quant_policy,
            require_all_logits=require_all_logits,
            skip_meta_prepare=skip_meta_prepare,
        )


@singleton
class StepCtxMgrApi(CtxMgrBase[StepContextManager]):
    """Context manager for StepContextManager."""

    def __init__(self):
        super().__init__(None)


set_step_ctx_manager = StepCtxMgrApi().set_context
get_step_ctx_manager = StepCtxMgrApi().current_context
step_ctx_manager = StepCtxMgrApi().context
