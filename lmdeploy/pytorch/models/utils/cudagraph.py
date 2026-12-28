# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.profiler import record_function

from lmdeploy.pytorch.backends.gated_delta_rule import GatedDeltaReplayState
from lmdeploy.pytorch.compact_state import SSMStateMetadata
from lmdeploy.pytorch.devices import is_ascend
from lmdeploy.pytorch.distributed import get_dcp_world_rank
from lmdeploy.pytorch.model_inputs import StepContext, get_step_ctx_manager

if TYPE_CHECKING:
    from lmdeploy.pytorch.backends.cuda.step_metadata import CudaStepMetaGraphBuffers, CudaStepMetaPlan

BuffType = dict[str, Tensor]
_FILL_GRAPH_COMMON_INPUTS = None


def _get_fill_graph_common_inputs():
    global _FILL_GRAPH_COMMON_INPUTS
    if _FILL_GRAPH_COMMON_INPUTS is None:
        from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_graph_common_inputs import (
            fill_graph_common_inputs,
        )
        _FILL_GRAPH_COMMON_INPUTS = fill_graph_common_inputs
    return _FILL_GRAPH_COMMON_INPUTS


def _bind_replayssm_force_flush(past_key_values: list,
                                force_flush: torch.Tensor) -> list:
    """Bind graph-stable flush storage into standard ReplaySSM states."""
    return [
        dataclass_replace(state, force_flush=force_flush)
        if isinstance(state, GatedDeltaReplayState) and state.cursor.Tmax == 1
        else state for state in past_key_values
    ]


def next_power_of_2(n: int):
    """Return the smallest power of 2 greater than or equal to n."""
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    n += 1
    return n


@dataclass
class CudaGraphMeta:
    """Meta info of cudagraph."""
    max_batchs: int
    max_tokens: int
    num_blocks: int
    is_decoding: int
    device: torch.device
    input_buffers: BuffType = None
    output_buffers: BuffType = None
    vocab_size: int = 1
    use_mla_fp8_cache: bool = False
    use_flash_mla: bool = False
    mla_index_topk: int | None = None
    uses_device_sparse_mla: bool = False
    decode_query_len: int = 1
    use_fa3_decoding: bool = False
    is_ssm: bool = False
    use_mrope: bool = False
    # Capture a mutable, fixed-address force-flush input for Standard ReplaySSM.
    needs_replayssm_force_flush: bool = False
    block_size: int = 64
    step_meta_plan: 'CudaStepMetaPlan | None' = None
    step_meta_buffers: 'CudaStepMetaGraphBuffers | None' = None
    ssm_state_id_buffers: SSMStateMetadata | None = None
    # One entry per captured graph, never shared between AV/batch/DP buckets.
    block_table_key: tuple[int, int, int, int] | None = None
    packed_state_batches: int | None = None
    packed_block_offsets: Tensor | None = field(default=None, repr=False)

    def block_copy_plan(self, context: StepContext, offsets: Tensor):
        """Return mode, first column, previous width and the key to publish
        after staging."""
        version = getattr(context, 'block_table_version', 0)
        batch, width = offsets.shape
        key = (version, batch, width, offsets.data_ptr()) if version else None
        old = self.block_table_key
        if old is not None and key is not None:
            if old == key:
                return 0, 0, old[2], key
            # A skipped intermediate version (e.g. another AV bucket ran)
            # breaks the append proof, even when the pointer is unchanged.
            if (old[0] == getattr(context, 'block_table_parent_version', 0) and version > old[0]
                    and old[1] == batch and old[3] == key[3]
                    and 0 < context.block_copy_col_start <= min(width, old[2])):
                return 1, context.block_copy_col_start, old[2], key
        return 2, 0, 0, key


class CudaGraphMixin:
    """Mixin class to support cudagraph."""

    def get_cudagraph_extra_key(self, **kwargs) -> tuple:
        """Get model-specific CUDA graph keys."""
        return ()

    def support_cuda_graph(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor = None,
        **kwargs,
    ):
        """Return True is model support cudagraph."""
        if is_ascend():
            from lmdeploy.pytorch.backends.ascend.graph_runner import support_cuda_graph
            return support_cuda_graph(
                self, input_ids, position_ids, past_key_values, attn_metadata, inputs_embeds, **kwargs)
        context = get_step_ctx_manager().current_context()
        return context.global_is_decoding()

    def make_output_buffers(self, output):
        """Make output buffers."""
        if isinstance(output, torch.Tensor):
            output_buffers = dict(hidden_states=output)
        else:
            assert isinstance(output, dict)
            output_buffers = output
        return output_buffers

    def update_meta_flashattn(self, batch_size: int, max_seqlen_q: int, block_size: int, max_seqlen_k: int,
                              cache_seqlens: torch.Tensor):
        """Build legacy FA3 graph metadata through the CUDA operator owner."""
        from lmdeploy.pytorch.backends.cuda.attention.fa3 import build_fa3_graph_metadata

        step_ctx = get_step_ctx_manager().current_context()
        metadata = build_fa3_graph_metadata(
            step_ctx,
            batch_size,
            cache_seqlens,
            block_size=block_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )
        return metadata.scheduler_metadata

    def make_buffers_cudagraph(self, graph_meta: CudaGraphMeta, input_ids: Tensor, position_ids: Tensor,
                               past_key_values: list[list[torch.Tensor]], attn_metadata: Any,
                               inputs_embeds: Tensor = None, **kwargs) -> BuffType:
        """Make cudagraph buffers from forward inputs."""
        if is_ascend():
            from lmdeploy.pytorch.backends.ascend.graph_runner import make_buffers_cudagraph
            return make_buffers_cudagraph(
                self, graph_meta, input_ids, position_ids, past_key_values, attn_metadata, inputs_embeds, **kwargs)
        graph_meta.block_table_key = None
        max_batches = graph_meta.max_batchs
        max_tokens = graph_meta.max_tokens
        num_blocks = graph_meta.num_blocks
        device = graph_meta.device
        decode_query_len = graph_meta.decode_query_len

        input_buffers: BuffType = dict()
        input_buffers['input_ids'] = torch.randint(0,
                                                   graph_meta.vocab_size, (1, max_tokens),
                                                   dtype=torch.int64,
                                                   device=device)
        input_buffers['position_ids'] = torch.zeros((1, max_tokens), dtype=torch.int64, device=device)

        # flash_mla requires block_offsets and kv_lens int32
        block_offsets = graph_meta.packed_block_offsets
        if block_offsets is None:
            block_offsets = torch.zeros((max_batches, num_blocks), dtype=torch.int32, device=device)
        input_buffers['block_offsets'] = block_offsets
        input_buffers['qkv_lens'] = torch.zeros(3, max_batches, dtype=torch.int32, device=device)

        input_buffers['q_start_loc'] = input_buffers['qkv_lens'][0]
        input_buffers['q_seqlens'] = input_buffers['qkv_lens'][1]
        input_buffers['kv_seqlens'] = input_buffers['qkv_lens'][2]
        input_buffers['qkv_seqlens'] = input_buffers['qkv_lens'][1:]
        input_buffers['local_adapter_ids'] = torch.zeros(max_batches, dtype=torch.int64, device=device)

        input_buffers['cu_seqlens'] = torch.zeros(2, max_batches + 1, dtype=torch.int32, device=device)
        input_buffers['cu_seqlens_q'] = input_buffers['cu_seqlens'][0]
        input_buffers['cu_seqlens_k'] = input_buffers['cu_seqlens'][1]

        dcp_world_size, _ = get_dcp_world_rank()
        if dcp_world_size > 1:
            input_buffers['dcp_local_kv_seqlens'] = torch.zeros(
                max_batches, dtype=torch.int32, device=device)

        if graph_meta.step_meta_plan is not None:
            step_ctx = get_step_ctx_manager().current_context()
            graph_meta.step_meta_buffers = graph_meta.step_meta_plan.make_cudagraph_buffers(
                graph_meta, input_buffers, step_ctx)

        # Compatibility path for backends that reuse CUDAGraphRunner without
        # installing the CUDA implementation-derived metadata plan.
        elif (graph_meta.use_flash_mla is True
              and (graph_meta.use_mla_fp8_cache or graph_meta.mla_index_topk is None)):
            from lmdeploy.pytorch.backends.cuda.attention.mla import build_flash_mla_graph_metadata

            step_ctx = get_step_ctx_manager().current_context()
            metadata = build_flash_mla_graph_metadata(
                step_ctx,
                torch.ones(max_batches, dtype=torch.int32, device=device),
                decoding_query_len=decode_query_len,
            )
            input_buffers['tile_scheduler_metadata'] = metadata.tile_scheduler_metadata
            input_buffers['num_splits'] = metadata.num_splits

        # use fa3 decode kernel for spec decode
        elif graph_meta.use_fa3_decoding is True:
            max_seqlen_k = graph_meta.num_blocks * graph_meta.block_size
            input_buffers['scheduler_metadata'] = self.update_meta_flashattn(graph_meta.max_batchs,
                                                                             graph_meta.decode_query_len,
                                                                             block_size=graph_meta.block_size,
                                                                             max_seqlen_k=max_seqlen_k,
                                                                             cache_seqlens=input_buffers['kv_seqlens'])

        # mrope
        if graph_meta.use_mrope:
            input_buffers['mrope_position_ids'] = torch.zeros(3, max_tokens, dtype=torch.int64, device=device)

        context = get_step_ctx_manager().current_context()
        compact = None if context is None else context.ssm_state_meta
        state_batches = max_batches
        if context is not None and context.packed_q_lengths is not None:
            # Attention has one row per query. Recurrent banks and KPool
            # rings remain request-local even as the admission vector changes.
            state_batches = graph_meta.packed_state_batches
            if state_batches is None or not context.packed_q_lengths.numel() <= state_batches <= max_batches:
                raise ValueError('Packed graph capacity cannot hold the requested recurrent states.')
            decode_query_len = compact.output_state_ids.size(1)
            input_buffers['packed_q_lengths'] = torch.zeros(state_batches, dtype=torch.long, device=device)
        if compact is not None:
            if not graph_meta.is_ssm or not context.is_decoding:
                raise ValueError('Compact full-graph buffers require stateful decode.')
            graph_meta.ssm_state_id_buffers = SSMStateMetadata(
                torch.full((state_batches, compact.state_ids.shape[1]), -1, dtype=torch.int64, device=device),
                torch.full((state_batches,), -1, dtype=torch.int64, device=device),
                torch.full((state_batches, decode_query_len), -1, dtype=torch.int64, device=device))

        # ssm
        if graph_meta.is_ssm:
            state_ids = torch.full((state_batches, ), -1, dtype=torch.int64, device=device)
            input_buffers['state_ids'] = state_ids
            if graph_meta.needs_replayssm_force_flush:
                # This buffer must exist even when dummy capture has no save
                # plan. Its presence captures the force-flush kernel branch;
                # replay only changes the values, never the address.
                input_buffers['replayssm_force_flush'] = torch.zeros(
                    max_batches, dtype=torch.bool, device=device)

        return input_buffers

    @record_function('fill_buffers_cudagraph')
    def fill_buffers_cudagraph(self, graph_meta: CudaGraphMeta, input_ids: Tensor, position_ids: Tensor,
                               past_key_values: list[list[torch.Tensor]], attn_metadata: Any, inputs_embeds: Tensor,
                               *, decode_staging=None, paged_blocks: bool = True, **kwargs) -> dict[str, Tensor]:
        """Fill cudagraph buffers from forward inputs."""
        if is_ascend():
            from lmdeploy.pytorch.backends.ascend.graph_runner import fill_buffers_cudagraph
            return fill_buffers_cudagraph(
                self, graph_meta, input_ids, position_ids, past_key_values, attn_metadata, inputs_embeds, **kwargs)

        context = get_step_ctx_manager().current_context()
        compact = None if context is None else context.ssm_state_meta
        if (compact is None) != (graph_meta.ssm_state_id_buffers is None):
            raise ValueError('Compact state mode changed without resetting the CUDA graph runner.')
        if compact is not None:
            from lmdeploy.pytorch.kernels.cuda.compact_state import stage_compact_state_ids
            stage_compact_state_ids(compact, graph_meta.ssm_state_id_buffers)
        if 'packed_q_lengths' in graph_meta.input_buffers:
            lengths = context.packed_q_lengths
            buffer = graph_meta.input_buffers['packed_q_lengths']
            buffer[:len(lengths)].copy_(lengths)
            buffer[len(lengths):].zero_()

        block_offsets: Tensor = attn_metadata.block_offsets
        q_start_loc: Tensor = attn_metadata.q_start_loc
        q_seqlens: Tensor = attn_metadata.q_seqlens
        kv_seqlens: Tensor = attn_metadata.kv_seqlens
        input_buffers: BuffType = graph_meta.input_buffers

        num_tokens = input_ids.size(-1)
        decode_query_len = graph_meta.decode_query_len
        dcp_world_size, dcp_rank = get_dcp_world_rank()
        graph_input_ids = input_buffers['input_ids']
        staging_kwargs = {}
        if decode_staging is None:
            # Random padding balances MoE routing on the generic path.
            if num_tokens < graph_input_ids.size(-1):
                graph_input_ids[:, num_tokens:].random_(0, graph_meta.vocab_size)
            fill = _get_fill_graph_common_inputs()
        else:
            fill = decode_staging
            mode, start, prev, key = (graph_meta.block_copy_plan(context, block_offsets)
                                      if paged_blocks else (0, 0, 0, None))
            graph_meta.block_table_key = None
            staging_kwargs = dict(block_copy_mode=mode, copy_col_start=start, prev_num_blocks=prev,
                                  vocab_size=graph_meta.vocab_size)
            if graph_meta.is_ssm:
                staging_kwargs.update(state_ids=kwargs['state_ids'], static_state_ids=input_buffers['state_ids'])
        fill(
            input_ids,
            position_ids,
            block_offsets,
            q_start_loc,
            q_seqlens,
            kv_seqlens,
            graph_input_ids,
            input_buffers['position_ids'],
            input_buffers['block_offsets'],
            input_buffers['qkv_lens'],
            input_buffers['cu_seqlens'],
            decode_query_len,
            dcp_local_kv_seqlens=input_buffers.get('dcp_local_kv_seqlens'),
            dcp_size=dcp_world_size,
            dcp_rank=dcp_rank,
            **staging_kwargs,
        )
        if decode_staging is not None:
            graph_meta.block_table_key = key
        if inputs_embeds is not None:
            emb_size = inputs_embeds.size(-1)
            if 'inputs_embeds' not in input_buffers:
                max_num_tokens = input_buffers['input_ids'].size(-1)
                input_buffers['inputs_embeds'] = inputs_embeds.new_zeros(1, max_num_tokens, emb_size)
            input_buffers['inputs_embeds'][:, :num_tokens] = inputs_embeds

        # create inputs
        new_batch_size = input_buffers['block_offsets'].size(0)
        attn_metadata.block_offsets = input_buffers['block_offsets']
        attn_metadata.q_start_loc = input_buffers['q_start_loc']
        attn_metadata.q_seqlens = input_buffers['q_seqlens']
        attn_metadata.kv_seqlens = input_buffers['kv_seqlens']
        attn_metadata.cu_seqlens_q = input_buffers['cu_seqlens_q']
        attn_metadata.cu_seqlens_k = input_buffers['cu_seqlens_k']

        if dcp_world_size > 1:
            attn_metadata.dcp_local_kv_seqlens = input_buffers['dcp_local_kv_seqlens']
        else:
            attn_metadata.dcp_local_kv_seqlens = input_buffers['kv_seqlens']

        if graph_meta.step_meta_plan is not None:
            step_ctx = get_step_ctx_manager().current_context()
            assert graph_meta.step_meta_buffers is not None
            graph_meta.step_meta_plan.fill_cudagraph_buffers(
                graph_meta,
                input_buffers,
                step_ctx,
                graph_meta.step_meta_buffers,
                attn_metadata,
            )

        # Compatibility path for backends that reuse CUDAGraphRunner without
        # installing the CUDA implementation-derived metadata plan.
        elif (graph_meta.use_flash_mla is True
              and (graph_meta.use_mla_fp8_cache or graph_meta.mla_index_topk is None)):
            from lmdeploy.pytorch.backends.cuda.attention.mla import build_flash_mla_graph_metadata

            step_ctx = get_step_ctx_manager().current_context()
            scheduler_buffer = input_buffers['tile_scheduler_metadata']
            # The old API returns tensor metadata that must be refreshed while
            # preserving its CUDA graph address. The new FlashMLASchedMeta API
            # owns and initializes its metadata object on first use.
            if isinstance(scheduler_buffer, torch.Tensor):
                metadata = build_flash_mla_graph_metadata(
                    step_ctx,
                    attn_metadata.kv_seqlens,
                    decoding_query_len=decode_query_len,
                )
                # Keep graph input addresses stable for the old FlashMLA metadata API.
                scheduler_buffer.copy_(metadata.tile_scheduler_metadata)
                input_buffers['num_splits'].copy_(metadata.num_splits)
            attn_metadata.tile_scheduler_metadata = scheduler_buffer
            attn_metadata.num_splits = input_buffers['num_splits']

        # use fa3 decode kernel for spec decode
        elif graph_meta.use_fa3_decoding is True:
            # FA3's mha_fwd internally computes seqlen_k = page_table.size(1) * page_size
            # where page_table is the (padded) block_offsets buffer. We must use
            # graph_meta.num_blocks * graph_meta.block_size to match the buffer shape
            # allocated in make_buffers_cudagraph, not the runtime attn_metadata value.
            max_seqlen_k = graph_meta.num_blocks * graph_meta.block_size
            scheduler_metadata = self.update_meta_flashattn(
                new_batch_size,
                decode_query_len,
                block_size=graph_meta.block_size,
                max_seqlen_k=max_seqlen_k,
                cache_seqlens=input_buffers['kv_seqlens'],
            )
            num_meta = scheduler_metadata.size(0)
            input_buffers['scheduler_metadata'][:num_meta] = scheduler_metadata
            input_buffers['scheduler_metadata'][num_meta:] = 0
            attn_metadata.scheduler_metadata = input_buffers['scheduler_metadata'][:num_meta]

        new_inputs = dict(
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
        )
        new_inputs.update(kwargs)
        if graph_meta.needs_replayssm_force_flush:
            # prepare_inputs_for_generation builds these immutable state views
            # before CUDASingleGraphRunner installs graph buffers on context.
            # Rebind the graph copy so captured layer kernels see the stable
            # force-flush pointer even when dummy capture requested no flush.
            new_inputs['past_key_values'] = _bind_replayssm_force_flush(
                past_key_values, input_buffers['replayssm_force_flush'])

        new_inputs['input_ids'] = input_buffers['input_ids']
        new_inputs['position_ids'] = input_buffers['position_ids']

        if inputs_embeds is not None:
            new_inputs['inputs_embeds'] = input_buffers['inputs_embeds']

        # mrope
        if graph_meta.use_mrope:
            mrope_position_ids = kwargs.get('mrope_position_ids', None)
            if mrope_position_ids is not None:
                input_buffers['mrope_position_ids'][:, :num_tokens] = mrope_position_ids
                new_inputs['mrope_position_ids'] = input_buffers['mrope_position_ids']
            else:
                raise ValueError('MROPE position ids is required for MROPE model.')

        # ssm
        if graph_meta.is_ssm:
            buf_state_ids = input_buffers['state_ids']
            if decode_staging is None:
                state_ids = kwargs['state_ids']
                n_state_ids = state_ids.size(0)
                if n_state_ids < buf_state_ids.size(0):
                    buf_state_ids[n_state_ids:].fill_(-1)
                buf_state_ids[:n_state_ids].copy_(state_ids)
            new_inputs['state_ids'] = buf_state_ids

        return new_inputs

    def update_context_cudagraph(self, graph_meta: CudaGraphMeta, context: StepContext):
        """Update step context with input buffers."""
        if is_ascend():
            from lmdeploy.pytorch.backends.ascend.graph_runner import update_context_cudagraph
            return update_context_cudagraph(self, graph_meta, context)
        input_buffers = graph_meta.input_buffers
        local_adapter_ids = context.local_adapter_ids
        if local_adapter_ids is not None:
            buf_adapter_ids = input_buffers['local_adapter_ids']
            batch_size = local_adapter_ids.size(0)
            if buf_adapter_ids.data_ptr() != local_adapter_ids.data_ptr():
                if batch_size < buf_adapter_ids.size(0):
                    buf_adapter_ids[batch_size:].fill_(0)
                buf_adapter_ids[:batch_size].copy_(local_adapter_ids)
            context.local_adapter_ids = buf_adapter_ids
        context.q_seqlens = input_buffers['q_seqlens']
        context.kv_seqlens = input_buffers['kv_seqlens']
        context.q_start_loc = input_buffers['q_start_loc']
        context.block_offsets = input_buffers['block_offsets']

        # mrope
        if graph_meta.use_mrope:
            context.mrope_position_ids = input_buffers['mrope_position_ids']

        # ssm
        if graph_meta.is_ssm:
            context.state_offsets = input_buffers['state_ids']
            if graph_meta.needs_replayssm_force_flush:
                runtime_force_flush = context.replayssm_force_flush
                force_flush = input_buffers['replayssm_force_flush']
                if runtime_force_flush is None:
                    force_flush.fill_(False)
                else:
                    n_flush = runtime_force_flush.size(0)
                    if n_flush < force_flush.size(0):
                        force_flush[n_flush:].fill_(False)
                    force_flush[:n_flush].copy_(runtime_force_flush)
                context.replayssm_force_flush = force_flush
        if graph_meta.ssm_state_id_buffers is not None:
            context.ssm_state_meta = graph_meta.ssm_state_id_buffers
        if 'packed_q_lengths' in input_buffers:
            context.packed_q_lengths = input_buffers['packed_q_lengths']

    def get_outputs_cudagraph(self, output_buffers: dict[str, torch.Tensor], input_ids: Tensor, **kwargs):
        """Get outputs from buffers."""
        num_tokens = input_ids.size(-1)
        outputs = dict()
        outputs['hidden_states'] = output_buffers['hidden_states'][:, :num_tokens]
        if output_buffers.get('all_routed_experts', None) is not None:
            outputs['all_routed_experts'] = output_buffers['all_routed_experts'][:num_tokens, ...].clone()
        return outputs


class PiecewiseCudaGraphMixin(CudaGraphMixin):
    """Opt a standard decoder model into the shared piecewise graph path.

    Models using this mixin must expose the conventional decoder forward inputs, an input embedding, and the existing
    CUDA graph output-buffer contract. Selected CUDA operators own any required eager boundaries.
    """
