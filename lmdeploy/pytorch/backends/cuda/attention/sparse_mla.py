# Copyright (c) OpenMMLab. All rights reserved.

import functools
import inspect

import torch

from lmdeploy.pytorch import envs
from lmdeploy.utils import get_logger

from ..batch_invariant import allow_dense_dsa_prefill, is_batch_invariant_policy_enabled
from .default import TritonAttentionMetadata
from .mla import FlashMLAAttentionMetaBuilder, FlashMLAImpl

logger = get_logger('lmdeploy')


@functools.cache
def _supports_topk_length(sparse_fwd):
    # Older FlashMLA wheels expose only the fixed-width sparse forward ABI.
    try:
        return 'topk_length' in inspect.signature(sparse_fwd).parameters
    except (TypeError, ValueError):
        return False


def _try_dynamic_compile(func, *args, **kwargs):
    """Try compile."""
    try:
        compiled_func = torch.compile(func, dynamic=True)
        compiled_func(*args, **kwargs)
        return compiled_func
    except Exception:
        return func


class FlashMLAIndexMapper:
    """Map logical DSA top-k indices to FlashMLA storage indices."""

    def __init__(self):
        self._map_decode_funcs = dict()
        self._map_prefill_func = None

    def _map_decode_impl(self, indices: torch.Tensor, block_offsets: torch.Tensor,
                         block_size: int, block_stride: int, token_stride: int,
                         index_stride: int, expand_block_offsets: bool) -> torch.Tensor:
        """Map logical decode indices to the selected cache layout."""
        batch_size = block_offsets.size(0)
        query_len = indices.size(0) // batch_size
        if expand_block_offsets:
            block_offsets = block_offsets[:, None, :].expand(-1, query_len, -1).flatten(0, 1)
        block_ids = indices // block_size
        block_ids = block_ids.clamp_min(0)
        block_ids = block_offsets.gather(1, block_ids)
        block_remain = indices % block_size
        mapped_indices = (block_ids * block_stride + block_remain * token_stride) // index_stride
        mapped_indices[indices < 0] = -1
        return mapped_indices.unflatten(0, (batch_size, query_len))

    def _map_decode(self, indices: torch.Tensor, block_offsets: torch.Tensor,
                    max_q_seqlen: int, block_size: int, block_stride: int,
                    token_stride: int, index_stride: int) -> torch.Tensor:
        """Dispatch a cached specialization for one decode layout."""
        expand_block_offsets = max_q_seqlen != 1
        key = (expand_block_offsets, block_size, block_stride, token_stride, index_stride)
        args = (indices, block_offsets, block_size, block_stride, token_stride,
                index_stride, expand_block_offsets)
        func = self._map_decode_funcs.get(key)
        if func is None:
            func = _try_dynamic_compile(self._map_decode_impl, *args)
            self._map_decode_funcs[key] = func
        return func(*args)

    def map_paged_decode(self, indices: torch.Tensor, block_offsets: torch.Tensor,
                         max_q_seqlen: int, block_size: int) -> torch.Tensor:
        """Map logical indices to paged-cache token offsets."""
        return self._map_decode(indices, block_offsets, max_q_seqlen, block_size,
                                block_stride=block_size, token_stride=1, index_stride=1)

    def map_strided_decode(self, indices: torch.Tensor, block_offsets: torch.Tensor,
                           max_q_seqlen: int, block_size: int, block_stride: int,
                           token_stride: int, index_stride: int) -> torch.Tensor:
        """Map logical indices to aligned offsets in a strided cache view."""
        return self._map_decode(indices, block_offsets, max_q_seqlen, block_size,
                                block_stride, token_stride, index_stride)

    def _map_flat_prefill_impl(self, indices: torch.Tensor, q_seqlens: torch.Tensor,
                               cu_seqlens_k: torch.Tensor, index_alignment: int = 1):
        """Map request-local prefill indices into the flattened KV buffer."""
        num_tokens = indices.size(0)
        if q_seqlens.numel() == 1:
            kv_offsets = cu_seqlens_k[:1]
        else:
            kv_offsets = torch.repeat_interleave(cu_seqlens_k[:-1], q_seqlens, output_size=num_tokens)
        indices = torch.where(indices < 0, -1, indices + kv_offsets[:, None])
        # Compile remapping and the sparse kernel's index-tile padding together.
        padding = -indices.size(-1) % index_alignment
        if padding:
            indices = torch.nn.functional.pad(indices, (0, padding), value=-1)
        return indices[:, None]

    def map_flat_prefill(self, indices: torch.Tensor, q_seqlens: torch.Tensor,
                         cu_seqlens_k: torch.Tensor, index_alignment: int = 1):
        """Map request-local prefill indices into the flattened KV buffer."""
        if self._map_prefill_func is None:
            self._map_prefill_func = _try_dynamic_compile(self._map_flat_prefill_impl,
                                                          indices, q_seqlens, cu_seqlens_k, index_alignment)
        return self._map_prefill_func(indices, q_seqlens, cu_seqlens_k, index_alignment)

    @staticmethod
    @functools.cache
    def build():
        """Return the process-local mapper shared by all DSA layers."""
        return FlashMLAIndexMapper()


class FlashMLASparseImpl(FlashMLAImpl):
    """Sparse DSA attention using FlashMLA kernels.

    Prefill: dense MLA when top-k covers the sequence (unless the dense-prefill
    shortcut is disabled); otherwise
    ``flash_mla_sparse_fwd`` over flattened BF16 KV.
    Decode: ``flash_mla_sparse_fwd`` over a zero-copy BF16 cache view, or
    ``flash_mla_with_kvcache`` over the packed FP8 cache.
    """

    _MLA_HEAD_ALIGNMENT = 64
    _MLA_INDEX_ALIGNMENT = 128
    _BF16_CACHE_INDEX_STRIDE = 64

    def __init__(self, mla_index_topk: int, mla_index_tail: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.mla_index_topk = mla_index_topk
        self.mla_index_tail = mla_index_tail
        self._bi_fp8_sched_cache: dict = {}
        self.flash_mla_sparse_fwd = None
        self.index_mapper = FlashMLAIndexMapper.build()

    def get_step_metadata_provider(self):
        """Describe metadata required by sparse FlashMLA."""
        index_width = self.mla_index_topk + self.mla_index_tail
        # The FP8 paged kernel consumes 64-entry tiles, including any KPool tail.
        index_width = (index_width + 63) // 64 * 64
        return FlashMLAAttentionMetaBuilder(num_attention_heads=self.num_heads,
                                            index_topk=index_width)

    def _get_flash_mla_sparse_fwd(self):
        if self.flash_mla_sparse_fwd is not None:
            return self.flash_mla_sparse_fwd

        try:
            import flash_mla
            self.flash_mla_sparse_fwd = flash_mla.flash_mla_sparse_fwd
            return self.flash_mla_sparse_fwd
        except Exception:
            logger.exception('Can not import flash_mla_sparse_fwd from flash_mla.')

    def _flash_mla_sparse_forward(
            self, query: torch.Tensor, indexed_kv: torch.Tensor,
            indices: torch.Tensor, return_lse: bool = False,
            topk_length: torch.Tensor = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run sparse FlashMLA over index-addressable BF16 KV storage."""
        flash_mla_sparse_fwd = self._get_flash_mla_sparse_fwd()
        num_q_heads = query.size(1)
        pad_heads = -num_q_heads % self._MLA_HEAD_ALIGNMENT
        if pad_heads:
            query = torch.nn.functional.pad(query, (0, 0, 0, pad_heads))

        # FlashMLA processes two 64-entry top-k tiles at a time. Models such
        # as GLM can append live KPool tail indices beyond the selected top-k;
        # retain them and mark only the extra alignment slots as invalid.
        pad_indices = -indices.size(-1) % self._MLA_INDEX_ALIGNMENT
        if pad_indices:
            indices = torch.nn.functional.pad(indices, (0, pad_indices), value=-1)

        flash_kwargs = dict(sm_scale=self.scale)
        if topk_length is not None:
            flash_kwargs['topk_length'] = topk_length
        results = flash_mla_sparse_fwd(query, indexed_kv, indices,
                                       **flash_kwargs)
        attn_output = results[0]
        attn_output = attn_output[:, :num_q_heads]
        if return_lse:
            softmax_lse = results[2]
            if softmax_lse.dim() == 3 and softmax_lse.size(-1) == 1:
                softmax_lse = softmax_lse.squeeze(-1)
            return attn_output, softmax_lse[:, :num_q_heads]
        return attn_output

    def _prefill_sparse(self, query: torch.Tensor, flatten_k: torch.Tensor,
                        nsa_indices: torch.Tensor,
                        attn_metadata: TritonAttentionMetadata) -> torch.Tensor:
        """Run sparse prefill over flattened BF16 KV."""
        indices = self.index_mapper.map_flat_prefill(nsa_indices,
                                                     attn_metadata.q_seqlens,
                                                     attn_metadata.cu_seqlens_k, index_alignment=128)
        lengths = getattr(attn_metadata, 'sparse_valid_lengths', None)
        if (lengths is not None and self.dcp_world_size == 1
                and _supports_topk_length(self._get_flash_mla_sparse_fwd())):
            return self._flash_mla_sparse_forward(query, flatten_k, indices, topk_length=lengths[:query.size(0)])
        return self._flash_mla_sparse_forward(query, flatten_k, indices)

    def _prefill_sparse_partition(
            self, query: torch.Tensor, flatten_k: torch.Tensor,
            indices: torch.Tensor, valid_counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one sparse partition and sanitize its LSE for merging."""
        from lmdeploy.pytorch.kernels.cuda.dcp import sanitize_dcp_lse

        output, lse = self._flash_mla_sparse_forward(query,
                                                     flatten_k,
                                                     indices,
                                                     return_lse=True,
                                                     topk_length=valid_counts)
        # The merge ignores zero-weight outputs, including NaNs from
        # empty partitions. Only their LSE needs to be neutralized here.
        return output, sanitize_dcp_lse(lse, valid_counts)

    def _prefill_sparse_dcp(
        self,
        query: torch.Tensor,
        current_key: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        nsa_indices: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        k_scales_zeros: torch.Tensor = None,
        v_scales_zeros: torch.Tensor = None,
    ) -> torch.Tensor:
        """Run sparse prefill over bounded current and cached partitions."""
        from lmdeploy.pytorch.kernels.cuda.dcp import map_and_compact_dcp_prefill_indices, merge_attention_states

        prefix_lens = attn_metadata.kv_seqlens - attn_metadata.q_seqlens
        current_indices, current_counts = map_and_compact_dcp_prefill_indices(
            nsa_indices,
            request_ids=attn_metadata.dcp_prefill_request_ids,
            partition_starts=prefix_lens,
            partition_cu_lens=attn_metadata.cu_seqlens_q,
        )
        output, output_lse = self._prefill_sparse_partition(
            query, current_key, current_indices, current_counts)

        for chunk in attn_metadata.dcp_prefix_chunks:
            context_k, context_cu_lens = self._gather_dcp_prefix_chunk(
                k_cache,
                v_cache,
                attn_metadata,
                chunk,
                out_dtype=query.dtype,
                k_scales_zeros=k_scales_zeros,
                v_scales_zeros=v_scales_zeros,
            )
            context_indices, context_counts = map_and_compact_dcp_prefill_indices(
                nsa_indices,
                request_ids=attn_metadata.dcp_prefill_request_ids,
                partition_starts=chunk.start,
                partition_cu_lens=context_cu_lens,
            )
            context_output, context_lse = self._prefill_sparse_partition(
                query, context_k, context_indices, context_counts)
            output, output_lse = merge_attention_states(
                output, output_lse, context_output, context_lse)
            del context_k, context_indices, context_output, context_lse
        return output

    def _decoding_sparse_bf16(
            self, query: torch.Tensor, k_cache: torch.Tensor,
            nsa_indices: torch.Tensor,
            attn_metadata: TritonAttentionMetadata,
            return_lse: bool = False, topk_length: torch.Tensor = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run sparse decode over a zero-copy BF16 paged-cache view."""
        assert query.dtype == torch.bfloat16, 'BF16 sparse MLA requires a bfloat16 query'
        assert k_cache.dtype == torch.bfloat16, 'BF16 sparse MLA requires a bfloat16 KV cache'
        block_size = k_cache.size(1)
        max_q_seqlen = self._get_max_q_seqlen(query, attn_metadata)

        # Expose the paged cache in FlashMLA's aligned addressing units without
        # copying its full capacity.
        index_stride = self._BF16_CACHE_INDEX_STRIDE
        block_stride, token_stride = k_cache.stride()[:2]
        last_token_offset = ((k_cache.size(0) - 1) * block_stride
                             + (block_size - 1) * token_stride)
        storage_rows = last_token_offset // index_stride + 1
        storage_k = k_cache.as_strided((storage_rows, *k_cache.shape[2:]),
                                       (index_stride, *k_cache.stride()[2:]))
        if (topk_length is None and nsa_indices.ndim == 2 and 0 < nsa_indices.size(1) <= 8192
                and query.size(0) and attn_metadata.block_offsets.size(0) and query.is_cuda
                and torch.version.cuda is not None and torch.cuda.get_device_capability(query.device)[0] == 9
                and _supports_topk_length(self._get_flash_mla_sparse_fwd())):
            from lmdeploy.pytorch.kernels.cuda.sparse_mla_indices import map_sparse_prefix

            indices, lengths = map_sparse_prefix(nsa_indices, attn_metadata.block_offsets, block_size,
                                                 block_stride, token_stride, index_stride, self._MLA_INDEX_ALIGNMENT)
            return self._flash_mla_sparse_forward(query, storage_k, indices, return_lse=return_lse, topk_length=lengths)
        indices = self.index_mapper.map_strided_decode(
            nsa_indices,
            attn_metadata.block_offsets,
            max_q_seqlen,
            block_size,
            block_stride,
            token_stride,
            index_stride,
        )
        indices = indices.flatten(0, 1)[:, None]
        return self._flash_mla_sparse_forward(query,
                                              storage_k,
                                              indices,
                                              return_lse=return_lse,
                                              topk_length=topk_length)

    @staticmethod
    def _plan_bi_fp8_s2_chunks(batch_size: int, num_sm_parts: int) -> list[int]:
        """Plan batch chunks <= num_sm_parts - 1 for packed FIXED_SPLIT=2."""
        max_b = max(num_sm_parts - 1, 1)
        if batch_size <= max_b:
            return [batch_size]
        half = num_sm_parts // 2
        if half >= 1 and batch_size <= 2 * half:
            # Two unpacked chunks (<= half each) avoid packed-SM overhead.
            return [half, batch_size - half]
        chunks = []
        rem = batch_size
        while rem > max_b:
            if half >= 1 and rem <= max_b + half:
                chunks.append(rem - half)
                chunks.append(half)
                rem = 0
                break
            chunks.append(max_b)
            rem -= max_b
        if rem > 0:
            chunks.append(rem)
        return chunks

    def _get_bi_fp8_sched_meta(
            self, sched_template, batch_size: int, max_q_seqlen: int,
            num_heads: int, block_size: int, topk: int, device: torch.device,
            fixed_splits: int = 2):
        """Build & cache a batch-invariant FlashMLASchedMeta.

        When fixed_splits == 2 (total_blks >= 2), every request executes the
        exact same two KV splits [0, mid) and [mid, total_blks) regardless of
        batch_size or max_q_seqlen:
          - 2 * batch_size <= num_sm_parts: 2 dedicated SM parts per request
            (low-concurrency fast path, ~64 us on H200).
          - num_sm_parts // 2 < batch_size <= num_sm_parts - 1: adjacent pairs
            (req b-1 split 1, req b split 0) are packed into batch_size + 1 SM
            parts in a single kernel launch.
        When fixed_splits == 1 (e.g. topk == 64 where total_blks < 2), each
        request runs as one unsplit [0, total_blks) chunk.
        """
        key = (batch_size, max_q_seqlen, num_heads, block_size, topk, fixed_splits, device)
        cached = self._bi_fp8_sched_cache.get(key)
        if cached is not None:
            return cached
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        head_groups = num_heads // self._MLA_HEAD_ALIGNMENT
        if head_groups <= 0 or max_q_seqlen <= 0:
            return None
        num_sm_parts = sm_count // (head_groups * max_q_seqlen)
        if num_sm_parts <= 0:
            return None
        total_blks = topk // 64
        meta = torch.zeros((num_sm_parts, 8), dtype=torch.int32, device=device)
        if fixed_splits == 2:
            mid = total_blks // 2
            if mid < 1 or total_blks - mid < 1 or num_sm_parts < 2 or batch_size > num_sm_parts - 1:
                return None
            num_splits = torch.arange(0, 2 * batch_size + 1, 2, dtype=torch.int32, device=device)
            if 2 * batch_size <= num_sm_parts:
                b_idx = torch.arange(batch_size, dtype=torch.int32, device=device)
                meta[0:2 * batch_size:2, 0] = b_idx
                meta[0:2 * batch_size:2, 1] = b_idx
                meta[0:2 * batch_size:2, 2] = 0
                meta[0:2 * batch_size:2, 3] = mid
                meta[0:2 * batch_size:2, 4] = 0
                meta[0:2 * batch_size:2, 5] = 1
                meta[0:2 * batch_size:2, 6] = 1
                meta[1:2 * batch_size:2, 0] = b_idx
                meta[1:2 * batch_size:2, 1] = b_idx
                meta[1:2 * batch_size:2, 2] = mid
                meta[1:2 * batch_size:2, 3] = total_blks
                meta[1:2 * batch_size:2, 4] = 1
                meta[1:2 * batch_size:2, 5] = 1
                meta[1:2 * batch_size:2, 6] = 1
                active = 2 * batch_size
            else:
                meta[0, 0] = 0
                meta[0, 1] = 0
                meta[0, 2] = 0
                meta[0, 3] = mid
                meta[0, 4] = 0
                meta[0, 5] = 1
                meta[0, 6] = 1
                b_idx = torch.arange(1, batch_size, dtype=torch.int32, device=device)
                meta[1:batch_size, 0] = b_idx - 1
                meta[1:batch_size, 1] = b_idx
                meta[1:batch_size, 2] = mid
                meta[1:batch_size, 3] = mid
                meta[1:batch_size, 4] = 1
                meta[1:batch_size, 5] = 1
                meta[1:batch_size, 6] = 1
                meta[batch_size, 0] = batch_size - 1
                meta[batch_size, 1] = batch_size - 1
                meta[batch_size, 2] = mid
                meta[batch_size, 3] = total_blks
                meta[batch_size, 4] = 1
                meta[batch_size, 5] = 1
                meta[batch_size, 6] = 1
                active = batch_size + 1
        else:
            num_splits = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device)
            active = min(batch_size, num_sm_parts)
            if active > 0:
                base, rem = divmod(batch_size, active)
                cnt = torch.full((active, ), base, dtype=torch.int32, device=device)
                if rem > 0:
                    cnt[:rem] += 1
                ends = torch.cumsum(cnt, dim=0)
                begins = ends - cnt
                meta[:active, 0] = begins
                meta[:active, 1] = ends - 1
                meta[:active, 2] = 0
                meta[:active, 3] = total_blks
        if active < num_sm_parts:
            meta[active:, 0] = batch_size
            meta[active:, 1] = 0
            meta[active:, 2] = max(total_blks - 1, 0)
            meta[active:, 3] = total_blks
        sched_cls = type(sched_template)
        sched = sched_cls()
        sched.have_initialized = True
        sched.config = sched_cls.Config(
            batch_size, max_q_seqlen, num_heads, block_size, 1,
            False, True, topk, None, None,
        )
        sched.tile_scheduler_metadata = meta
        sched.num_splits = num_splits
        self._bi_fp8_sched_cache[key] = sched
        return sched

    def _try_decoding_sparse_fp8_bi_flashmla(
            self, query: torch.Tensor, k_cache: torch.Tensor,
            indices: torch.Tensor, attn_metadata: TritonAttentionMetadata,
            max_q_seqlen: int, return_lse: bool = False):
        """Fast path: native Hopper FP8 FlashMLA with fixed batch-invariant splits."""
        if not query.is_cuda or torch.cuda.get_device_capability(query.device)[0] != 9:
            return None
        scheduler_metadata, _ = self._get_scheduler_metadata(attn_metadata)
        if isinstance(scheduler_metadata, torch.Tensor) or not hasattr(scheduler_metadata, 'have_initialized'):
            return None
        batch_size = attn_metadata.q_seqlens.size(0)
        if batch_size <= 0 or query.size(0) != batch_size * max_q_seqlen:
            return None
        pad_indices = -indices.size(-1) % 64
        topk = indices.size(-1) + pad_indices
        num_q_heads = query.size(1)
        pad_dim = 64 if query.size(-1) == self._MLA_NOPE_SIZE else 0
        pad_heads = -num_q_heads % self._MLA_HEAD_ALIGNMENT
        if pad_dim or pad_heads:
            query = torch.nn.functional.pad(query, (0, pad_dim, 0, pad_heads))
        h_pad = query.size(1)
        sm_count = torch.cuda.get_device_properties(query.device).multi_processor_count
        head_groups = h_pad // self._MLA_HEAD_ALIGNMENT
        if head_groups <= 0 or max_q_seqlen <= 0:
            return None
        num_sm_parts = sm_count // (head_groups * max_q_seqlen)
        if num_sm_parts <= 0:
            return None
        total_blks = topk // 64
        # Fixed split count depends ONLY on topk (never on batch_size or max_q_seqlen)
        # so per-token reductions are 0-bit identical across all batch sizes and sq.
        fixed_splits = 2 if total_blks >= 2 else 1
        if fixed_splits == 2 and num_sm_parts < 2:
            return None
        if pad_indices:
            indices = torch.nn.functional.pad(indices, (0, pad_indices), value=-1)
        q_4d = query.unflatten(0, (batch_size, max_q_seqlen))
        if fixed_splits == 2:
            chunks = self._plan_bi_fp8_s2_chunks(batch_size, num_sm_parts)
        else:
            chunks = [batch_size]
        if len(chunks) == 1:
            bi_sched = self._get_bi_fp8_sched_meta(
                scheduler_metadata, batch_size, max_q_seqlen, h_pad,
                k_cache.size(1), topk, query.device, fixed_splits=fixed_splits,
            )
            if bi_sched is None:
                return None
            attn_output, softmax_lse = self.flash_mla_with_kvcache(
                q_4d,
                k_cache=k_cache,
                block_table=None,
                cache_seqlens=None,
                head_dim_v=self.v_head_size,
                softmax_scale=self.scale,
                tile_scheduler_metadata=bi_sched,
                num_splits=None,
                causal=False,
                is_fp8_kvcache=True,
                indices=indices,
            )
        else:
            scheds = []
            for cb in chunks:
                sc = self._get_bi_fp8_sched_meta(
                    scheduler_metadata, cb, max_q_seqlen, h_pad,
                    k_cache.size(1), topk, query.device, fixed_splits=fixed_splits,
                )
                if sc is None:
                    return None
                scheds.append(sc)
            outs = []
            lses = []
            pos = 0
            for cb, sc in zip(chunks, scheds):
                co, cl = self.flash_mla_with_kvcache(
                    q_4d[pos:pos + cb],
                    k_cache=k_cache,
                    block_table=None,
                    cache_seqlens=None,
                    head_dim_v=self.v_head_size,
                    softmax_scale=self.scale,
                    tile_scheduler_metadata=sc,
                    num_splits=None,
                    causal=False,
                    is_fp8_kvcache=True,
                    indices=indices[pos:pos + cb],
                )
                outs.append(co)
                lses.append(cl)
                pos += cb
            attn_output = torch.cat(outs, dim=0)
            softmax_lse = torch.cat(lses, dim=0)
        attn_output = attn_output[:, :, :num_q_heads].flatten(0, 1)
        if return_lse:
            softmax_lse = softmax_lse[:, :num_q_heads].transpose(1, 2).flatten(0, 1)
            return attn_output, softmax_lse
        return attn_output

    def _decoding_sparse_fp8(
            self, query: torch.Tensor, k_cache: torch.Tensor,
            nsa_indices: torch.Tensor,
            attn_metadata: TritonAttentionMetadata, return_lse: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run sparse decode directly over the packed FP8 paged cache."""
        max_q_seqlen = query.size(0) // attn_metadata.q_seqlens.size(0)
        indices = self.index_mapper.map_paged_decode(
            nsa_indices,
            attn_metadata.block_offsets,
            max_q_seqlen,
            k_cache.size(1),
        )
        if is_batch_invariant_policy_enabled():
            out_bi = self._try_decoding_sparse_fp8_bi_flashmla(
                query, k_cache, indices, attn_metadata, max_q_seqlen, return_lse=return_lse
            )
            if out_bi is not None:
                return out_bi
            from lmdeploy.pytorch.kernels.cuda.sparse_mla_fp8_bi import sparse_mla_fp8_decode_bi
            return sparse_mla_fp8_decode_bi(
                query, k_cache, indices.flatten(0, 1), self.scale, return_lse=return_lse
            )

        pad_indices = -indices.size(-1) % 64
        if pad_indices:
            indices = torch.nn.functional.pad(indices, (0, pad_indices), value=-1)

        num_q_heads = query.size(1)
        # NoPE uses the same 656-byte cache row as DeepSeek. The extra query
        # dimensions multiply its zero BF16 tail; keep the model's scale.
        pad_dim = 64 if query.size(-1) == self._MLA_NOPE_SIZE else 0
        pad_heads = 0
        scheduler_metadata, _ = self._get_scheduler_metadata(attn_metadata)
        if not isinstance(scheduler_metadata, torch.Tensor):
            pad_heads = -num_q_heads % self._MLA_HEAD_ALIGNMENT
        if pad_dim or pad_heads:
            query = torch.nn.functional.pad(query, (0, pad_dim, 0, pad_heads))

        output = self._decoding_paged(query,
                                      k_cache,
                                      attn_metadata,
                                      indices=indices,
                                      causal=False,
                                      return_lse=return_lse)
        if return_lse:
            attn_output, softmax_lse = output
            return attn_output[:, :num_q_heads], softmax_lse[:, :num_q_heads]
        return output[:, :num_q_heads]

    def _decoding_sparse(
            self, query: torch.Tensor, k_cache: torch.Tensor,
            nsa_indices: torch.Tensor, attn_metadata: TritonAttentionMetadata,
            *, return_lse: bool = False, topk_length: torch.Tensor = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Dispatch sparse decode by cache format."""
        if k_cache.dtype == torch.float8_e4m3fn:
            # FP8 masks fixed-width -1 padding but rejects dynamic topk_length.
            return self._decoding_sparse_fp8(
                query, k_cache, nsa_indices, attn_metadata, return_lse=return_lse)
        return self._decoding_sparse_bf16(
            query, k_cache, nsa_indices, attn_metadata,
            return_lse=return_lse, topk_length=topk_length)

    def _forward_decoding(self,
                          query: torch.Tensor,
                          k_cache: torch.Tensor,
                          attn_metadata: TritonAttentionMetadata,
                          nsa_indices: torch.Tensor = None) -> torch.Tensor:
        """Forward pass for sparse MLA decoding."""
        if nsa_indices is None:
            raise RuntimeError('Sparse MLA requires DSA top-k indices.')
        if self.dcp_world_size > 1:
            from lmdeploy.pytorch.kernels.cuda.dcp import filter_and_compact_dcp_indices

            dcp_world_rank = self.dcp_world_size, self.dcp_rank
            local_indices, local_counts = filter_and_compact_dcp_indices(
                nsa_indices, dcp_world_rank=dcp_world_rank)
            query = self.dcp_manager.gather_query(query)
            local_output, local_lse = self._decoding_sparse(
                query, k_cache, local_indices, attn_metadata,
                return_lse=True, topk_length=local_counts)
            return self.dcp_manager.combine(local_output, local_lse, valid_counts=local_counts)
        return self._decoding_sparse(query, k_cache, nsa_indices, attn_metadata)

    def _forward_prefill(self,
                         query: torch.Tensor,
                         k_cache: torch.Tensor,
                         v_cache: torch.Tensor,
                         attn_metadata: TritonAttentionMetadata,
                         nsa_indices: torch.Tensor = None,
                         k_scales_zeros: torch.Tensor = None,
                         v_scales_zeros: torch.Tensor = None,
                         current_key: torch.Tensor = None) -> torch.Tensor:
        """Forward pass for sparse MLA prefill."""
        if (allow_dense_dsa_prefill()
                and attn_metadata.max_kv_seqlen <= self.mla_index_topk):
            # Top-k contains every valid key, so dense attention is equivalent
            # and avoids sparse index mapping and kernel overhead.
            return super()._forward_prefill(query,
                                            k_cache,
                                            v_cache,
                                            attn_metadata,
                                            nsa_indices=None,
                                            k_scales_zeros=k_scales_zeros,
                                            v_scales_zeros=v_scales_zeros,
                                            current_key=current_key)
        if nsa_indices is None:
            raise RuntimeError('Sparse MLA requires DSA top-k indices.')
        if self.dcp_world_size > 1:
            if attn_metadata.dcp_prefix_chunks:
                return self._prefill_sparse_dcp(
                    query,
                    current_key,
                    k_cache,
                    v_cache,
                    nsa_indices,
                    attn_metadata,
                    k_scales_zeros=k_scales_zeros,
                    v_scales_zeros=v_scales_zeros,
                )
            flatten_k = current_key
        else:
            flatten_k, _ = self._flatten_prefill_kv_cache(
                k_cache,
                v_cache,
                attn_metadata,
                out_dtype=query.dtype,
                kv_layout='shd',
                k_scales_zeros=k_scales_zeros,
                v_scales_zeros=v_scales_zeros,
            )
        return self._prefill_sparse(query, flatten_k, nsa_indices, attn_metadata)


class TileLangSparseMLAImpl(FlashMLASparseImpl):
    """XTuner-compatible TileLang SparseMLA for prefill and BF16 decode."""

    def __init__(self, mla_index_topk: int, **kwargs):
        super().__init__(mla_index_topk=mla_index_topk, **kwargs)
        from lmdeploy.pytorch.kernels.cuda.tilelang_sparse_mla import tilelang_sparse_mla_forward
        self._tilelang_sparse_mla_forward = tilelang_sparse_mla_forward

    def _prefill_sparse(self, query: torch.Tensor, flatten_k: torch.Tensor,
                        nsa_indices: torch.Tensor,
                        attn_metadata: TritonAttentionMetadata) -> torch.Tensor:
        """Run the XTuner TileLang kernel over flattened BF16 KV."""
        indices = self.index_mapper.map_flat_prefill(nsa_indices,
                                                     attn_metadata.q_seqlens,
                                                     attn_metadata.cu_seqlens_k)
        return self._tilelang_sparse_mla_forward(query, flatten_k, indices,
                                                 self.scale)

    def _decoding_sparse_bf16(self, query: torch.Tensor, k_cache: torch.Tensor,
                              nsa_indices: torch.Tensor,
                              attn_metadata: TritonAttentionMetadata) -> torch.Tensor:
        """Run decode over a zero-copy flattened BF16 paged-cache view."""
        if query.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16:
            raise RuntimeError('TileLang SparseMLA decode requires a BF16 query and KV cache.')
        block_size = k_cache.size(1)
        max_q_seqlen = self._get_max_q_seqlen(query, attn_metadata)

        # BF16 MLA stores no separate V payload, so physical K blocks are contiguous.
        storage_k = k_cache.view(-1, *k_cache.shape[2:])
        indices = self.index_mapper.map_paged_decode(
            nsa_indices,
            attn_metadata.block_offsets,
            max_q_seqlen,
            block_size,
        )
        indices = indices.flatten(0, 1)[:, None]
        return self._tilelang_sparse_mla_forward(query, storage_k, indices,
                                                 self.scale)

    def _forward_decoding(self, query: torch.Tensor, k_cache: torch.Tensor,
                          attn_metadata: TritonAttentionMetadata,
                          nsa_indices: torch.Tensor = None) -> torch.Tensor:
        """Run TileLang SparseMLA decoding without a FlashMLA fallback."""
        if nsa_indices is None:
            raise RuntimeError('Sparse MLA requires DSA top-k indices.')
        if k_cache.dtype == torch.float8_e4m3fn:
            raise RuntimeError('TileLang SparseMLA decode does not support an FP8 MLA KV cache.')
        return self._decoding_sparse_bf16(query, k_cache, nsa_indices,
                                          attn_metadata)

    def _forward_prefill(self,
                         query: torch.Tensor,
                         k_cache: torch.Tensor,
                         v_cache: torch.Tensor,
                         attn_metadata: TritonAttentionMetadata,
                         nsa_indices: torch.Tensor = None,
                         k_scales_zeros: torch.Tensor = None,
                         v_scales_zeros: torch.Tensor = None,
                         current_key: torch.Tensor = None) -> torch.Tensor:
        """Use TileLang even when top-k covers the complete sequence."""
        if nsa_indices is None:
            raise RuntimeError('TileLang SparseMLA requires DSA top-k indices.')
        flatten_k, _ = self._flatten_prefill_kv_cache(
            k_cache,
            v_cache,
            attn_metadata,
            out_dtype=query.dtype,
            kv_layout='shd',
            k_scales_zeros=k_scales_zeros,
            v_scales_zeros=v_scales_zeros,
        )
        return self._prefill_sparse(query, flatten_k, nsa_indices, attn_metadata)


def build_sparse_decode_impl(**kwargs):
    """Build a FlashMLA-compatible sparse decode implementation."""

    # BI retains its verified FlashMLA path; the FlashInfer opt-in has no BI contract.
    if envs.sparse_mla_backend == 'flashinfer' and not is_batch_invariant_policy_enabled():
        from .flashinfer_sparse import FlashInferSparseMLAImpl
        return FlashInferSparseMLAImpl(**kwargs)
    return FlashMLASparseImpl(**kwargs)
