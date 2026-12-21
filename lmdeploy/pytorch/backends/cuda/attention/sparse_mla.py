# Copyright (c) OpenMMLab. All rights reserved.

import functools
import inspect

import torch

from lmdeploy.pytorch import envs
from lmdeploy.utils import get_logger

from ..warmup_manager import WarmupMeta, get_warmup_manager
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
        if q_seqlens.dtype != torch.int64:
            q_seqlens = q_seqlens.to(torch.int64)
        if cu_seqlens_k.dtype != torch.int32:
            cu_seqlens_k = cu_seqlens_k.to(torch.int32)
        if self._map_prefill_func is None:
            self._map_prefill_func = _try_dynamic_compile(self._map_flat_prefill_impl,
                                                          indices, q_seqlens, cu_seqlens_k, index_alignment)
        return self._map_prefill_func(indices, q_seqlens, cu_seqlens_k, index_alignment)

    @staticmethod
    @functools.cache
    def build():
        """Return the process-local mapper shared by all DSA layers."""
        return FlashMLAIndexMapper()


class _FlashMLAPrefillIndexMapperWarmup:
    """Pre-compile sparse prefill index remapping across 0/1 and batched shapes.

    ``FlashMLAIndexMapper._map_flat_prefill_impl`` branches on
    ``q_seqlens.numel() == 1`` and Dynamo ``dynamic=True`` additionally
    specializes ``num_tokens == 1``. Warming all three shape regimes during
    startup avoids late single-rank recompilation during DP/EP serving.
    """

    def __init__(self, index_width: int, index_alignment: int) -> None:
        self.index_width = index_width
        self.index_alignment = index_alignment

    @torch.inference_mode()
    def warmup(self, warmup_meta: WarmupMeta, *, device: torch.device | str | None = None) -> None:
        del warmup_meta
        if device is None:
            if not torch.cuda.is_available():
                return
            device = torch.device('cuda', torch.cuda.current_device())
        mapper = FlashMLAIndexMapper.build()
        # Match production int64 q_seqlens from CudaSequenceMetadata. Keep
        # cu_seqlens_k at storage_offset=0 so Dynamo duck-sizing does not lock
        # storage_offset == size(0); this serves both sliced production
        # cu_seqlens_k (offset=B+1) and fresh tensors with zero recompiles.
        # Distinct dims in the multi-request case (rows=5, batch=2, cu_len=3)
        # prevent accidental cross-tensor equality guards.
        regimes = (
            (1, (1, ), (0, 4)),
            (4, (4, ), (0, 8)),
            (5, (2, 3), (0, 4, 9)),
        )
        for rows, q_lens, cu_k in regimes:
            indices = torch.zeros((rows, self.index_width), device=device, dtype=torch.int32)
            q_seqlens = torch.tensor(q_lens, device=device, dtype=torch.int64)
            cu_seqlens_k = torch.tensor(cu_k, device=device, dtype=torch.int32)
            mapper.map_flat_prefill(indices, q_seqlens, cu_seqlens_k, index_alignment=self.index_alignment)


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
    _PREFILL_INDEX_ALIGNMENT = _MLA_INDEX_ALIGNMENT
    _BF16_CACHE_INDEX_STRIDE = 64

    def __init__(self, mla_index_topk: int, mla_index_tail: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.mla_index_topk = mla_index_topk
        self.mla_index_tail = mla_index_tail
        self.flash_mla_sparse_fwd = None
        self.index_mapper = FlashMLAIndexMapper.build()
        self._register_prefill_warmup()

    def _register_prefill_warmup(self) -> None:
        index_width = self.mla_index_topk + self.mla_index_tail
        if index_width <= 0:
            return
        alignment = self._PREFILL_INDEX_ALIGNMENT
        warmup_mgr = get_warmup_manager()
        key = f'flashmla_index_mapper_prefill_{index_width}_{alignment}'
        if key not in warmup_mgr:
            warmup_mgr[key] = _FlashMLAPrefillIndexMapperWarmup(index_width, alignment).warmup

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
        if not envs.mla_disable_dense_prefill and attn_metadata.max_kv_seqlen <= self.mla_index_topk:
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

    _PREFILL_INDEX_ALIGNMENT = 1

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
    from lmdeploy.pytorch import envs

    if envs.sparse_mla_backend == 'flashinfer':
        from .flashinfer_sparse import FlashInferSparseMLAImpl
        return FlashInferSparseMLAImpl(**kwargs)
    return FlashMLASparseImpl(**kwargs)
