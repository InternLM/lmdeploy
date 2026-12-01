# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING

import torch

from .mla import FlashMLAAttentionMetaBuilder, FlashMLAAttentionMetadata
from .sparse_mla import FlashMLASparseImpl

if TYPE_CHECKING:
    from lmdeploy.pytorch.kernels.cuda.flashinfer_sparse_mla import FlashInferSparsePlan


@dataclass
class FlashInferSparseMetadata(FlashMLAAttentionMetadata):
    graph_owned: bool = False
    plans: dict[tuple, 'FlashInferSparsePlan'] = field(default_factory=dict)


@dataclass(frozen=True)
class FlashInferSparseMetaBuilder(FlashMLAAttentionMetaBuilder):
    scale: float = 1.0

    @property
    def key(self):
        return (*super().key, self.scale)

    def build(self, step_context, sequence_metadata):
        if step_context.is_decoding and not step_context.model_config.use_mla_fp8_cache:
            return FlashInferSparseMetadata()
        return super().build(step_context, sequence_metadata)

    def make_cudagraph_buffer(self, graph_meta, input_buffers, step_context):
        if not step_context.model_config.use_mla_fp8_cache:
            return FlashInferSparseMetadata(graph_owned=True)
        return super().make_cudagraph_buffer(graph_meta, input_buffers, step_context)


class FlashInferSparseMLAImpl(FlashMLASparseImpl):
    """Select FA3 for Hopper BF16 latent decode and FlashMLA for other
    paths."""

    @cached_property
    def _eager_plan_for(self):
        from lmdeploy.pytorch.kernels.cuda.flashinfer_sparse_mla import FlashInferSparsePlan

        # Bound residency across streams as well as shapes: each plan owns a
        # mutable slot/work buffer and a 128 MiB floating workspace.
        @lru_cache(maxsize=2)
        def get_plan(shape, stream):
            return FlashInferSparsePlan(*shape)

        return get_plan

    def get_step_metadata_provider(self):
        provider = super().get_step_metadata_provider()
        return FlashInferSparseMetaBuilder(self.num_heads, provider.index_topk, self.scale)

    def _decoding_sparse_bf16(self, query, k_cache, nsa_indices, attn_metadata,
                              return_lse=False, topk_length=None):
        rows, heads, dim = query.shape
        table = attn_metadata.block_offsets
        group = self._step_meta_group
        meta = attn_metadata.kernel_metadata[group] if group is not None and attn_metadata.kernel_metadata else None
        if (not isinstance(meta, FlashInferSparseMetadata) or return_lse or topk_length is not None
                or self.dcp_world_size != 1 or dim not in (512, 576) or k_cache.shape[-2:] != (1, dim)
                or query.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16
                or query.stride(-1) != 1 or k_cache.stride(-1) != 1 or k_cache.stride(0) % k_cache.stride(1)
                or not query.is_cuda or torch.version.cuda is None
                or torch.cuda.get_device_capability(query.device)[0] != 9
                or nsa_indices.ndim != 2 or nsa_indices.size(0) != rows or not 0 < nsa_indices.size(1) <= 8192
                or not rows or not table.size(0) or rows % table.size(0)):
            return super()._decoding_sparse_bf16(query, k_cache, nsa_indices, attn_metadata,
                                                 return_lse=return_lse, topk_length=topk_length)
        from lmdeploy.pytorch.kernels.cuda.flashinfer_sparse_mla import FlashInferSparsePlan

        width = nsa_indices.size(1)
        shape = (query.device, rows, heads, width, dim - 512, self.scale)
        stream = None if meta.graph_owned else torch.cuda.current_stream(query.device).cuda_stream
        key = (shape, stream)
        plan = meta.plans.get(key)
        if plan is None:
            # Captured graphs own stable addresses for their entire lifetime.
            plan = FlashInferSparsePlan(*shape) if meta.graph_owned else self._eager_plan_for(shape, stream)
            meta.plans[key] = plan
        return plan.forward(query, k_cache, nsa_indices, table, rows // table.size(0),
                            k_cache.stride(0) // k_cache.stride(1))
