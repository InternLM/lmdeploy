# Copyright (c) OpenMMLab. All rights reserved.
from lmdeploy.pytorch.kernels.cuda import v41_indexer

from ..indexer import V41IndexerBuildSpec, V41IndexerImpl


class CudaV41IndexerImpl(V41IndexerImpl):

    def __init__(self, spec: V41IndexerBuildSpec):
        self.runner = v41_indexer.V41IndexerRunner(**vars(spec))
        self.get_prefill_tp_shard_spec = self.runner.get_prefill_tp_shard_spec

    @property
    def _tp_shard_allowed(self):
        return self.runner._tp_shard_allowed

    @_tp_shard_allowed.setter
    def _tp_shard_allowed(self, value):
        self.runner._tp_shard_allowed = value

    @property
    def deterministic(self):
        return self.runner.deterministic

    @deterministic.setter
    def deterministic(self, value):
        self.runner.deterministic = value

    def forward(self, q, weights, index_k_cache, meta, candidate_blocks=None, *, pre_sharded=False):
        return self.runner(q, weights, index_k_cache, meta, candidate_blocks=candidate_blocks, pre_sharded=pre_sharded)

    __call__ = forward

    def warmup_prefill(self, device):
        v41_indexer.warmup_v41_indexer_prefill(device, self.runner.num_heads)

    def supports_prefill_contig_mqa(self, device):
        return v41_indexer.deep_gemm_prefill_mqa_supported(device, self.runner.num_heads)

    def supports_candidate_wgmma_mqa(self, device):
        return v41_indexer.sm90_wgmma_mqa_supported(device, self.runner.head_dim, self.runner.num_heads)
