# Copyright (c) OpenMMLab. All rights reserved.
from torch import Tensor

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.mla_projection import MLAProjectionBuildSpec, MLAProjectionWeights
from lmdeploy.pytorch.models.patch import get_build_model_context


class MLAProjection:
    def __init__(self):
        self.impl = get_backend().build_op(
            MLAProjectionBuildSpec(), enable_deterministic=get_build_model_context().enable_deterministic)

    def __call__(self, query: Tensor, key: Tensor, positions: Tensor, inv_freq: Tensor, factor: float,
                 weights: MLAProjectionWeights) -> tuple[Tensor, Tensor, Tensor]:
        return self.impl.forward(query, key, positions, inv_freq, factor, weights)

    def supports_compact(self, dtype, config) -> bool:
        return self.impl.supports_compact(dtype, config)

    def prepare_compact_plan(self, metadata, page_size, history, lengths):
        return self.impl.prepare_compact_plan(metadata, page_size, history, lengths)

    def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight,
                        pages, scales, metadata, history_lengths, query_lengths, compact_plan=None):
        return self.impl.forward_compact(
            query, key, positions, inv_freq, factor, weights, content_key_weight,
            pages, scales, metadata, history_lengths, query_lengths, compact_plan=compact_plan)

    def project_output(self, hidden, weight, *, decoding=False):
        return self.impl.project_output(hidden, weight, decoding=decoding)
