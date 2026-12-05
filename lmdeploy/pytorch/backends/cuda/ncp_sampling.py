# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA backend implementation for vLLM-NCP V2 sampling."""
from torch import Tensor

from ..ncp_sampling import NCPSamplingImpl


class CudaNCPSamplingImpl(NCPSamplingImpl):
    """Dispatch NCP V2 sampling primitives to CUDA/Triton kernels."""

    def apply_temperature(self, scores: Tensor, temperature: Tensor) -> Tensor:
        from lmdeploy.pytorch.kernels.cuda.ncp.sampling import apply_temperature

        return apply_temperature(scores, temperature)

    def filter_top_k_top_p(self, scores: Tensor, k: Tensor | None, p: Tensor | None) -> Tensor:
        from lmdeploy.pytorch.kernels.cuda.ncp.sampling import filter_top_k_top_p

        return filter_top_k_top_p(scores, k, p)

    def sample_gumbel(self, scores: Tensor, seeds: Tensor, offsets: Tensor) -> Tensor:
        from lmdeploy.pytorch.kernels.cuda.ncp.sampling import sample_gumbel

        return sample_gumbel(scores, seeds, offsets)
