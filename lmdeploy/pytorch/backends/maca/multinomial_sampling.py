# Copyright (c) OpenMMLab. All rights reserved.
"""MACA multinomial sampling operator implementation."""

import torch

from ..multinomial_sampling import MultinomialSamplingImpl


class MacaMultinomialSamplingImpl(MultinomialSamplingImpl):
    """Triton multinomial sampling on MACA."""

    def forward(
        self,
        scores: torch.Tensor,
        seeds: torch.LongTensor,
        offsets: torch.LongTensor,
        indices: torch.Tensor | None = None,
    ):
        """Sample token indices from descending-sorted probabilities."""
        from lmdeploy.pytorch.kernels.maca.multinomial_sampling import multinomial_sampling

        return multinomial_sampling(scores, seeds, offsets, indices)
