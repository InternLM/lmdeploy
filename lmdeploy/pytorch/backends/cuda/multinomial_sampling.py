# Copyright (c) OpenMMLab. All rights reserved.

import importlib

import torch

from ..multinomial_sampling import MultinomialSamplingImpl

_multinomial_sampling_mod = importlib.import_module('lmdeploy.pytorch.kernels.cuda.multinomial_sampling')


class TritonMultinomialSamplingImpl(MultinomialSamplingImpl):

    def forward(self,
                scores: torch.Tensor,
                seeds: torch.LongTensor,
                offsets: torch.LongTensor,
                indices: torch.Tensor = None):
        """forward."""
        return _multinomial_sampling_mod.multinomial_sampling(scores, seeds, offsets, indices)
