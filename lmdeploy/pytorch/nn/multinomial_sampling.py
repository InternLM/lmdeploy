# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..backends import get_backend
from ..backends.multinomial_sampling import MultinomialSamplingBuildSpec, MultinomialSamplingImpl

_MULTINOMIAL_SAMPLING_SPEC = MultinomialSamplingBuildSpec()
_MULTINOMIAL_SAMPLING_IMPL_CACHE: dict[type, MultinomialSamplingImpl] = {}


def multinomial_sampling(scores: torch.Tensor,
                         seeds: torch.LongTensor,
                         offsets: torch.LongTensor,
                         indices: torch.Tensor = None):
    """Multinomial sampling op."""
    backend = get_backend()
    impl = _MULTINOMIAL_SAMPLING_IMPL_CACHE.get(backend)
    if impl is None:
        impl = backend.build_op(_MULTINOMIAL_SAMPLING_SPEC)
        _MULTINOMIAL_SAMPLING_IMPL_CACHE[backend] = impl
    return impl.forward(scores, seeds, offsets, indices)
