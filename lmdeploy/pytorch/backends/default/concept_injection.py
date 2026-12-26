# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP concept injection implementation."""

import torch

from ..concept_injection import ConceptInjectionImpl

_CONCEPT_ROUTE_EPS = 1e-5


class DefaultConceptInjectionImpl(ConceptInjectionImpl):
    def forward(self, hidden, weight, diagonal, *, prepared_scale: bool = False):
        if hidden.numel() == 0:
            return hidden.new_empty(hidden.shape)
        dtype = hidden.dtype
        hidden_f = hidden.float()
        inv_rms = torch.rsqrt(hidden_f.square().mean(-1, keepdim=True) + _CONCEPT_ROUTE_EPS)
        scale = weight if prepared_scale else weight + 1.0
        out = ((hidden_f * inv_rms) * scale.float()) * diagonal.float()
        return out.to(dtype)
