# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP concept injection implementation."""
import os

import torch

from ..concept_injection import ConceptInjectionImpl
from .rms_norm_fusion import is_npu_tensor

_CONCEPT_ROUTE_EPS = 1e-5

# decode_b16_cast_elim_q3batchB (round 20261223_190308): cache the fp32 views
# of the two read-only per-route constants (the zero-centered gain buffer and
# the final_diag parameter) on the impl, identity+source-version keyed like
# the hostcut caches in mudd.py/residual_mlp.py. Each impl serves exactly one
# route, so a single-slot cache cannot thrash. The eager chain re-casts both
# constants every call (~2 cast kernels per route, 16 routes per steady decode
# step). Bit-exact: casting a constant twice yields identical values; the
# cached fp32 tensor is created outside the graph and only read under graph
# capture (same precedent as the hostcut caches). Default OFF pending the
# card0 golden gate; ``NCP_CONCEPT_F32_CACHE=1`` enables.
_CONST_F32_ENABLED = os.environ.get('NCP_CONCEPT_F32_CACHE', '0') == '1'


def _src_version(tensor):
    # Inference tensors do not track a version counter (see mudd.py).
    return -1 if tensor.is_inference() else tensor._version


class DefaultConceptInjectionImpl(ConceptInjectionImpl):
    def __init__(self):
        self._scale_f32 = None
        self._diag_f32 = None

    def _const_f32(self, tensor, cache):
        """fp32 view of a read-only [D] constant, identity+version keyed."""
        ver = _src_version(tensor)
        if cache is not None and cache[0] is tensor and cache[1] == ver:
            return cache[2], cache
        out = tensor.detach().float()
        return out, (tensor, ver, out)

    def forward(self, hidden, weight, diagonal, *, prepared_scale: bool = False):
        if hidden.numel() == 0:
            return hidden.new_empty(hidden.shape)
        dtype = hidden.dtype
        scale = weight if prepared_scale else weight + 1.0
        if is_npu_tensor(hidden):
            # aclnnRmsNorm on the fp32 view reproduces the eager fp32 chain
            # (x * inv_rms) * scale * diagonal bit-for-bit; a bf16-input norm
            # would round before the diagonal mul and break the golden
            # contract (~26% of elements differ). eps stays 1e-5 and the
            # diagonal/scale order is unchanged.
            if _CONST_F32_ENABLED:
                scale, self._scale_f32 = self._const_f32(scale, self._scale_f32)
                diagonal, self._diag_f32 = self._const_f32(diagonal, self._diag_f32)
            else:
                scale = scale.float()
                diagonal = diagonal.float()
            normed = torch.ops.npu.npu_rms_norm(hidden.float().contiguous(), scale,
                                               _CONCEPT_ROUTE_EPS)[0]
            return (normed * diagonal).to(dtype)
        hidden_f = hidden.float()
        inv_rms = torch.rsqrt(hidden_f.square().mean(-1, keepdim=True) + _CONCEPT_ROUTE_EPS)
        out = ((hidden_f * inv_rms) * scale.float()) * diagonal.float()
        return out.to(dtype)
