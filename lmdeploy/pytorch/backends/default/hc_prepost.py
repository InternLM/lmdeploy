# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..hc_prepost import HCPrePostImpl


class DefaultHCPrePostImpl(HCPrePostImpl):
    """FP32 reference for hyper-connection mixing and residual expansion."""

    def __init__(self, hc_mult: int, sinkhorn_iters: int, eps: float):
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def split_sinkhorn(self, mixes, hc_scale, hc_base):
        """Split hyper-connection mixes and apply Sinkhorn normalization in
        float32."""
        hc, eps = self.hc_mult, self.eps
        m, scale, base = mixes.float(), hc_scale.float(), hc_base.float()
        pre = torch.sigmoid(m[..., :hc] * scale[0] + base[:hc]) + eps
        post = 2 * torch.sigmoid(m[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
        comb = (m[..., 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
        comb = comb.softmax(-1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(self.sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre, post, comb

    def pre(self, x, mixes, hc_scale, hc_base, out_dtype, norm_weight=None, norm_eps=1e-6):
        """Compute hyper-connection mixes and pre-reduce residual streams."""
        pre, post, comb = self.split_sinkhorn(mixes, hc_scale, hc_base)
        y = self.pre_reduce(x, pre, out_dtype)
        if norm_weight is not None:
            y = y.float() * torch.rsqrt(y.float().square().mean(-1, keepdim=True) + norm_eps)
            y = (y * norm_weight.float()).to(out_dtype)
        return y, post, comb

    def pre_reduce(self, x, pre, out_dtype):
        """Weighted-sum hyper-connection residual streams into a single hidden
        tensor."""
        return (x.float() * pre.unsqueeze(-1)).sum(-2).to(out_dtype)

    def post_expand(self, x, residual, post, comb):
        """Expand branch output and mix it back into the multi-stream residual
        state."""
        mixed = comb.transpose(-2, -1) @ residual.float()
        return (post.unsqueeze(-1) * x.float().unsqueeze(-2) + mixed).to(x.dtype)
