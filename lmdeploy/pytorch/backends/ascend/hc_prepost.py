# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..hc_prepost import HCPrePostImpl


class AscendHCPrePostImpl(HCPrePostImpl):
    """Hyper-connections with FP32 Sinkhorn normalization."""

    def __init__(self, hc_mult, sinkhorn_iters, eps):
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def try_scale_mixes(self, mixes, x, norm_eps):
        """Keep RMS scaling in the captured Ascend graph."""
        return mixes * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)

    def pre(self, x, mixes, hc_scale, hc_base, out_dtype, norm_weight=None, norm_eps=1e-6):
        """Compute the layer input, output gates and residual mixing matrix."""
        pre, post, comb = mixes.float().split([self.hc_mult, self.hc_mult, self.hc_mult**2], dim=-1)
        pre = torch.sigmoid(pre * hc_scale[0] + hc_base[: self.hc_mult]) + self.eps
        post = 2 * torch.sigmoid(post * hc_scale[1] + hc_base[self.hc_mult : 2 * self.hc_mult])
        comb = (comb * hc_scale[2] + hc_base[2 * self.hc_mult :]).unflatten(-1, (self.hc_mult, self.hc_mult))
        comb = torch.softmax(comb, dim=-1) + self.eps
        if comb.device.type == 'npu' and self.hc_mult == 4 and comb.numel():
            from lmdeploy.pytorch.kernels.ascend.triton_ops.mhc import sinkhorn
            comb = sinkhorn(comb, self.eps, self.sinkhorn_iters)
        else:
            comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
            for _ in range(self.sinkhorn_iters - 1):
                comb = comb / (comb.sum(-1, keepdim=True) + self.eps)
                comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        # The contract casts the reduced state before applying RMSNorm.
        y = self.pre_reduce(x, pre, out_dtype)
        if norm_weight is not None:
            import torch_npu

            y = torch_npu.npu_rms_norm(y, norm_weight, epsilon=norm_eps)[0]
        return y, post, comb

    def pre_reduce(self, x, pre, out_dtype):
        """Sum gated residual streams in FP32 before casting to the layer input
        dtype."""
        return (x.float() * pre.float().unsqueeze(-1)).sum(-2).to(out_dtype)

    def post_expand(self, x, residual, post, comb):
        """Mix the residual streams and add the gated layer output to each
        stream."""
        # comb[..., src, out] mixes the source residual streams.
        mixed = torch.matmul(comb.float().transpose(-1, -2), residual.float())
        return (mixed + post.float().unsqueeze(-1) * x.float().unsqueeze(-2)).to(residual.dtype)
