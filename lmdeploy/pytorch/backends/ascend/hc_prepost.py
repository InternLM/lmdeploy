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

    def split_sinkhorn(self, mixes, hc_scale, hc_base):
        """Split hyper-connection mixes and apply Sinkhorn normalization in
        float32."""
        hc, eps = self.hc_mult, self.eps
        scale, base = hc_scale.float(), hc_base.float()
        pre, post, comb = mixes.float().split([hc, hc, hc**2], dim=-1)
        pre = torch.sigmoid(pre * scale[0] + base[:hc]) + eps
        post = 2 * torch.sigmoid(post * scale[1] + base[hc:2 * hc])
        comb = (comb * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
        comb = torch.softmax(comb, dim=-1) + eps
        if comb.device.type == 'npu' and hc == 4 and comb.numel():
            from lmdeploy.pytorch.kernels.ascend.triton_ops.mhc import sinkhorn
            comb = sinkhorn(comb, eps, self.sinkhorn_iters)
        else:
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
            for _ in range(self.sinkhorn_iters - 1):
                comb = comb / (comb.sum(-1, keepdim=True) + eps)
                comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre, post, comb

    def pre(self, x, mixes, hc_scale, hc_base, out_dtype, norm_weight=None, norm_eps=1e-6):
        """Compute the layer input, output gates and residual mixing matrix."""
        pre, post, comb = self.split_sinkhorn(mixes, hc_scale, hc_base)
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
