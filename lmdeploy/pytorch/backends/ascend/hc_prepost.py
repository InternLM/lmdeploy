# Copyright (c) OpenMMLab. All rights reserved.
import os

import torch

from lmdeploy.pytorch import envs

from ..hc_prepost import HCPrePostImpl


class AscendHCPrePostImpl(HCPrePostImpl):
    """Hyper-connections with FP32 Sinkhorn normalization."""

    def __init__(self, hc_mult, sinkhorn_iters, eps):
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def native_available(self, x):
        return (os.getenv('LMDEPLOY_ASCEND_NATIVE_MHC') == '1' and self.hc_mult == 4
                and x.device.type == 'npu' and x.dtype == torch.bfloat16
                and hasattr(torch.ops._C_ascend, 'npu_hc_pre_v2')
                and hasattr(torch.ops._C_ascend, 'npu_hc_post'))

    def pre_native(self, x, hc_fn, hc_scale, hc_base, out_dtype,
                   norm_weight=None, norm_eps=1e-6):
        # Keep the exact vLLM-Ascend operator ordering for Ascend.
        layer_input, post, comb = torch.ops._C_ascend.npu_hc_pre_v2(
            x, hc_fn, hc_scale, hc_base, self.hc_mult,
            self.sinkhorn_iters, norm_eps, self.eps)
        if layer_input.dtype != out_dtype:
            layer_input = layer_input.to(out_dtype)
        if norm_weight is not None:
            import torch_npu
            layer_input = torch_npu.npu_rms_norm(
                layer_input, norm_weight, epsilon=norm_eps)[0]
        return layer_input, post, comb

    def pre(self, x, mixes, hc_scale, hc_base, out_dtype, norm_weight=None, norm_eps=1e-6):
        pre, post, comb = mixes.float().split([self.hc_mult, self.hc_mult, self.hc_mult**2], dim=-1)
        pre = torch.sigmoid(pre * hc_scale[0] + hc_base[: self.hc_mult]) + self.eps
        post = 2 * torch.sigmoid(post * hc_scale[1] + hc_base[self.hc_mult : 2 * self.hc_mult])
        comb = (comb * hc_scale[2] + hc_base[2 * self.hc_mult :]).unflatten(-1, (self.hc_mult, self.hc_mult))
        comb = torch.softmax(comb, dim=-1) + self.eps
        if envs.ascend_fused_mhc and comb.device.type == 'npu' and self.hc_mult == 4 and comb.numel():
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
        return (x.float() * pre.float().unsqueeze(-1)).sum(-2).to(out_dtype)

    def post_expand(self, x, residual, post, comb):
        if self.native_available(residual):
            rank2 = x.dim() == 2
            if rank2:
                x = x.unsqueeze(0)
                residual = residual.unsqueeze(0)
                post = post.unsqueeze(0)
                comb = comb.unsqueeze(0)
            out = torch.ops._C_ascend.npu_hc_post(
                x, residual, post, comb)
            return out.squeeze(0) if rank2 else out
        # comb[..., src, out] mixes the source residual streams.
        mixed = torch.matmul(comb.float().transpose(-1, -2), residual.float())
        return (mixed + post.float().unsqueeze(-1) * x.float().unsqueeze(-2)).to(residual.dtype)
