# Copyright (c) OpenMMLab. All rights reserved.
import os

import torch
import torch.distributed as dist

from lmdeploy.pytorch.kernels.ascend.w8a8_kernels import (
    dynamic_quant,
    linear_w8a8,
    linear_w8a8_static,
    rms_norm_w8a8,
)
from lmdeploy.pytorch.models.q_modules import QTensor

from ..qmodules import LinearW8A8Impl, RMSNormW8A8Impl


def _weight_storage_key(weight: torch.Tensor) -> tuple[int, int | None]:
    version = None if torch.is_inference(weight) else weight._version
    return weight.data_ptr(), version


class AscendLinearW8A8Impl(LinearW8A8Impl):
    """Ascend linear w8a8 implementation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        out_dtype: torch.dtype = torch.float16,
        quant_dtype: torch.dtype = torch.int8,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.out_dtype = out_dtype
        self.quant_dtype = quant_dtype
        self._prefill_nz_weight = None
        self._prefill_source_key = None

    def update_weights(self, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        """Update weights."""
        self._prefill_nz_weight = None
        self._prefill_source_key = None
        if (os.getenv('LMD_ASCEND_PREFILL_W8A8_NZ') == '1' and self.quant_dtype == torch.int8
                and bias is None and self.out_dtype == torch.bfloat16):
            from lmdeploy.pytorch.kernels.ascend.prefill_nz import pack_nz_weight

            self._prefill_nz_weight = pack_nz_weight(weight)
        if os.getenv('DLINFER_LINEAR_USE_NN_LAYOUT', '0') == '1':
            weight = weight.data.t().contiguous()
            scale = scale.data.t().contiguous()
        if self._prefill_nz_weight is not None:
            self._prefill_source_key = _weight_storage_key(weight)
        return weight, scale, bias

    def forward(
        self,
        x,
        weight: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        all_reduce: bool = False,
        group: torch.distributed.ProcessGroup | None = None,
    ):
        """forward."""
        if isinstance(x, torch.Tensor):
            input_quant, input_scale = dynamic_quant(x, self.quant_dtype)
        else:
            assert isinstance(x, QTensor)
            input_quant, input_scale = x.tensor, x.scale

        out = None
        if self._prefill_nz_weight is not None:
            from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

            context = get_step_ctx_manager().current_context()
            meta = getattr(context, 'attn_metadata', None)
            if (meta is not None and not meta.is_decoding and not getattr(meta, 'is_multi_token_decoding', False)
                    and _weight_storage_key(weight) == self._prefill_source_key and input_quant.ndim >= 2
                    and input_quant.numel() // input_quant.shape[-1] >= 4096):
                from lmdeploy.pytorch.kernels.ascend.prefill_nz import quant_matmul_nz

                out = quant_matmul_nz(input_quant, self._prefill_nz_weight, input_scale, scale, self.out_dtype, bias)
        if out is None:
            out = linear_w8a8(input_quant, weight, input_scale, scale, self.out_dtype, self.quant_dtype, bias)
        if all_reduce:
            dist.all_reduce(out, group=group)
        return out

    def forward_static(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        input_offset: torch.Tensor,
        deq_scale: torch.Tensor,
        quant_bias: torch.Tensor | None = None,
        all_reduce: bool = False,
        group: torch.distributed.ProcessGroup | None = None,
    ):
        """Forward ModelSlim static W8A8 without dynamic activation scaling."""
        out = linear_w8a8_static(
            x, weight, input_scale, input_offset, deq_scale, self.out_dtype, self.quant_dtype, quant_bias
        )
        if all_reduce:
            dist.all_reduce(out, group=group)
        return out


class AscendRMSNormW8A8Impl(RMSNormW8A8Impl):
    """Ascend RMS norm w8a8 implementation api."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, quant_dtype: torch.dtype = torch.int8):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.quant_dtype = quant_dtype

    def forward(self, x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor = None):
        """forward."""
        if residual is None:
            (x, rms_scale) = rms_norm_w8a8(x, weight, self.eps, self.quant_dtype)
            x = QTensor(x, rms_scale)
            return x
        else:
            (x, rms_scale, residual) = rms_norm_w8a8(x, weight, self.eps, self.quant_dtype, residual)
            x = QTensor(x, rms_scale)
            return x, residual
