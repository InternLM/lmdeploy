# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch import Tensor

from .types import MoECommType as AscendMoECommType  # noqa: F401
from .types import MoeMetadata as AscendMoeMetadata


def fused_moe(
    hidden_states: Tensor,
    gate_up_weights: Tensor,
    down_weights: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    topk: int,
    renormalize: bool,
    moe_metadata: AscendMoeMetadata,
    chunked_moe_layout=None,
    act_func=None,
):
    """Ascend fused moe."""
    from . import ops as ext_ops

    return ext_ops.fused_moe(
        hidden_states,
        gate_up_weights,
        down_weights,
        topk_weights,
        topk_ids,
        topk,
        renormalize,
        moe_metadata,
        chunked_moe_layout,
        act_func=act_func,
    )


def fused_moe_w8a8(
    hidden_states: Tensor,
    gate_up_weights: Tensor,
    gate_up_scales: Tensor,
    down_weights: Tensor,
    down_scales: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    topk: int,
    renormalize: bool,
    moe_metadata: AscendMoeMetadata,
    act_func=None,
    fused_scales=None,
    swiglu_limit: float = 0.0,
):
    """Ascend dynamic W8A8 MoE using the Ascend public-op fallback."""
    from . import ops as ext_ops

    return ext_ops.fused_moe_w8a8(
        hidden_states,
        gate_up_weights,
        gate_up_scales,
        down_weights,
        down_scales,
        topk_weights,
        topk_ids,
        topk,
        renormalize,
        moe_metadata,
        act_func=act_func,
        fused_scales=fused_scales,
        swiglu_limit=swiglu_limit,
    )


def pack_w8a8_scales(gate_up_scales: Tensor, down_scales: Tensor):
    """Pack W8A8 activation scales for the Ascend dispatch_ffn_combine path.

    The fused operator consumes the IEEE-754 bit pattern in int64 form.
    """

    def pack_scale(scale: Tensor):
        scale = scale.reshape(scale.shape[0], -1).to(torch.float32).contiguous()
        return scale.view(torch.int32).to(torch.int64)

    return pack_scale(gate_up_scales), pack_scale(down_scales)


def weights_in_fused_layout(weights: Tensor) -> bool:
    """True when the expert weights were converted to the fused NZ layout."""
    if weights.device.type != 'npu':
        return False
    import torch_npu
    return torch_npu.get_npu_format(weights) == 29
