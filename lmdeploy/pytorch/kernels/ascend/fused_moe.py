# Copyright (c) OpenMMLab. All rights reserved.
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
    )
