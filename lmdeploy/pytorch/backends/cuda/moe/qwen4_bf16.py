# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-routed FlashInfer SM90 BF16 experts with a Triton fallback."""

from functools import cache
from inspect import signature

import torch

from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import fused_moe
from lmdeploy.utils import get_logger

from .default import TritonFusedMoEImpl

_INTERLEAVE = 32


@cache
def _flashinfer_moe():
    from flashinfer import cute_dsl_fused_moe_bf16
    from flashinfer.fused_moe.core import ActivationType

    required = {'use_fused_finalize', 'activation_type', 'moe_output'}
    if not required <= signature(cute_dsl_fused_moe_bf16).parameters.keys():
        raise ImportError('FlashInfer does not expose its pre-routed SM90 BF16 contract')
    return cute_dsl_fused_moe_bf16, int(ActivationType.Swiglu)


@cache
def has_flashinfer_moe() -> bool:
    """Probe for the pre-routed SM90 BF16 API with caller-owned output."""
    try:
        _flashinfer_moe()
    except (ImportError, OSError) as error:
        get_logger('lmdeploy').warning('Qwen4 BF16 SM90 experts unavailable: %s', error)
        return False
    return True


class Qwen4Bf16MoEImpl(TritonFusedMoEImpl):
    """Use a single physical gate/up layout for both paths."""

    @staticmethod
    def load_gate_up(param: torch.Tensor, loaded_weight: torch.Tensor):
        """Load the fused checkpoint tensor into interleaved 32-row up/gate
        blocks.

        Layout from vLLM Qwen4 release f247de72, quantization/utils/flashinfer_utils.py. Each load starts with the
        source checkpoint order, including on reload.
        """
        if param.shape != loaded_weight.shape:
            raise ValueError(f'Expected Qwen4 gate/up weight {tuple(param.shape)}, got {tuple(loaded_weight.shape)}')
        experts, width, hidden = param.shape
        groups = width // (2 * _INTERLEAVE)
        target = param.data.view(experts, groups, 2, _INTERLEAVE, hidden)
        gate, up = loaded_weight.chunk(2, dim=1)
        target[:, :, 0].copy_(up.unflatten(1, (groups, _INTERLEAVE)))
        target[:, :, 1].copy_(gate.unflatten(1, (groups, _INTERLEAVE)))

    def update_weights(self, gate_up_weights, down_weights):
        """Keep the loader's up/gate interleave and down strides."""
        # The loader has already produced FlashInfer's required strides.
        return gate_up_weights, down_weights

    def forward(self, hidden_states, topk_weights, topk_ids, gate_up_weights, down_weights,
                gate_up_bias=None, down_bias=None, expert_list=None, act_func=None):
        """Evaluate preselected experts for ``[tokens, hidden]`` activations.

        Route weights and expert IDs both have shape ``[tokens, top_k]``. Both schedules read the same 32-row
        up/gate interleave. FlashInfer handles up to 48 tokens and supported complete long prefills.
        """
        rows = hidden_states.size(0)
        if rows == 0:
            return torch.empty_like(hidden_states)
        if (gate_up_bias is not None or down_bias is not None or expert_list is not None
                or act_func is not None or not has_flashinfer_moe()):
            return fused_moe(hidden_states, gate_up_weights, down_weights, topk_weights, topk_ids, self.top_k,
                             w1_up_gate_interleave=_INTERLEAVE)

        run, swiglu = _flashinfer_moe()
        return run(x=hidden_states.contiguous(), token_selected_experts=topk_ids.to(torch.int32).contiguous(),
                   token_final_scales=topk_weights.contiguous(), w1_weight=gate_up_weights, w2_weight=down_weights,
                   num_experts=self.num_experts, top_k=self.top_k, num_local_experts=self.num_experts,
                   local_expert_offset=0, use_fused_finalize=False,
                   moe_output=torch.empty_like(hidden_states, memory_format=torch.contiguous_format),
                   activation_type=swiglu)
