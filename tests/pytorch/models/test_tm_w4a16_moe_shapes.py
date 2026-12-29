# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Shape contracts for MoE blocks with singleton-plane W4A16 outputs."""

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.models.deepseek import DeepseekMoE
from lmdeploy.pytorch.models.deepseek_v2 import DeepseekV2MoE
from lmdeploy.pytorch.models.glm4_moe import Glm4MoE
from lmdeploy.pytorch.models.interns2_mobius import InternS2MobiusDecoderLayer
from lmdeploy.pytorch.models.llama4 import Llama4TextMoe
from lmdeploy.pytorch.models.meta_moe import Qwen3_5MoeDecoderLayer as MetaMoeDecoderLayer
from lmdeploy.pytorch.models.meta_moe import Qwen3_5MoeSparseMoeBlock as MetaMoeBlock
from lmdeploy.pytorch.models.qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
from lmdeploy.pytorch.models.qwen3_next import Qwen3NextSparseMoeBlock


class _DeepseekGate(nn.Module):

    def forward(self, hidden_states, routed_experts=None):
        tokens = hidden_states.shape[0]
        return torch.ones(tokens, 1), torch.zeros(tokens, 1, dtype=torch.long)


class _Router(nn.Module):
    """Qwen3.5-style router: returns logits and top-k in one call."""

    def forward(self, hidden_states):
        tokens = hidden_states.shape[0]
        return (torch.zeros(tokens, 1), torch.ones(tokens, 1), torch.zeros(tokens, 1, dtype=torch.long))


class _TopK(nn.Module):

    def forward(self, router_logits):
        tokens = router_logits.shape[0]
        return torch.ones(tokens, 1), torch.zeros(tokens, 1, dtype=torch.long)


class _Experts(nn.Module):

    def forward(self, hidden_states, topk_weights, topk_ids):
        return torch.full_like(hidden_states, 3)


class _SharedExpert(nn.Module):

    def forward(self, hidden_states):
        return torch.full_like(hidden_states, 4).unsqueeze(0)


class _QwenGate(nn.Module):

    def forward(self, hidden_states):
        return torch.zeros(hidden_states.shape[0], 1)


class _NormNoResidual(nn.Module):

    def forward(self, hidden_states, residual):
        return hidden_states, residual


class _PassThrough(nn.Module):

    def forward(self, *args):
        return args[0] if len(args) == 1 else args


class _PassThroughLinearAttn(nn.Module):

    def forward(self, *, hidden_states, **_kwargs):
        return hidden_states


class _SharedGate(nn.Module):

    def forward(self, hidden_states):
        return torch.zeros(hidden_states.shape[0], 1)


def _bare(module_type):
    module = module_type.__new__(module_type)
    nn.Module.__init__(module)
    module.experts = _Experts()
    return module


def test_deepseek_moe_normalizes_singleton_shared_expert_plane():
    moe = _bare(DeepseekV2MoE)
    moe.gate = _DeepseekGate()
    moe.shared_experts = _SharedExpert()
    moe.layer_idx = 0
    moe._all_reduce_shared_experts = False
    moe._all_reduce = False

    output = moe(torch.zeros(2, 3, 4))

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(output, torch.full_like(output, 7))


def test_qwen3_next_moe_normalizes_singleton_shared_expert_plane():
    moe = _bare(Qwen3NextSparseMoeBlock)
    moe.gate = _QwenGate()
    moe.softmax_topk = _TopK()
    moe.shared_expert = _SharedExpert()
    moe.shared_expert_gate = _SharedGate()
    moe._all_reduce = False

    output = moe(torch.zeros(2, 3, 4))

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(output, torch.full_like(output, 5))


@pytest.mark.parametrize(
    'module_type, expected',
    [
        (DeepseekMoE, 7),
        (Glm4MoE, 7),
        (Qwen3_5MoeSparseMoeBlock, 5),
    ],
)
def test_gate_norm_moe_normalizes_singleton_shared_expert_plane(module_type, expected):
    moe = _bare(module_type)
    moe.softmax_topk = _TopK()
    moe._all_reduce = False
    if module_type is DeepseekMoE:
        moe.gate = _QwenGate()
        moe.shared_experts = _SharedExpert()
    elif module_type is Glm4MoE:
        moe.gate = _QwenGate()
        moe.routed_scaling_factor = 1.0
        moe.shared_experts = _SharedExpert()
    else:
        moe.gate = _Router()
        moe.layer_idx = 0
        moe.shared_expert = _SharedExpert()
        moe.shared_expert_gate = _SharedGate()
        moe.moe_all_reduce = nn.Identity()

    output = moe(torch.zeros(2, 3, 4))

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(output, torch.full_like(output, expected))


def test_llama4_moe_normalizes_singleton_shared_expert_plane():
    moe = _bare(Llama4TextMoe)
    moe.router = _QwenGate()
    moe.shared_expert = _SharedExpert()
    moe.tp = 1
    moe.top_k = 1

    output = moe(torch.zeros(2, 3, 4))

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(output, torch.full_like(output, 7))


@pytest.mark.parametrize('module_type', [MetaMoeDecoderLayer, InternS2MobiusDecoderLayer])
def test_meta_moe_decoders_normalize_singleton_shared_expert_plane(module_type):
    layer = module_type.__new__(module_type)
    nn.Module.__init__(layer)
    layer.input_layernorm = _PassThrough()
    layer.post_attention_layernorm = _NormNoResidual()
    layer.layer_type = 'linear_attention'
    layer.linear_attn = _PassThroughLinearAttn()
    layer.layer_idx = 0
    layer.shared_expert = _SharedExpert()
    layer.shared_expert_gate = _SharedGate()
    block = _bare(MetaMoeBlock)
    block.gate = _Router()
    block._all_reduce = False
    block.moe_all_reduce = nn.Identity()

    output = layer(torch.zeros(2, 3, 4),
                   rotary_pos_emb=None,
                   past_key_value=None,
                   residual=None,
                   attn_metadata=None,
                   gated_delta_meta=None,
                   meta_mlp=[block])

    assert output[0].shape == (2, 3, 4)
    torch.testing.assert_close(output[0], torch.full_like(output[0], 5))
