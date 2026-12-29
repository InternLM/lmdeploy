# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Shape contracts for MoE blocks with singleton-plane W4A16 outputs."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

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
    moe._plain_ep_reduce_shared = False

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


def test_qwen3_next_owns_combined_reduction_under_pure_ep(monkeypatch):
    import lmdeploy.pytorch.models.qwen3_next as qwen3_next

    dist_config = SimpleNamespace(dp=1, moe_tp=1, world_size=2, ep=2)
    manager = SimpleNamespace(current_context=lambda: SimpleNamespace(dist_config=dist_config))
    moe_build_kwargs = {}
    monkeypatch.setattr(qwen3_next, 'get_dist_manager', lambda: manager)
    monkeypatch.setattr(qwen3_next, 'build_rowwise_linear', lambda *_args, **_kwargs: nn.Identity())
    monkeypatch.setattr(qwen3_next, 'SoftmaxTopK', lambda *_args, **_kwargs: nn.Identity())

    def _fake_build_fused_moe(*_args, **kwargs):
        moe_build_kwargs.update(kwargs)
        return nn.Identity()

    monkeypatch.setattr(qwen3_next, 'build_fused_moe', _fake_build_fused_moe)
    # The flag resolves through nn.moe.base's own dist-manager import; pin it
    # to the plain-EP value this test scenario fixes.
    monkeypatch.setattr(qwen3_next, 'ep_routed_reduce_required', lambda: True)
    monkeypatch.setattr(qwen3_next, 'Qwen3NextMLP', lambda *_args, **_kwargs: nn.Identity())
    monkeypatch.setattr(qwen3_next.torch.nn, 'Linear', lambda *_args, **_kwargs: nn.Identity())
    config = PretrainedConfig()
    config.hidden_size = 16
    config.moe_intermediate_size = 8
    config.num_experts = 4
    config.num_experts_per_tok = 2
    config.norm_topk_prob = True
    config.shared_expert_intermediate_size = 8

    block = Qwen3NextSparseMoeBlock(config, layer_idx=0)

    assert block._all_reduce is True
    # Plain EP delegates the single routed sum to the route (the flag is a
    # no-op on the DeepEP producers) and reduces only the sharded shared
    # expert in forward.
    assert moe_build_kwargs['all_reduce'] is True
    assert block._plain_ep_reduce_shared is True


class _FakeAllReduce(nn.Module):

    def enable_shared_tp(self):
        return False

    def forward(self, x):
        return x


class _FakeExperts(nn.Module):

    def build_moe_all_reduce(self):
        return _FakeAllReduce()


def test_ep_routed_reduce_required_only_for_plain_ep(monkeypatch):
    """EP ownership of the routed sum applies exactly when ep>1 and dp==1."""
    import lmdeploy.pytorch.nn.moe.base as moe_base

    for dp, ep, want in ((1, 2, True), (1, 1, False), (2, 2, False)):
        dist_config = SimpleNamespace(dp=dp, ep=ep)
        manager = SimpleNamespace(current_context=lambda dc=dist_config: SimpleNamespace(dist_config=dc))
        monkeypatch.setattr(moe_base, 'get_dist_manager', lambda m=manager: m)
        assert moe_base.ep_routed_reduce_required() is want, (dp, ep)


@pytest.mark.parametrize(
    ('module_name', 'block_name', 'router_name'),
    [
        ('lmdeploy.pytorch.models.qwen3_5_moe', 'Qwen3_5MoeSparseMoeBlock', 'Qwen3_5MoeTopKRouter'),
        ('lmdeploy.pytorch.models.meta_moe', 'Qwen3_5MoeSparseMoeBlock', 'Qwen3_5MoeTopKRouter'),
        ('lmdeploy.pytorch.models.interns2_mobius', 'InternS2MobiusMetaMoeBlock', 'InternS2MobiusTopKRouter'),
    ],
)
def test_replicated_shared_blocks_delegate_ep_reduction(monkeypatch, module_name, block_name, router_name):
    """Blocks whose shared expert is replicated let the route sum routed
    partials."""
    import importlib

    module = importlib.import_module(module_name)
    captured = {}
    monkeypatch.setattr(module, 'build_fused_moe',
                        lambda *_args, **kwargs: captured.update(kwargs) or _FakeExperts())
    monkeypatch.setattr(module, router_name, lambda *_args, **_kwargs: nn.Identity())
    if hasattr(module, 'Qwen3_5MLP'):
        monkeypatch.setattr(module, 'Qwen3_5MLP', lambda *_args, **_kwargs: nn.Identity())
    monkeypatch.setattr(module, 'ep_routed_reduce_required', lambda: True)
    dist_config = SimpleNamespace(dp=1, moe_tp=1, world_size=2, ep=2)
    manager = SimpleNamespace(current_context=lambda: SimpleNamespace(dist_config=dist_config))
    monkeypatch.setattr(module, 'get_dist_manager', lambda: manager)
    config = PretrainedConfig()
    config.hidden_size = 16
    config.moe_intermediate_size = 8
    config.num_experts = 4
    config.num_experts_per_tok = 2
    config.shared_expert_intermediate_size = 8

    getattr(module, block_name)(config, layer_idx=0)

    assert captured['all_reduce'] is True


@pytest.mark.parametrize(('ep', 'expected'), [(2, True), (1, False)])
def test_kimi_k2_delegates_plain_ep_routed_reduction(monkeypatch, ep, expected):
    """Kimi's EP combine handles only the shared expert, so the grouped route
    must sum the routed partials; on TP/DP topologies Kimi keeps the route
    reduce off exactly as before."""
    import lmdeploy.pytorch.models.kimi_k2_language as kimi
    import lmdeploy.pytorch.nn.moe.base as moe_base

    captured = {}
    dist_config = SimpleNamespace(dp=1, tp=1, ep=ep, world_size=ep, enable_eplb=False)
    context = SimpleNamespace(dist_config=dist_config, mlp_tp_group=None, ep_rank=0)
    manager = SimpleNamespace(current_context=lambda: context)
    monkeypatch.setattr(kimi, 'get_dist_manager', lambda: manager)
    monkeypatch.setattr(moe_base, 'get_dist_manager', lambda: manager)
    monkeypatch.setattr(kimi, 'MoEGate', lambda *_args, **_kwargs: nn.Identity())
    monkeypatch.setattr(kimi, 'build_fused_moe',
                        lambda *_args, **kwargs: captured.update(kwargs) or nn.Identity())
    monkeypatch.setattr(kimi, 'KimiK2MLP', lambda *_args, **_kwargs: nn.Identity())
    config = PretrainedConfig()
    config.hidden_size = 16
    config.moe_intermediate_size = 8
    config.n_routed_experts = 4
    config.num_experts_per_tok = 2
    config.norm_topk_prob = True
    config.routed_scaling_factor = 1.0
    config.topk_method = 'greedy'
    config.n_group = 1
    config.topk_group = 1
    config.n_shared_experts = 1

    kimi.KimiK2MoE(config, layer_idx=0)

    assert captured['all_reduce'] is expected


def test_kimi_ep_combine_never_reduces_routed(monkeypatch):
    """Block-level contract pin: under EP, Kimi's combine all-reduces ONLY the
    shared expert; routed completeness is the producer's job (the route flag).
    If this test starts seeing the routed tensor all-reduced here, the route
    sum and the block sum would both apply — the exact double-reduction
    regression this stack already hit once."""
    import lmdeploy.pytorch.models.kimi_k2_language as kimi

    block = kimi.KimiK2MoE.__new__(kimi.KimiK2MoE)
    block._all_reduce = True
    block._shared_expert_tp_group = 'mlp-group'
    block.experts = SimpleNamespace(ep=2, tp_group='unused')

    routed = torch.full((2, 3), 1.0)
    shared = torch.full((2, 3), 2.0)
    seen = []
    # kimi uses lmdeploy's dist wrapper, not torch.distributed directly.
    monkeypatch.setattr(kimi.dist, 'all_reduce',
                        lambda tensor, group=None: seen.append((id(tensor), group)))

    out = block._combine_expert_outputs(routed, shared)

    assert torch.equal(out, torch.full((2, 3), 3.0))
    assert seen == [(id(shared), 'mlp-group')]


def test_kimi_tp_combine_reduces_routed_and_shared(monkeypatch):
    """Non-EP control: with the route reduce off, Kimi's TP branch adds shared
    and all-reduces the sum once over the world group."""
    import lmdeploy.pytorch.models.kimi_k2_language as kimi

    block = kimi.KimiK2MoE.__new__(kimi.KimiK2MoE)
    block._all_reduce = True
    block._shared_expert_tp_group = 'mlp-group'
    block.experts = SimpleNamespace(ep=1, tp_group='world-group', tp_reduce_dtype=None)

    routed = torch.full((2, 3), 1.0)
    shared = torch.full((2, 3), 2.0)
    seen = []
    monkeypatch.setattr(kimi.dist, 'all_reduce',
                        lambda tensor, group=None: seen.append((id(tensor), group)))

    out = block._combine_expert_outputs(routed, shared)

    assert torch.equal(out, torch.full((2, 3), 3.0))
    assert seen == [(id(out), None)]
