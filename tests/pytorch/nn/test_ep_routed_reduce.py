# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""CPU regressions for routed and shared expert reductions."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import silu

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch.backends.default import DefaultOpsBackend
from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.models.deepseek import DeepseekMoE
from lmdeploy.pytorch.models.deepseek_v2 import DeepseekV2MoE
from lmdeploy.pytorch.models.glm4_moe import Glm4MoE
from lmdeploy.pytorch.models.hy3 import Hy3MoE
from lmdeploy.pytorch.models.llama4 import Llama4TextMoe
from lmdeploy.pytorch.nn.moe.default import FusedMoE
from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16, MoeType


def _tm_route(ep, group, all_reduce):
    route = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    route.ep = ep
    route.ep_group = group
    route.all_reduce = all_reduce
    return route


@pytest.mark.parametrize('block_cls, shared', [
    (DeepseekMoE, True), (DeepseekMoE, False),
    (DeepseekV2MoE, True), (DeepseekV2MoE, False),
    (Glm4MoE, True), (Hy3MoE, True), (Llama4TextMoe, True),
])
@pytest.mark.parametrize('cfg', [
    pytest.param(DistConfig(tp=4), id='tp'),
    pytest.param(DistConfig(ep=4), id='ep-mlp-replicated'),
    pytest.param(DistConfig(ep=4, tp=4), id='ep-mlp-sharded'),
    pytest.param(DistConfig(dp=4, ep=4), id='dp-ep'),
    pytest.param(DistConfig(dp=2, ep=4), id='dp-ep-attn-tp'),
    pytest.param(DistConfig(), id='single'),
])
@torch.inference_mode()
def test_expert_reductions(monkeypatch, block_cls, shared, cfg):
    """Simulate identical shards with real shared projections and combine."""
    config = SimpleNamespace(
        hidden_size=1, intermediate_size=4, moe_intermediate_size=4,
        num_experts=4, n_routed_experts=4, num_local_experts=4, num_experts_per_tok=1,
        num_shared_experts=1, n_shared_experts=1 if shared else None, norm_topk_prob=False,
        topk_method='greedy', scoring_func='softmax', n_group=1, topk_group=1,
        routed_scaling_factor=1.0, router_scaling_factor=1.0, enable_moe_fp32_combine=True,
    )
    manager = dist.get_dist_manager()
    ctx = replace(manager.current_context(), dist_config=cfg,
                  attn_tp_group=dist.DistGroup(gpu_group='tp'), mlp_tp_group=dist.DistGroup(gpu_group='mlp'))
    reductions = []

    def all_reduce(tensor, group='tp'):
        reductions.append(group)
        tensor.mul_({'tp': cfg.attn_tp, 'mlp': cfg.mlp_tp, 'ep': cfg.ep}[group])

    def build_experts(*args, all_reduce, **kwargs):
        if cfg.dp == 1 and cfg.ep > 1:
            route = _tm_route(cfg.ep, 'ep', all_reduce)
            shards = cfg.ep
        else:
            # DeepEP returns complete rows under DP, where moe_tp is one.
            route = FusedMoE.__new__(FusedMoE)
            route.init_dist_args(all_reduce)
            shards = cfg.moe_tp

        def forward(x, *_):
            partial = torch.full_like(x, 3.0 / shards)
            return route.combine({'hidden_states': partial, 'moe_type': MoeType.Default})['hidden_states']

        return forward

    monkeypatch.setattr('lmdeploy.pytorch.backends.selector._get_backend', lambda: DefaultOpsBackend)
    monkeypatch.setattr(f'{block_cls.__module__}.build_fused_moe', build_experts)
    monkeypatch.setattr(dist, 'all_reduce', all_reduce)
    kwargs = {} if block_cls in (DeepseekMoE, Llama4TextMoe) else {'layer_idx': 0}
    with manager.context(ctx):
        block = block_cls(config, dtype=torch.float32, device=torch.device('cpu'), **kwargs)
        for param in block.parameters():
            param.fill_(1)
        x = torch.arange(1., 7.).reshape(2, 3, 1)
        output = block(x)

    # Four unit-weight intermediate channels, plus one complete routed result.
    expected = torch.full_like(x, 3)
    if shared:
        expected += 4 * silu(x) * x
    torch.testing.assert_close(output, expected)

    if cfg.ep == 1:
        assert reductions == (['tp'] if cfg.tp > 1 else [])
        return
    groups = ['ep'] if cfg.dp == 1 else []
    if shared and block_cls is DeepseekV2MoE:
        if cfg.dp == 1 and cfg.mlp_tp > 1:
            groups.append('mlp')
    elif shared and cfg.attn_tp > 1 and not (cfg.dp > 1 and block_cls is Glm4MoE):
        groups.append('tp')
    assert reductions == groups


@pytest.mark.parametrize('promote', [True, False])
def test_ep_combine_uses_tp_reduce_dtype(monkeypatch, promote):
    layer = _tm_route(2, object(), True)
    if not promote:
        layer.tp_reduce_dtype = None
    calls = []

    def all_reduce(tensor, group):
        calls.append((tensor.dtype, group))
        tensor.add_(2)

    monkeypatch.setattr(dist, 'all_reduce', all_reduce)
    hidden = torch.ones(2, 4, dtype=torch.float16)
    output = layer.combine({'hidden_states': hidden, 'moe_type': MoeType.Default})['hidden_states']
    assert calls == [(torch.float32 if promote else hidden.dtype, layer.ep_group)]
    torch.testing.assert_close(output, torch.full_like(hidden, 3))
    if not promote:
        assert output is hidden
