# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""CPU-only regression tests for T-C5-1 plain EP reduction ownership."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.distributed import get_dist_manager


def _dist_manager_for(dist_config):
    ctx = SimpleNamespace(dist_config=dist_config, ep_rank=0)
    return SimpleNamespace(current_context=lambda: ctx, current_config=lambda: dist_config)


def _patch_dist_config(monkeypatch, module, dist_config, *, patch_tp_rank: bool = True):
    import lmdeploy.pytorch.distributed as dist_mod
    import lmdeploy.pytorch.models.utils.model as model_utils
    import lmdeploy.pytorch.nn.moe.base as moe_base

    manager = _dist_manager_for(dist_config)
    monkeypatch.setattr(moe_base, 'get_dist_manager', lambda: manager)
    monkeypatch.setattr(dist_mod, 'get_dist_manager', lambda: manager)
    monkeypatch.setattr(model_utils, 'get_dist_manager', lambda: manager)
    if hasattr(module, 'get_dist_manager'):
        monkeypatch.setattr(module, 'get_dist_manager', lambda: manager)
    if patch_tp_rank:
        tp = dist_config.tp
        monkeypatch.setattr(dist_mod, 'get_tp_world_rank', lambda layer_type=None: (tp, 0))
        if hasattr(module, 'get_tp_world_rank'):
            monkeypatch.setattr(module, 'get_tp_world_rank', lambda layer_type=None: (tp, 0))


# ---------------------------------------------------------------------------
# T-C5-1: Plain EP wiring in the 5 missing MoE models + Glm5NextMoE safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('dist_cfg', 'want_moe_ar', 'want_block_ar', 'want_shared_ar'),
    [
        (DistConfig(dp=1, ep=4, tp=1), True, False, False),
        (DistConfig(dp=1, ep=4, tp=4), True, False, True),
        (DistConfig(dp=1, ep=1, tp=4), False, True, False),
        (DistConfig(dp=4, ep=4, tp=1), False, False, False),
    ],
)
def test_deepseek_v2_moe_plain_ep_reduction_ownership(
    monkeypatch, dist_cfg, want_moe_ar, want_block_ar, want_shared_ar
):
    from lmdeploy.pytorch.models import deepseek_v2

    manager = get_dist_manager()
    captured = {}

    def fake_build_fused_moe(*_args, **kwargs):
        captured.update(kwargs)
        return nn.Identity()

    monkeypatch.setattr(deepseek_v2, 'build_fused_moe', fake_build_fused_moe)
    monkeypatch.setattr(deepseek_v2, 'MoEGate', lambda *_a, **_kw: nn.Identity())

    config = SimpleNamespace(
        hidden_size=16,
        moe_intermediate_size=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        topk_method='greedy',
        n_group=1,
        topk_group=1,
    )
    with manager.context(replace(manager.current_context(), dist_config=dist_cfg)):
        moe = deepseek_v2.DeepseekV2MoE(config, layer_idx=0, dtype=torch.float32, device=torch.device('meta'))

    assert captured['all_reduce'] is want_moe_ar
    assert moe._all_reduce is want_block_ar
    assert moe.shared_experts.down_proj.all_reduce is want_shared_ar


@pytest.mark.parametrize(
    ('dist_cfg', 'want_fp32_tp_reduce', 'want_shared_ar'),
    [
        (DistConfig(dp=1, ep=4, tp=1), False, False),
        (DistConfig(dp=1, ep=4, tp=4), False, True),
        (DistConfig(dp=1, ep=1, tp=4), True, False),
        (DistConfig(dp=4, ep=4, tp=1), False, False),
    ],
)
def test_glm5_next_moe_unaffected_by_deepseek_ep_flag(
    monkeypatch, dist_cfg, want_fp32_tp_reduce, want_shared_ar
):
    from lmdeploy.pytorch.models import deepseek_v2, glm5_next
    from lmdeploy.pytorch.nn.moe.base import FusedMoEBase

    manager = get_dist_manager()
    built_experts = []

    class _FakeBlockedF8MoE(FusedMoEBase):

        def __init__(self, all_reduce: bool):
            self.init_dist_args(all_reduce)
            super().__init__(tp=self.tp, tp_mode=self.tp_mode, do_renormalize=False)

    def fake_build_fused_moe(*_args, **kwargs):
        mod = _FakeBlockedF8MoE(all_reduce=kwargs['all_reduce'])
        built_experts.append((kwargs['all_reduce'], mod.all_reduce))
        return mod

    fake_gate = nn.Identity()
    fake_gate.fake_eplb = False
    fake_gate.eplb_dispatch_info = None
    monkeypatch.setattr(deepseek_v2, 'build_fused_moe', fake_build_fused_moe)
    monkeypatch.setattr(deepseek_v2, 'MoEGate', lambda *_a, **_kw: fake_gate)
    monkeypatch.setattr(glm5_next, 'Glm5NextNoauxTCRouter', lambda *_a, **_kw: nn.Identity())

    config = SimpleNamespace(
        hidden_size=16,
        moe_intermediate_size=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        topk_method='noaux_tc',
        n_group=1,
        topk_group=1,
        swiglu_limit=10.0,
    )
    with manager.context(replace(manager.current_context(), dist_config=dist_cfg)):
        moe = glm5_next.Glm5NextMoE(config, layer_idx=3, dtype=torch.bfloat16, device=torch.device('meta'))

    _, effective_expert_ar = built_experts[0]
    assert effective_expert_ar is False
    assert moe._all_reduce is False
    assert moe._fp32_tp_reduce is want_fp32_tp_reduce
    assert moe.shared_experts.down_proj.all_reduce is want_shared_ar


@pytest.mark.parametrize('model_key', ['glm4_moe', 'deepseek', 'hy3', 'llama4'])
@pytest.mark.parametrize('mode', ['plain_ep_sharded_shared', 'plain_ep_replicated_shared', 'pure_tp'])
def test_four_moe_models_plain_ep_reduces_routed_and_shared_once(monkeypatch, model_key, mode):
    import lmdeploy.pytorch.distributed as dist_mod

    if mode == 'plain_ep_sharded_shared':
        # Real DistConfig(dp=1, ep=4, tp=1) sets attn_tp=tp=4, moe_tp=1, world_size=4.
        dist_cfg = DistConfig(dp=1, ep=4, tp=1)
        want_moe_ar = True
        want_reduced = 'shared'
    elif mode == 'plain_ep_replicated_shared':
        dist_cfg = SimpleNamespace(
            dp=1, ep=4, tp=1, attn_tp=1, mlp_tp=1, moe_tp=1, dcp=1, world_size=4, enable_eplb=False
        )
        want_moe_ar = True
        want_reduced = 'none'
    else:
        dist_cfg = DistConfig(dp=1, ep=1, tp=4)
        want_moe_ar = False
        want_reduced = 'combined'

    captured = {}
    reduced_values = []

    class _Routed(nn.Module):

        def forward(self, x, *_args):
            return torch.full_like(x, 3.0)

    class _Shared(nn.Module):

        def forward(self, x):
            return torch.full_like(x, 5.0)

    def fake_build_fused_moe(*_args, **kwargs):
        captured.update(kwargs)
        return _Routed()

    def fake_all_reduce(tensor, *_args, **_kwargs):
        reduced_values.append(float(tensor.flatten()[0].item()))

    monkeypatch.setattr(dist_mod, 'all_reduce', fake_all_reduce)

    if model_key == 'glm4_moe':
        from lmdeploy.pytorch.models import glm4_moe as mod

        _patch_dist_config(monkeypatch, mod, dist_cfg)
        monkeypatch.setattr(mod, 'build_fused_moe', fake_build_fused_moe)
        monkeypatch.setattr(mod, 'Glm4MoeMLP', lambda *_a, **_kw: _Shared())
        monkeypatch.setattr(
            mod,
            'SoftmaxTopK',
            lambda *_a, **_kw: (lambda logits: (torch.ones_like(logits), torch.zeros_like(logits, dtype=torch.long))),
        )
        cfg = SimpleNamespace(
            hidden_size=8,
            moe_intermediate_size=8,
            n_routed_experts=2,
            n_shared_experts=1,
            num_experts_per_tok=1,
            norm_topk_prob=False,
            routed_scaling_factor=1.0,
        )
        block = mod.Glm4MoE(cfg, layer_idx=0, dtype=torch.float32, device=torch.device('cpu'))
    elif model_key == 'deepseek':
        from lmdeploy.pytorch.models import deepseek as mod

        _patch_dist_config(monkeypatch, mod, dist_cfg)
        monkeypatch.setattr(mod, 'build_fused_moe', fake_build_fused_moe)
        monkeypatch.setattr(mod, 'build_rowwise_linear', lambda *_a, **_kw: nn.Linear(8, 2, bias=False))
        monkeypatch.setattr(mod, 'DeepseekMLP', lambda *_a, **_kw: _Shared())
        monkeypatch.setattr(
            mod,
            'SoftmaxTopK',
            lambda *_a, **_kw: (lambda logits: (torch.ones_like(logits), torch.zeros_like(logits, dtype=torch.long))),
        )
        cfg = SimpleNamespace(
            hidden_size=8,
            moe_intermediate_size=8,
            n_routed_experts=2,
            n_shared_experts=1,
            num_experts_per_tok=1,
            norm_topk_prob=False,
        )
        block = mod.DeepseekMoE(cfg, dtype=torch.float32, device=torch.device('cpu'))
    elif model_key == 'hy3':
        from lmdeploy.pytorch.models import hy3 as mod

        _patch_dist_config(monkeypatch, mod, dist_cfg)
        monkeypatch.setattr(mod, 'build_fused_moe', fake_build_fused_moe)
        monkeypatch.setattr(mod, 'Hy3MLP', lambda *_a, **_kw: _Shared())
        monkeypatch.setattr(
            mod,
            'Hy3Router',
            lambda *_a, **_kw: (
                lambda x, _b: (None, torch.ones(x.shape[0], 1), torch.zeros(x.shape[0], 1, dtype=torch.long))
            ),
        )
        cfg = SimpleNamespace(
            hidden_size=8,
            moe_intermediate_size=8,
            num_experts=2,
            num_shared_experts=1,
            num_experts_per_tok=1,
            router_scaling_factor=1.0,
            enable_moe_fp32_combine=False,
        )
        block = mod.Hy3MoE(cfg, layer_idx=0, dtype=torch.float32, device=torch.device('cpu'))
    else:
        from lmdeploy.pytorch.models import llama4 as mod

        _patch_dist_config(monkeypatch, mod, dist_cfg)
        monkeypatch.setattr(mod, 'build_fused_moe', fake_build_fused_moe)
        monkeypatch.setattr(mod, 'build_rowwise_linear', lambda *_a, **_kw: nn.Linear(8, 2, bias=False))
        monkeypatch.setattr(mod, 'Llama4TextMLP', lambda *_a, **_kw: _Shared())
        cfg = SimpleNamespace(
            hidden_size=8,
            intermediate_size=8,
            num_local_experts=2,
            num_experts_per_tok=1,
        )
        block = mod.Llama4TextMoe(cfg, dtype=torch.float32, device=torch.device('cpu'))

    assert captured['all_reduce'] is want_moe_ar
    out = block(torch.ones(1, 3, 8))
    assert out.shape == (1, 3, 8)
    torch.testing.assert_close(out, torch.full_like(out, 8.0))
    if want_reduced == 'shared':
        assert reduced_values == [5.0]
    elif want_reduced == 'none':
        assert reduced_values == []
    else:
        assert reduced_values == [8.0]


def test_deepseek_moe_plain_ep_without_shared_experts_skips_block_reduce(monkeypatch):
    import lmdeploy.pytorch.distributed as dist_mod
    from lmdeploy.pytorch.models import deepseek as mod

    dist_cfg = DistConfig(dp=1, ep=4, tp=1)
    _patch_dist_config(monkeypatch, mod, dist_cfg)
    reduced = []
    monkeypatch.setattr(dist_mod, 'all_reduce', lambda t, *_a, **_kw: reduced.append(t))
    monkeypatch.setattr(mod, 'build_fused_moe', lambda *_a, **_kw: (lambda x, *_r: torch.full_like(x, 3.0)))
    monkeypatch.setattr(mod, 'build_rowwise_linear', lambda *_a, **_kw: nn.Linear(8, 2, bias=False))
    monkeypatch.setattr(
        mod,
        'SoftmaxTopK',
        lambda *_a, **_kw: (lambda logits: (torch.ones_like(logits), torch.zeros_like(logits, dtype=torch.long))),
    )
    cfg = SimpleNamespace(
        hidden_size=8,
        moe_intermediate_size=8,
        n_routed_experts=2,
        n_shared_experts=None,
        num_experts_per_tok=1,
        norm_topk_prob=False,
    )
    block = mod.DeepseekMoE(cfg, dtype=torch.float32, device=torch.device('cpu'))
    out = block(torch.ones(1, 2, 8))
    assert out.shape == (1, 2, 8)
    assert reduced == []


def test_hy3_moe_reshapes_3d_shared_states():
    """T-C5-1: Hy3MoE._combine_expert_outputs reshapes 3D shared outputs."""
    from lmdeploy.pytorch.models.hy3 import Hy3MoE

    for fp32_combine in (False, True):
        hy3 = Hy3MoE.__new__(Hy3MoE)
        nn.Module.__init__(hy3)
        hy3.hidden_size = 4
        hy3.enable_moe_fp32_combine = fp32_combine
        hy3._enable_shared_expert_overlap = False
        hy3._all_reduce = False
        hy3.expert_bias = torch.zeros(1)
        hy3.router = lambda x, _b: (None, torch.ones(x.shape[0], 1), torch.zeros(x.shape[0], 1, dtype=torch.long))
        hy3.experts = lambda x, *_a: torch.full_like(x, 2.0)
        hy3.shared_mlp = lambda x: torch.full_like(x, 3.0).unsqueeze(0)
        combined = hy3._combine_expert_outputs(torch.full((6, 4), 2.0), torch.full((1, 6, 4), 3.0), torch.float32)
        assert combined.shape == (6, 4)
        out_hy3 = hy3(torch.zeros(2, 3, 4))
        assert out_hy3.shape == (2, 3, 4)
        torch.testing.assert_close(out_hy3, torch.full_like(out_hy3, 5.0))
