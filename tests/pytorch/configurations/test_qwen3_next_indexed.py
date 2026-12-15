# Copyright (c) OpenMMLab. All rights reserved.
"""PR-C2: qwen3_next indexed compact state declaration.

Off keeps the legacy ring config byte-for-byte; auto/all on CUDA declares
exact-boundary (kernel-1) conv specs with pool families, which the geometry
and the SSM state plan accept. Draft models, ReplaySSM and non-CUDA targets
never declare indexed states.
"""
import pytest
import torch
from transformers import Qwen3NextConfig

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.config import SSMStateCapacity
from lmdeploy.pytorch.configurations.qwen3_next import (
    Qwen3NextModelConfigBuilder,
    qwen3_next_state_cache_specs,
)
from lmdeploy.pytorch.engine.cache_engine.state import SSMStatePlan
from lmdeploy.pytorch.paging.block_pool.geometry import derive_state_families
from lmdeploy.pytorch.paging.block_pool.routing import resolve_unified_pool_eligibility

KERNEL = 4


def _tiny_hf():
    return Qwen3NextConfig(
        hidden_size=128,
        num_hidden_layers=2,
        layer_types=['linear_attention', 'full_attention'],
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=KERNEL,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=256,
        vocab_size=128,
        mlp_only_layers=[0, 1],
        num_experts=8,
        mtp_num_hidden_layers=1,
    )


def _build(mode=None, device_type='cuda', **kwargs):
    hf = _tiny_hf()
    extra = {}
    if mode is not None:
        extra['unified_pool_mode'] = mode
    cfg = Qwen3NextModelConfigBuilder.build(hf, tp=1, device_type=device_type, **extra, **kwargs)
    return cfg, hf


def _legacy_shapes(cfg, hf):
    num_delta = 1
    conv_dim = (32 * 2) * 2 + 32 * 4  # key_dim * 2 + value_dim
    return [
        ((num_delta, conv_dim, KERNEL), torch.bfloat16),
        ((num_delta, 4, 32, 32), torch.bfloat16),
    ]


# ---------------------------------------------------------------------------
# Off / legacy byte-for-byte config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('mode', ['off', None])
def test_off_mode_keeps_legacy_ring_config(mode, monkeypatch):
    if mode is None:
        monkeypatch.setattr(envs, 'unified_pool_mode', 'off')
    cfg, hf = _build(mode)
    assert cfg.states_shapes == _legacy_shapes(cfg, hf)
    assert cfg.states_shapes[0][0][-1] == KERNEL  # legacy ring conv width
    assert cfg.state_cache_specs == []
    assert cfg.state_cache_is_indexed is False
    assert cfg.enable_replayssm is False


def test_default_env_is_auto_but_cpu_device_stays_legacy(monkeypatch):
    monkeypatch.setattr(envs, 'unified_pool_mode', 'auto')
    cfg, _ = _build(None, device_type='cpu')
    assert cfg.state_cache_is_indexed is False
    assert cfg.state_cache_specs == []
    assert cfg.states_shapes[0][0][-1] == KERNEL


# ---------------------------------------------------------------------------
# Indexed declaration (auto / all on CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('mode', ['auto', 'all'])
def test_indexed_declaration_uses_exact_boundary_conv(mode, monkeypatch):
    monkeypatch.setattr(envs, 'unified_pool_mode', mode)
    cfg, hf = _build(None)
    assert cfg.state_cache_is_indexed is True
    kernel = hf.linear_conv_kernel_dim
    specs = cfg.state_cache_specs
    assert [spec.name for spec in specs] == ['state_0', 'state_1']
    assert specs[0].family == 'conv' and specs[1].family == 'rec'
    assert specs[0].shape[-1] == kernel - 1
    assert specs[0].layer_ids is None and specs[1].layer_ids is None
    assert [(tuple(s.shape), s.dtype) for s in specs] == cfg.states_shapes
    # states_shapes conv width must also be kernel-1 (indexed convention).
    assert cfg.states_shapes[0][0][-1] == kernel - 1
    # The helper agrees with the builder declaration.
    helper = qwen3_next_state_cache_specs(hf, tp=1, dtype=torch.bfloat16)
    assert [(s.name, tuple(s.shape), s.dtype, s.family) for s in helper] == [(s.name, tuple(s.shape), s.dtype, s.family)
                                                                             for s in specs]


def test_geometry_accepts_indexed_and_rejects_full_width():
    cfg, hf = _build('auto')
    kernel = hf.linear_conv_kernel_dim
    derive_state_families(cfg.state_cache_specs, conv_kernel_size=kernel)  # must not raise
    full_width = []
    for spec in cfg.state_cache_specs:
        shape = tuple(spec.shape)
        if spec.family == 'conv':
            shape = shape[:-1] + (kernel, )
        full_width.append(type(spec)(spec.name, shape, spec.dtype, family=spec.family))
    with pytest.raises(ValueError, match='kernel-1'):
        derive_state_families(full_width, conv_kernel_size=kernel)


@pytest.mark.parametrize('kwargs', [
    dict(mode='auto', device_type='cuda', is_draft_model=True),
    dict(mode='auto', device_type='cuda', enable_replayssm=True),
    dict(mode='all', device_type='cpu'),
    dict(mode='off', device_type='cuda'),
])
def test_draft_replayssm_non_cuda_and_off_never_indexed(kwargs):
    cfg, _ = _build(kwargs.get('mode'), kwargs.get('device_type', 'cuda'),
                    is_draft_model=kwargs.get('is_draft_model', False),
                    enable_replayssm=kwargs.get('enable_replayssm', False))
    if kwargs.get('enable_replayssm'):
        # Replay declares its own named schema (configure_gdn_replayssm, out of
        # scope for v1); routing excludes it before the indexed gate.
        assert cfg.enable_replayssm is True
        assert cfg.state_cache_specs[0].name != 'state_0'
        return
    assert cfg.state_cache_is_indexed is False
    assert cfg.state_cache_specs == []
    assert cfg.states_shapes[0][0][-1] == KERNEL


# ---------------------------------------------------------------------------
# SSM state plan accepts the indexed declaration
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
def test_ssm_state_plan_uses_kernel_minus_one_conv_unit():
    cfg, hf = _build('auto')
    plan = SSMStatePlan.from_model_config(cfg, SSMStateCapacity(4, 1, 0, 0))
    assert plan.unit_specs[0].desc.shape[-1] == hf.linear_conv_kernel_dim - 1


# ---------------------------------------------------------------------------
# Routing verdicts for the qwen3_next declaration
# ---------------------------------------------------------------------------


def _routing_config(cfg):
    from types import SimpleNamespace

    from lmdeploy.pytorch.disagg.config import EngineRole
    model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type='qwen3_next'),
                                   llm_config=None,
                                   model_paradigm='ar',
                                   state_cache_is_indexed=cfg.state_cache_is_indexed,
                                   state_cache_specs=list(cfg.state_cache_specs),
                                   enable_replayssm=cfg.enable_replayssm)
    cache_config = SimpleNamespace(window_size=-1,
                                   num_cpu_blocks=0,
                                   num_gpu_blocks=0,
                                   enable_replayssm=False,
                                   use_mooncake_store=False,
                                   kv_transfer_config=None,
                                   role=EngineRole.Hybrid,
                                   compact_state_capacity=SimpleNamespace())
    return model_config, cache_config


def test_routing_legacy_qwen3_next_is_ineligible():
    cfg, _ = _build('off')
    model_config, cache_config = _routing_config(cfg)
    enabled, reason = resolve_unified_pool_eligibility(model_config, cache_config, mode='auto')
    assert enabled is False
    assert reason == 'model does not declare indexed compact state specs'


@pytest.mark.parametrize('mode', ['auto', 'all'])
def test_routing_indexed_qwen3_next_is_eligible(mode):
    cfg, _ = _build(mode)
    model_config, cache_config = _routing_config(cfg)
    enabled, reason = resolve_unified_pool_eligibility(model_config, cache_config, mode=mode)
    assert enabled is True, reason


def test_routing_replayssm_excluded_in_v1():
    cfg, _ = _build('auto', enable_replayssm=True)
    assert cfg.enable_replayssm is True
    model_config, cache_config = _routing_config(cfg)
    cache_config.enable_replayssm = True
    enabled, reason = resolve_unified_pool_eligibility(model_config, cache_config, mode='auto')
    assert enabled is False
    assert reason == 'ReplaySSM excluded in v1'


def test_routing_dspark_gate_unchanged_for_qwen3_next():
    """DSpark remains gated by the v1 family rule; no code change, assertion
    only: DSpark prefix caching on a qwen3_next target is rejected by the
    ``family not in ('qwen3_5', 'qwen3_5_moe', 'glm5_next')`` rule inside
    ``dspark_utils.validate_dspark_prefix_config``."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.spec_decode.dspark_utils import validate_dspark_prefix_config
    model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type='qwen3_next'),
                                   llm_config=None,
                                   model_paradigm='ar',
                                   is_gated_delta=True,
                                   states_shapes=[(1, 2, 3)],
                                   state_cache_is_indexed=True,
                                   state_cache_specs=[SimpleNamespace(name='state_0', family='conv')],
                                   enable_replayssm=False)
    cache_config = SimpleNamespace(enable_prefix_caching=True,
                                   use_mooncake_store=False,
                                   compact_state_capacity=SimpleNamespace(),
                                   prefix_cache_decode_save_first=False,
                                   prefix_cache_decode_state_interval=0)
    specdecode_config = SimpleNamespace(method='dspark', model_config=SimpleNamespace())
    dist_config = SimpleNamespace(enable_microbatch=False)
    with pytest.raises(ValueError, match='requires a compact Qwen3.5 or GLM-5.3 target'):
        validate_dspark_prefix_config(model_config, cache_config, specdecode_config, dist_config)
