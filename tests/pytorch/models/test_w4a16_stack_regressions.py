# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""CPU-only regression tests for Track E (PR c5 #5169 and PR c10 #5215)."""

import ast
import importlib
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.config import DistConfig, QuantizationConfig
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.model_inputs import BuildModelContext, StepContextManager
from lmdeploy.pytorch.models.patch import build_model_context, build_model_from_hf_config

REPO_ROOT = Path(__file__).resolve().parents[3]


def _ct_config(ignore: list[str], ct_format: str = 'pack-quantized') -> QuantizationConfig:
    if ct_format == 'float-quantized':
        group = {
            'targets': ['Linear'],
            'input_activations': {
                'dynamic': True,
                'num_bits': 8,
                'strategy': 'token',
                'symmetric': True,
                'type': 'float',
            },
            'output_activations': None,
            'weights': {
                'dynamic': False,
                'group_size': None,
                'num_bits': 8,
                'strategy': 'channel',
                'symmetric': True,
                'type': 'float',
            },
        }
    elif ct_format == 'nvfp4-pack-quantized':
        group = {
            'targets': ['Linear'],
            'input_activations': None,
            'output_activations': None,
            'weights': {
                'dynamic': False,
                'group_size': 16,
                'num_bits': 4,
                'strategy': 'tensor_group',
                'symmetric': True,
                'type': 'float',
            },
        }
    else:
        group = {
            'targets': ['Linear'],
            'input_activations': None,
            'output_activations': None,
            'weights': {
                'dynamic': False,
                'group_size': 128,
                'num_bits': 4,
                'strategy': 'group',
                'symmetric': True,
                'type': 'int',
            },
        }
    hf_config = SimpleNamespace(quantization_config={
        'quant_method': 'compressed-tensors',
        'format': ct_format,
        'quantization_status': 'compressed',
        'config_groups': {'group_0': group},
        'ignore': list(ignore),
    })
    return QuantizationConfig.from_config(hf_config)


def _gptq_config(ignore: list[str]) -> QuantizationConfig:
    hf_config = SimpleNamespace(quantization_config={
        'quant_method': 'gptq',
        'bits': 4,
        'group_size': 128,
        'modules_to_not_convert': list(ignore),
    })
    return QuantizationConfig.from_config(hf_config)


def _fp8_config(ignore: list[str]) -> QuantizationConfig:
    hf_config = SimpleNamespace(quantization_config={
        'quant_method': 'fp8',
        'fmt': 'e4m3',
        'activation_scheme': 'dynamic',
        'weight_block_size': [128, 128],
        'modules_to_not_convert': list(ignore),
    })
    return QuantizationConfig.from_config(hf_config)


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


# ---------------------------------------------------------------------------
# T-C10-1: DeepseekV2DecoderLayer / DeepseekMTPModel and 5 DecoderLayers prefix
# ---------------------------------------------------------------------------


def test_deepseek_v2_decoder_layer_and_mtp_respect_prefix(monkeypatch):
    from lmdeploy.pytorch.models import deepseek_v2
    from lmdeploy.pytorch.models.deepseek_mtp import DeepseekMTPModel

    seen = []

    class _RecAttn(nn.Module):

        def __init__(self, *_a, prefix='', **_kw):
            super().__init__()
            seen.append(('attn', prefix))

    class _RecMLP(nn.Module):

        def __init__(self, *_a, prefix='', **_kw):
            super().__init__()
            seen.append(('mlp', prefix))

    monkeypatch.setattr(deepseek_v2, 'DeepseekV2Attention', _RecAttn)
    monkeypatch.setattr(deepseek_v2, 'DeepseekV2MLP', _RecMLP)

    cfg = SimpleNamespace(
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        use_mla=True,
        n_routed_experts=None,
        first_k_dense_replace=10,
        moe_layer_freq=1,
        vocab_size=64,
        pad_token_id=0,
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        qk_rope_head_dim=16,
        max_position_embeddings=128,
        rope_theta=10000,
    )

    deepseek_v2.DeepseekV2DecoderLayer(cfg, 2, device=torch.device('meta'))
    deepseek_v2.DeepseekV2DecoderLayer(cfg, 2, device=torch.device('meta'), prefix='draft.layers.2')
    assert seen == [
        ('attn', 'model.layers.2.self_attn'),
        ('mlp', 'model.layers.2.mlp'),
        ('attn', 'draft.layers.2.self_attn'),
        ('mlp', 'draft.layers.2.mlp'),
    ]

    seen.clear()
    DeepseekMTPModel(cfg, StepContextManager(), dtype=torch.bfloat16, device=torch.device('meta'))
    assert seen == [
        ('attn', 'model.layers.2.self_attn'),
        ('mlp', 'model.layers.2.mlp'),
    ]

    seen.clear()
    DeepseekMTPModel(cfg, StepContextManager(), dtype=torch.bfloat16, device=torch.device('meta'), prefix='spec')
    assert seen == [
        ('attn', 'spec.model.layers.2.self_attn'),
        ('mlp', 'spec.model.layers.2.mlp'),
    ]


@pytest.mark.parametrize(
    ('module_name', 'layer_cls', 'attn_name', 'mlp_name'),
    [
        ('lmdeploy.pytorch.models.glm4_moe', 'Glm4MoeDecoderLayer', 'Glm4MoeAttention', 'Glm4MoeMLP'),
        ('lmdeploy.pytorch.models.qwen2', 'Qwen2DecoderLayer', 'Qwen2Attention', 'Qwen2MLP'),
        ('lmdeploy.pytorch.models.qwen2_moe', 'Qwen2MoeDecoderLayer', 'Qwen2MoeAttention', 'Qwen2MoeMLP'),
        ('lmdeploy.pytorch.models.qwen2_vl', 'Qwen2DecoderLayer', 'Qwen2Attention', 'Qwen2MLP'),
        ('lmdeploy.pytorch.models.sdar', 'SDARDecoderLayer', 'SDARAttention', 'SDARMLP'),
    ],
)
def test_decoder_layers_respect_and_default_prefix(monkeypatch, module_name, layer_cls, attn_name, mlp_name):
    mod = importlib.import_module(module_name)
    seen = []

    class _Rec(nn.Module):

        def __init__(self, tag, prefix):
            super().__init__()
            seen.append((tag, prefix))

    monkeypatch.setattr(mod, attn_name, lambda *_a, prefix='', **_kw: _Rec('attn', prefix))
    monkeypatch.setattr(mod, mlp_name, lambda *_a, prefix='', **_kw: _Rec('mlp', prefix))

    cfg = SimpleNamespace(
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        first_k_dense_replace=5,
        mlp_only_layers=[0, 1, 2, 3],
        num_experts=0,
        decoder_sparse_step=1,
    )
    cls = getattr(mod, layer_cls)
    cls(cfg, 1, device=torch.device('meta'))
    cls(cfg, 1, device=torch.device('meta'), prefix='custom.layers.1')
    assert seen == [
        ('attn', 'model.layers.1.self_attn'),
        ('mlp', 'model.layers.1.mlp'),
        ('attn', 'custom.layers.1.self_attn'),
        ('mlp', 'custom.layers.1.mlp'),
    ]


# ---------------------------------------------------------------------------
# T-C10-2: llama4.py Maverick FP8 protection & prefixes
# ---------------------------------------------------------------------------


def _tiny_llama4_cfg():
    from transformers.models.llama4 import Llama4Config, Llama4TextConfig, Llama4VisionConfig

    return Llama4Config(
        text_config=Llama4TextConfig(
            hidden_size=32,
            intermediate_size=32,
            intermediate_size_mlp=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=2,
            interleave_moe_layer_step=2,
            num_local_experts=2,
            num_experts_per_tok=1,
            vocab_size=64,
            pad_token_id=0,
            max_position_embeddings=256,
        ),
        vision_config=Llama4VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=1,
            image_size=32,
            patch_size=8,
            num_channels=3,
            vision_output_dim=32,
        ),
    )


def test_llama4_update_quant_config_matrix():
    from lmdeploy.pytorch.models.llama4 import Llama4ForConditionalGeneration

    # Float-quantized CT (official Llama-4-Maverick-17B-128E-Instruct-FP8) -> smooth_quant FP8.
    cfg = _tiny_llama4_cfg()
    maverick_qc = _ct_config(['language_model.lm_head'], ct_format='float-quantized')
    cfg.quantization_config = maverick_qc.hf_quant_config
    Llama4ForConditionalGeneration._update_quant_config(cfg)
    assert cfg.text_config.quantization_config == {
        'quant_dtype': 'float8_e4m3fn',
        'quant_method': 'smooth_quant',
    }
    updated_qc = Llama4ForConditionalGeneration.update_quant_config(maverick_qc)
    assert updated_qc.quant_method == 'smooth_quant'
    assert updated_qc.quant_dtype == torch.float8_e4m3fn

    # Packed CT / NVFP4 / GPTQ / AWQ are preserved untouched.
    for qc in (
        _ct_config(['language_model.lm_head'], ct_format='pack-quantized'),
        _ct_config(['language_model.lm_head'], ct_format='nvfp4-pack-quantized'),
        _gptq_config(['language_model.lm_head']),
        QuantizationConfig.from_config(
            SimpleNamespace(quantization_config={'quant_method': 'awq', 'bits': 4, 'group_size': 128})
        ),
    ):
        cfg = _tiny_llama4_cfg()
        cfg.quantization_config = qc.hf_quant_config
        Llama4ForConditionalGeneration._update_quant_config(cfg)
        assert cfg.text_config.quantization_config == qc.hf_quant_config
        assert Llama4ForConditionalGeneration.update_quant_config(qc) is qc


@pytest.mark.parametrize('via_helper', [True, False])
def test_llama4_maverick_fp8_routes_experts_smooth_quant_and_keeps_dense_unquantized(monkeypatch, via_helper):
    from lmdeploy.pytorch.models import llama4
    from lmdeploy.pytorch.models.patch import get_build_model_context

    attn_qcs = []
    mlp_calls = []
    moe_ctx_methods = []

    class _RecAttn(nn.Module):

        def __init__(self, _cfg, _idx, prefix='', quant_config=None, **_kw):
            super().__init__()
            attn_qcs.append((prefix, quant_config))

    class _RecMLP(nn.Module):

        def __init__(self, _cfg, prefix='', quant_config=None, **_kw):
            super().__init__()
            mlp_calls.append((prefix, quant_config))

    def fake_build_fused_moe(*_a, prefix='', quant_config=None, **_kw):
        bm_qc = get_build_model_context().quant_config
        moe_ctx_methods.append((prefix, quant_config, bm_qc.quant_method, bm_qc.quant_dtype))
        return nn.Identity()

    monkeypatch.setattr(llama4, 'Llama4TextAttention', _RecAttn)
    monkeypatch.setattr(llama4, 'Llama4TextMLP', _RecMLP)
    monkeypatch.setattr(llama4, 'build_fused_moe', fake_build_fused_moe)
    monkeypatch.setattr(llama4, 'Llama4VisionModel', lambda *_a, **_kw: nn.Identity())
    monkeypatch.setattr(llama4, 'Llama4MultiModalProjector', lambda *_a, **_kw: nn.Identity())
    monkeypatch.setattr(llama4, 'Llama4InputProcessor', lambda *_a, **_kw: object())

    cfg = _tiny_llama4_cfg()
    cfg.architectures = ['Llama4ForConditionalGeneration']
    maverick_qc = _ct_config(['language_model.lm_head'], ct_format='float-quantized')
    cfg.quantization_config = maverick_qc.hf_quant_config
    bm_ctx = BuildModelContext(quant_config=maverick_qc)
    if via_helper:
        build_model_from_hf_config(cfg, dtype=torch.bfloat16, device=torch.device('meta'), build_model_ctx=bm_ctx)
    else:
        with build_model_context(bm_ctx):
            llama4.Llama4ForConditionalGeneration(
                cfg, StepContextManager(), dtype=torch.bfloat16, device=torch.device('meta')
            )

    assert attn_qcs and all(p.startswith('language_model.model.layers.') and qc is None for p, qc in attn_qcs)
    assert mlp_calls and all(qc is None for _, qc in mlp_calls)
    assert len(moe_ctx_methods) == 1
    prefix, passed_qc, ctx_method, ctx_dtype = moe_ctx_methods[0]
    assert prefix == 'language_model.model.layers.1.feed_forward.experts'
    assert passed_qc['quant_method'] == 'smooth_quant'
    assert ctx_method == 'smooth_quant'
    assert ctx_dtype == torch.float8_e4m3fn


def test_llama4_ct_and_gptq_pass_quant_config_to_shared_expert_and_default_causal_lm_prefix(monkeypatch):
    from lmdeploy.pytorch.models import llama4

    shared_qcs = []
    seen_prefixes = []

    class _RecMLP(nn.Module):

        def __init__(self, _cfg, prefix='', quant_config=None, **_kw):
            super().__init__()
            shared_qcs.append((prefix, quant_config))

    monkeypatch.setattr(llama4, 'Llama4TextMLP', _RecMLP)
    monkeypatch.setattr(llama4, 'build_fused_moe', lambda *_a, **_kw: nn.Identity())

    for qc in (_ct_config(['lm_head']).hf_quant_config, _gptq_config(['lm_head']).hf_quant_config):
        shared_qcs.clear()
        text_cfg = _tiny_llama4_cfg().text_config
        text_cfg.quantization_config = qc
        llama4.Llama4TextMoe(text_cfg, prefix='model.layers.1.feed_forward', device=torch.device('meta'))
        assert shared_qcs == [('model.layers.1.feed_forward.shared_expert', qc)]

    # Standalone Llama4ForCausalLM defaults prefix to ''.
    monkeypatch.setattr(
        llama4,
        'Llama4TextModel',
        lambda _c, prefix='', **_kw: seen_prefixes.append(('model', prefix)) or nn.Identity(),
    )
    monkeypatch.setattr(
        llama4,
        'build_rowwise_linear',
        lambda *_a, prefix='', **_kw: seen_prefixes.append(('head', prefix)) or nn.Identity(),
    )
    llama4.Llama4ForCausalLM(_tiny_llama4_cfg().text_config, StepContextManager(), device=torch.device('meta'))
    assert seen_prefixes == [('model', ''), ('head', 'lm_head')]


# ---------------------------------------------------------------------------
# T-C10-3: deepseek_v2 avoids importing lmdeploy.turbomind & skips metadata
# ---------------------------------------------------------------------------


def test_deepseek_v2_import_and_mla_permute_do_not_load_turbomind():
    code = (
        'import sys, torch; '
        'from lmdeploy.pytorch.models import deepseek_v2; '
        'assert "lmdeploy.turbomind" not in sys.modules; '
        'assert "lmdeploy.turbomind._turbomind" not in sys.modules; '
        'w = torch.zeros((16, 16), dtype=torch.int32); '
        'deepseek_v2._permute_mla_rotary_weight("layer.q_proj.qweight", w, 128, 64, torch.device("cpu")); '
        'assert "lmdeploy.turbomind" not in sys.modules'
    )
    proc = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # Verify inlined nibble order stays identical to ct_repack.AWQ_NIBBLE_ORDER via AST (no import).
    ct_tree = ast.parse((REPO_ROOT / 'lmdeploy/turbomind/ct_repack.py').read_text())
    ct_order = None
    for node in ct_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == 'AWQ_NIBBLE_ORDER':
                    ct_order = ast.literal_eval(node.value)
    from lmdeploy.pytorch.models.deepseek_v2 import _AWQ_NIBBLE_ORDER, _permute_mla_rotary_weight

    assert ct_order is not None
    assert _AWQ_NIBBLE_ORDER == ct_order

    # .weight_shape and .input_scale bypass permutation untouched.
    for suffix in ('.weight_shape', '.input_scale'):
        tensor = torch.tensor([1, 2, 3], dtype=torch.float32)
        out = _permute_mla_rotary_weight(f'layer.q_proj{suffix}', tensor, 128, 64, torch.device('cpu'))
        assert out is tensor


# ---------------------------------------------------------------------------
# T-C10-4: build_fused_moe prefix check & sound short-circuit
# ---------------------------------------------------------------------------


def test_build_fused_moe_prefix_check_and_sound_short_circuit():
    from lmdeploy.pytorch.nn import moe as moe_mod
    from lmdeploy.pytorch.nn.moe.default import FusedMoE

    prefix = 'model.layers.3.mlp.experts'
    sources = [f'{prefix}.{e}.{p}' for e in range(4) for p in ('gate_proj', 'up_proj', 'down_proj')]

    # CT group-level ignore returns dense directly.
    ct_group = _ct_config([prefix])
    with build_model_context(BuildModelContext(quant_config=ct_group)):
        out = moe_mod.build_fused_moe(
            16, 16, 4, 2, quant_config=ct_group.hf_quant_config, prefix=prefix, source_prefixes=sources,
            device=torch.device('meta'),
        )
    assert isinstance(out, FusedMoE)

    # CT regex rule targeting one source still runs scan and raises mixed ValueError.
    ct_regex = _ct_config([r're:^model\.layers\.3\.mlp\.experts\.0\.gate_proj$'])
    with build_model_context(BuildModelContext(quant_config=ct_regex)):
        with pytest.raises(ValueError, match='mixes excluded and quantized expert sources'):
            moe_mod.build_fused_moe(
                16, 16, 4, 2, quant_config=ct_regex.hf_quant_config, prefix=prefix, source_prefixes=sources,
                device=torch.device('meta'),
            )

    # GPTQ ancestor & exact group ignore -> dense; single expert projection -> mixed ValueError.
    for rule in ('model.layers.3.mlp', prefix):
        gptq_qc = _gptq_config([rule])
        with build_model_context(BuildModelContext(quant_config=gptq_qc)):
            out = moe_mod.build_fused_moe(
                16, 16, 4, 2, quant_config=gptq_qc.hf_quant_config, prefix=prefix, source_prefixes=sources,
                device=torch.device('meta'),
            )
        assert isinstance(out, FusedMoE)

    gptq_single = _gptq_config([f'{prefix}.0.gate_proj'])
    with build_model_context(BuildModelContext(quant_config=gptq_single)):
        with pytest.raises(ValueError, match='mixes excluded and quantized expert sources'):
            moe_mod.build_fused_moe(
                16, 16, 4, 2, quant_config=gptq_single.hf_quant_config, prefix=prefix, source_prefixes=sources,
                device=torch.device('meta'),
            )

    # FP8 rule containing prefix -> dense directly.
    fp8_hit = _fp8_config([f'{prefix}.0.up_proj'])
    with build_model_context(BuildModelContext(quant_config=fp8_hit)):
        out = moe_mod.build_fused_moe(
            16, 16, 4, 2, quant_config=fp8_hit.hf_quant_config, prefix=prefix, source_prefixes=sources,
            device=torch.device('meta'),
        )
    assert isinstance(out, FusedMoE)

    # FP8 GLM-5.3-Flash scale (1,509 rules x 42 layers x 864 sources) short-circuits quickly.
    glm_rules = [f'model.layers.{i // 35}.self_attn.proj_{i % 35}' for i in range(1509)]
    glm_qc = _fp8_config(glm_rules)
    start = time.perf_counter()
    for layer_idx in range(3, 45):
        lp = f'model.layers.{layer_idx}.mlp.experts'
        ls = [f'{lp}.{e}.{p}' for e in range(288) for p in ('gate_proj', 'up_proj', 'down_proj')]
        assert glm_qc.get_quant_method(lp, module_kind='moe') == 'fp8'
        assert moe_mod._can_skip_moe_source_scan(glm_qc, lp, ls) is True
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f'GLM-5.3-Flash MoE scan short-circuit took {elapsed:.3f}s'

    # Soundness guards: empty prefix, non-descendant source, and overridden get_quant_method cannot skip.
    assert moe_mod._can_skip_moe_source_scan(glm_qc, '', sources) is False
    assert moe_mod._can_skip_moe_source_scan(glm_qc, prefix, ['other.0.gate_proj']) is False

    class _CustomQC(QuantizationConfig):

        def get_quant_method(self, prefix: str = '', module_kind: str = 'linear'):
            return super().get_quant_method(prefix, module_kind)

    assert moe_mod._can_skip_moe_source_scan(_CustomQC(quant_method='fp8'), prefix, sources) is False


# ---------------------------------------------------------------------------
# T-C10-5: Remaining model/builder defects
# ---------------------------------------------------------------------------


def test_hy3_source_prefixes_and_qwen3_moe_logical_num_experts(monkeypatch):
    from lmdeploy.pytorch.models import hy3, qwen3_moe

    hy3_captured = {}
    monkeypatch.setattr(hy3, 'build_fused_moe', lambda *_a, **kw: hy3_captured.update(kw) or nn.Identity())
    monkeypatch.setattr(hy3, 'Hy3MLP', lambda *_a, **_kw: nn.Identity())
    monkeypatch.setattr(hy3, 'Hy3Router', lambda *_a, **_kw: nn.Identity())
    hy3_cfg = SimpleNamespace(
        hidden_size=16,
        moe_intermediate_size=8,
        num_experts=2,
        num_shared_experts=1,
        num_experts_per_tok=1,
        router_scaling_factor=1.0,
        enable_moe_fp32_combine=False,
    )
    hy3.Hy3MoE(hy3_cfg, layer_idx=0, prefix='model.layers.0.mlp', device=torch.device('meta'))
    assert hy3_captured['source_prefixes'] == [
        f'model.layers.0.mlp.experts.{e}.{p}'
        for e in range(2)
        for p in ('gate_proj', 'up_proj', 'down_proj')
    ]

    q3_captured = {}
    eplb_cfg = SimpleNamespace(dp=1, ep=1, tp=1, attn_tp=1, mlp_tp=1, moe_tp=1, world_size=1, enable_eplb=True)
    _patch_dist_config(monkeypatch, qwen3_moe, eplb_cfg, patch_tp_rank=False)
    monkeypatch.setattr(qwen3_moe.EPLBManager, 'get_dispatch_info', staticmethod(lambda **_kw: object()))
    monkeypatch.setattr(qwen3_moe.EPLBManager, 'num_physical_experts', staticmethod(lambda: 6))
    monkeypatch.setattr(qwen3_moe, 'build_fused_moe', lambda *_a, **kw: q3_captured.update(kw) or nn.Identity())
    monkeypatch.setattr(qwen3_moe, 'build_rowwise_linear', lambda *_a, **_kw: nn.Identity())
    monkeypatch.setattr(qwen3_moe, 'SoftmaxTopK', lambda *_a, **_kw: nn.Identity())
    q3_cfg = SimpleNamespace(
        hidden_size=16,
        moe_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
    )
    block = qwen3_moe.Qwen3MoeSparseMoeBlock(
        q3_cfg, layer_idx=0, prefix='model.layers.0.mlp', device=torch.device('meta')
    )
    assert block.num_experts == 6
    assert len(q3_captured['source_prefixes']) == 4 * 3


def test_linear_builders_fused_source_guards_and_cpu_resident(monkeypatch):
    from lmdeploy.pytorch.nn import linear as linear_mod

    qc = _ct_config(['my_q_proj', 'my_k_proj', 'my_v_proj', 'q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj'])
    assert linear_mod._fused_source_decisions(qc, '', 'qkv_proj', ['q_proj', 'k_proj', 'v_proj']) is None
    assert linear_mod._fused_source_decisions(qc, 'qkv_proj', '', ['q_proj', 'k_proj', 'v_proj']) is None
    assert linear_mod._fused_source_decisions(qc, 'my_qkv_proj', 'qkv_proj', ['q_proj', 'k_proj', 'v_proj']) is None
    assert linear_mod._fused_source_decisions(qc, 'qkv_proj', 'qkv_proj', ['q_proj', 'k_proj', 'v_proj']) == [
        None, None, None
    ]

    # build_gateup_linear does not invoke _fused_source_decisions when prefix == ''.
    fp8_qc = _fp8_config(['gate_proj'])
    called = []
    orig = linear_mod._fused_source_decisions
    monkeypatch.setattr(linear_mod, '_fused_source_decisions', lambda *a, **kw: called.append(a) or orig(*a, **kw))
    with build_model_context(BuildModelContext(quant_config=QuantizationConfig())):
        linear_mod.build_gateup_linear(
            16, [16, 16], bias=False, device=torch.device('meta'), quant_config=fp8_qc.hf_quant_config, prefix=''
        )
    assert called == []

    # cpu_resident is forwarded for nvfp4/ct_fp8 in build_merged_colwise_linear and build_qkv_proj.
    forwarded = []
    monkeypatch.setattr(
        linear_mod, '_build_tm_quant_linear', lambda _qc, lane, **kw: forwarded.append((lane, kw)) or nn.Identity()
    )
    nvfp4_qc = _ct_config([], ct_format='nvfp4-pack-quantized')
    with build_model_context(BuildModelContext(quant_config=nvfp4_qc)):
        linear_mod.build_merged_colwise_linear(
            16, [16, 16], bias=False, quant_config=nvfp4_qc.hf_quant_config, prefix='p', cpu_resident=False
        )
        linear_mod.build_qkv_proj(
            16, 2, 2, 8, bias=False, quant_config=nvfp4_qc.hf_quant_config, prefix='qkv_proj', cpu_resident=False
        )
    assert forwarded[0][1]['cpu_resident'] is False
    assert forwarded[1][1]['qkv_args']['cpu_resident'] is False


def test_deepseek_v4_and_minicpmv26_head_prefixes(monkeypatch):
    from lmdeploy.pytorch.models import deepseek_v4, minicpmv26

    # DeepSeek-V4 uses 'head' (check source argument without needing full V4 config construction).
    v4_tree = ast.parse((REPO_ROOT / 'lmdeploy/pytorch/models/deepseek_v4.py').read_text())
    head_prefix_args = []
    for node in ast.walk(v4_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'build_lm_head':
            for kw in node.keywords:
                if kw.arg == 'prefix':
                    head_prefix_args.append(ast.unparse(kw.value))
    assert head_prefix_args == ["add_prefix('head', '')"]
    assert deepseek_v4.DeepseekV4ForCausalLM is not None

    # MiniCPMV26 passes 'llm.lm_head'.
    seen = []
    monkeypatch.setattr(minicpmv26, 'MiniCPMV26Model', lambda *_a, **_kw: nn.Identity())
    monkeypatch.setattr(
        minicpmv26, 'build_rowwise_linear', lambda *_a, prefix='', **_kw: seen.append(prefix) or nn.Identity()
    )
    cfg = SimpleNamespace(hidden_size=16, vocab_size=32)
    minicpmv26.MiniCPMVForCausalLM(cfg, StepContextManager(), device=torch.device('meta'))
    assert seen == ['llm.lm_head']


@pytest.mark.parametrize(
    ('module_name', 'encoder_cls', 'layer_attr', 'expected_unit', 'needs_ctx'),
    [
        ('lmdeploy.pytorch.models.cogvlm', 'EVA2CLIPTransformer', 'EVA2CLIPTransformerLayer', 'layers.0', False),
        (
            'lmdeploy.pytorch.models.interns1_pro_time_series',
            'InternS1ProTimeSeriesEncoder',
            'WhisperEncoderLayer',
            'layers.0',
            False,
        ),
        ('lmdeploy.pytorch.models.internvl', 'InternVisionEncoder', 'InternVisionEncoderLayer', 'layers.0', False),
        ('lmdeploy.pytorch.models.internvl3_hf', 'InternVLVisionEncoder', 'InternVLVisionLayer', 'layer.0', False),
        ('lmdeploy.pytorch.models.siglip', 'SiglipEncoder', 'SiglipEncoderLayer', 'layers.0', True),
    ],
)
def test_five_encoders_avoid_leading_dot_when_prefix_empty(
    monkeypatch, module_name, encoder_cls, layer_attr, expected_unit, needs_ctx
):
    mod = importlib.import_module(module_name)
    seen = []
    monkeypatch.setattr(mod, layer_attr, lambda *_a, prefix='', **_kw: seen.append(prefix) or nn.Identity())
    cfg = SimpleNamespace(
        num_hidden_layers=1,
        encoder_layers=1,
        d_model=16,
        num_mel_bins=8,
        max_source_positions=16,
        scale_embedding=False,
        ts_adapt_in_dim=8,
        ts_adapt_out_dim=8,
    )
    cls = getattr(mod, encoder_cls)
    if needs_ctx:
        cls(cfg, ctx_mgr=StepContextManager(), device=torch.device('meta'), prefix='')
        cls(cfg, ctx_mgr=StepContextManager(), device=torch.device('meta'), prefix='vis')
    else:
        cls(cfg, device=torch.device('meta'), prefix='')
        cls(cfg, device=torch.device('meta'), prefix='vis')
    assert seen == [expected_unit, f'vis.{expected_unit}']


def test_add_language_root_rules_and_update_quant_config_gptq_and_up_proj():
    from lmdeploy.pytorch.models.utils.model import DeployModelMixin, add_language_root_rules

    qc = SimpleNamespace(ignored_layers=[
        'language_model.model.layers.0.self_attn.q_proj',
        r're:^language_model\.lm_head$',
        r're:language_model\.model\.layers\.0\..*',
        're:^language_model.model.layers.1.mlp$',
        r're:^language_model\.',
        'language_model.',
        r're:^vision_model\..*',
    ])
    add_language_root_rules(qc, 'language_model.')
    assert 'model.layers.0.self_attn.q_proj' in qc.ignored_layers
    assert r're:^lm_head$' in qc.ignored_layers
    assert r're:model\.layers\.0\..*' in qc.ignored_layers
    assert 're:^model.layers.1.mlp$' in qc.ignored_layers
    # Never emit catch-all or empty rules.
    assert 're:^' not in qc.ignored_layers
    assert 're:' not in qc.ignored_layers
    assert '' not in qc.ignored_layers
    assert r're:^vision_model\..*' in qc.ignored_layers

    qc_repl = SimpleNamespace(ignored_layers=[r're:^model\.language_model\.layers\.0\..*'])
    add_language_root_rules(qc_repl, 'model.language_model.', 'model.')
    assert r're:^model\.layers\.0\..*' in qc_repl.ignored_layers

    class _Renamed(DeployModelMixin):

        @classmethod
        def rename_weight(cls, name: str) -> str:
            return name.replace('model.language_model.', 'model.')

    # GPTQ keeps both checkpoint and renamed spellings without densifying from a single projection.
    gptq_qc = SimpleNamespace(
        quant_method='gptq',
        ignored_layers=[
            'model.language_model.layers.0.mlp.experts.0.gate_proj',
            'model.language_model.layers.0.mlp.experts.0.up_proj',
            'model.language_model.layers.0.mlp.experts.0.down_proj',
            'model.language_model.layers.0.mlp.experts.0.w1',
            'model.language_model.layers.0.mlp.up_proj',
            'model.language_model.layers.0.self_attn.q_proj',
        ],
    )
    updated_gptq = _Renamed.update_quant_config(gptq_qc)
    assert 'model.layers.0.mlp.experts' not in updated_gptq.ignored_layers
    assert 'model.language_model.layers.0.mlp.experts' not in updated_gptq.ignored_layers
    assert 'model.layers.0.mlp.gate_up_proj' not in updated_gptq.ignored_layers
    assert 'model.layers.0.self_attn.qkv_proj' not in updated_gptq.ignored_layers
    assert 'model.layers.0.mlp.experts.0.up_proj' in updated_gptq.ignored_layers
    assert 'model.language_model.layers.0.mlp.experts.0.up_proj' in updated_gptq.ignored_layers

    # AWQ still expands .up_proj symmetrically with .gate_proj.
    awq_qc = SimpleNamespace(
        quant_method='awq',
        ignored_layers=[
            'model.layers.0.mlp.up_proj',
            'model.layers.1.mlp.experts.0.up_proj',
        ],
    )
    updated_awq = DeployModelMixin.update_quant_config(awq_qc)
    assert 'model.layers.0.mlp.gate_up_proj' in updated_awq.ignored_layers
    assert 'model.layers.1.mlp.experts' in updated_awq.ignored_layers


@pytest.mark.parametrize('is_decoding', [True, False])
def test_deepseek_v2_forward_yield_reshapes_3d_shared_states(is_decoding):
    from lmdeploy.pytorch.models.deepseek_v2 import DeepseekV2DecoderLayer

    layer = DeepseekV2DecoderLayer.__new__(DeepseekV2DecoderLayer)
    nn.Module.__init__(layer)
    layer.input_layernorm = lambda x: x
    layer.self_attn = lambda hidden_states, **_kw: hidden_states
    layer.post_attention_layernorm = lambda x, r: (x, r)

    class _FakeExperts:

        def renormalize(self, w):
            return w

        def before_dispatch(self, _s):
            pass

        def dispatch(self, s):
            return s

        def wait(self, _s):
            pass

        def gemm(self, s):
            return s

        def combine(self, s):
            return {'hidden_states': torch.full(s['raw_hidden_shape'], 2.0)}

    layer.mlp = SimpleNamespace(
        gate=lambda x: (torch.ones(x.shape[0], 1), torch.zeros(x.shape[0], 1, dtype=torch.long)),
        experts=_FakeExperts(),
        shared_experts=lambda x: torch.full_like(x, 3.0).unsqueeze(0),
    )

    gen = layer.forward_yield(
        torch.zeros(2, 3, 4),
        rotary_pos_emb=(None, None),
        past_key_value=None,
        attn_metadata=SimpleNamespace(is_decoding=is_decoding),
    )
    with pytest.raises(StopIteration) as exc_info:
        while True:
            next(gen)
    out, _ = exc_info.value.value
    assert out.shape == (2, 3, 4)
    torch.testing.assert_close(out, torch.full_like(out, 5.0))


def test_deepseek_v4_and_hy3_reshape_3d_shared_states():
    from lmdeploy.pytorch.models.deepseek_v4 import MoE as V4MoE
    from lmdeploy.pytorch.models.hy3 import Hy3MoE

    v4 = V4MoE.__new__(V4MoE)
    nn.Module.__init__(v4)
    v4.dim = 4
    v4.gate = lambda x, _ids: (torch.ones(x.shape[0], 1), torch.zeros(x.shape[0], 1, dtype=torch.long))
    v4.experts = lambda x, *_a: torch.full_like(x, 2.0)
    v4.shared_experts = lambda x: torch.full_like(x, 3.0).unsqueeze(0)
    out_v4 = v4(torch.zeros(2, 3, 4), torch.zeros(2, 3, dtype=torch.long))
    assert out_v4.shape == (2, 3, 4)
    torch.testing.assert_close(out_v4, torch.full_like(out_v4, 5.0))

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
