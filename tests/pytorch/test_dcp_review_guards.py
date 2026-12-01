# Copyright (c) OpenMMLab. All rights reserved.
"""Construction-time coverage for unsupported DCP attention/cache layouts."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
from lmdeploy.pytorch.backends.attention import PagedAttentionBuildSpec
from lmdeploy.pytorch.config import CacheConfig, DistConfig, ModelConfig
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder


@pytest.mark.parametrize('model', ['DeepseekV2Model', 'DeepseekV32Model', 'KimiK2Model'])
def test_dcp_rejects_moe_microbatch_before_weights(model):
    from lmdeploy.pytorch.distributed import get_dist_manager
    from lmdeploy.pytorch.models.deepseek_v2 import DeepseekV2Model
    from lmdeploy.pytorch.models.deepseek_v32 import DeepseekV32Model
    from lmdeploy.pytorch.models.kimi_k2_language import KimiK2Model

    models = {cls.__name__: cls for cls in (DeepseekV2Model, DeepseekV32Model, KimiK2Model)}
    manager = get_dist_manager()
    cfg = DistConfig(tp=4, dp=2, ep=4, dcp=2, enable_microbatch=True)
    with manager.context(replace(manager.current_context(), dist_config=cfg)):
        with pytest.raises(ValueError, match=r'DCP with --enable-microbatch.*Omit --enable-microbatch\.$'):
            models[model](SimpleNamespace(first_k_dense_replace=1, num_hidden_layers=2))


def test_rejected_moe_build_restores_lm_head_dtype():
    import torch

    from lmdeploy.pytorch.distributed import get_dist_manager
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.patch import build_model_context, build_model_from_hf_config, get_build_model_context
    from lmdeploy.pytorch.nn import ParallelLMHead

    manager = get_dist_manager()
    cfg = DistConfig(tp=4, dp=2, ep=4, dcp=2, enable_microbatch=True)
    model = SimpleNamespace(architectures=['DeepseekV3ForCausalLM'], first_k_dense_replace=1, num_hidden_layers=2)
    device = torch.device('meta')
    previous = get_build_model_context()
    outer = BuildModelContext(fp32_lm_head=False)
    with build_model_context(outer):
        with manager.context(replace(manager.current_context(), dist_config=cfg)):
            with pytest.raises(ValueError, match='DCP with --enable-microbatch'):
                build_model_from_hf_config(model, dtype=torch.bfloat16, device=device,
                                           build_model_ctx=BuildModelContext(fp32_lm_head=True))
        head = ParallelLMHead(32, 8, dtype=torch.bfloat16, device=device, is_tp=False)
        assert head.weight.dtype == torch.bfloat16
        assert get_build_model_context() is outer
    assert get_build_model_context() is previous


@pytest.mark.parametrize('dp,dcp,microbatch,dense_layers', [
    (2, 2, False, 1),  # Ordinary DP + DCP.
    (2, 1, True, 1),   # Ordinary DP microbatch.
    (1, 2, True, 1),   # The engine only enables the split on a DP step.
    (2, 2, True, 2),   # No layers remain after the dense prefix.
])
def test_moe_microbatch_compatible_config(dp, dcp, microbatch, dense_layers):
    from lmdeploy.pytorch.distributed import get_dist_manager
    from lmdeploy.pytorch.models.deepseek_v2 import validate_moe_microbatch

    manager = get_dist_manager()
    cfg = DistConfig(tp=4, dp=dp, ep=4, dcp=dcp, enable_microbatch=microbatch)
    with manager.context(replace(manager.current_context(), dist_config=cfg)):
        validate_moe_microbatch(SimpleNamespace(num_hidden_layers=2, first_k_dense_replace=dense_layers))


def test_glm_dsa_dcp_microbatch_keeps_full_batch(monkeypatch):
    import torch

    from lmdeploy.pytorch.distributed import get_dist_manager
    from lmdeploy.pytorch.models.glm_moe_dsa import GlmMoeDsaModel

    # One lightweight layer is enough to reach the model's forward selection.
    monkeypatch.setattr(GlmMoeDsaModel, 'decoder_layer_cls', torch.nn.Identity)
    cfg = SimpleNamespace(num_hidden_layers=1, first_k_dense_replace=0, hidden_size=16, vocab_size=32, pad_token_id=0,
                          qk_rope_head_dim=8, max_position_embeddings=128, rope_theta=10000, rms_norm_eps=1e-6,
                          index_topk=512)
    manager = get_dist_manager()
    dist_cfg = DistConfig(tp=4, dp=2, ep=4, dcp=2, enable_microbatch=True)
    with manager.context(replace(manager.current_context(), dist_config=dist_cfg)), torch.device('meta'):
        model = GlmMoeDsaModel(cfg, dtype=torch.bfloat16, device=torch.device('meta'))
    model.forward = Mock()
    metadata = object()
    ids = torch.tensor([[1, 2, 3, 4]])
    assert model.forward_microbatch(input_ids=ids, attn_metadata=metadata) is model.forward.return_value
    model.forward.assert_called_once()
    assert model.forward.call_args.kwargs['input_ids'] is ids
    assert model.forward.call_args.kwargs['attn_metadata'] is metadata


@pytest.mark.parametrize('window', [None, -1, (-1, -1), 16, (16, 0), (-1, 16)])
@pytest.mark.parametrize('dcp', [1, 2])
def test_effective_layer_window_guard(monkeypatch, window, dcp):
    from lmdeploy.pytorch import distributed
    from lmdeploy.pytorch.backends.cuda import attention
    from lmdeploy.pytorch.backends.cuda.attention import cp

    monkeypatch.setattr(distributed, 'get_dcp_world_rank', lambda: (dcp, 0))
    monkeypatch.setattr(attention, '_enable_fa3', lambda *args: False)
    dense = Mock()
    dcp_impl = Mock()
    monkeypatch.setattr(attention, 'TritonAttentionImpl', dense)
    monkeypatch.setattr(cp, 'DCPAttentionImpl', dcp_impl)
    spec = PagedAttentionBuildSpec(
        num_heads=4, head_dim=128, scale=None, num_kv_heads=1, v_head_dim=128,
        alibi=False, sliding_window=window, logit_softcapping=0.0, causal=True,
        use_flash_mla=False, mla_index_topk=None, learnable_sink=False, block_sparse_size=1)
    # A global layer can build even when the next local layer must fail. This
    # exercises mixed-window models whose model-wide window is disabled.
    attention._build_paged_attention(replace(spec, sliding_window=-1))
    if dcp > 1 and window not in (None, -1, (-1, -1)):
        with pytest.raises(ValueError, match=r'sliding_window=.*Use dcp=1'):
            attention._build_paged_attention(spec)
        assert dcp_impl.call_count == 1
    else:
        attention._build_paged_attention(spec)
        assert (dcp_impl if dcp > 1 else dense).call_count == 2


@pytest.mark.parametrize('dcp', [1, 2])
def test_noncausal_gqa_guard(monkeypatch, dcp):
    from lmdeploy.pytorch import distributed
    from lmdeploy.pytorch.backends.cuda import attention

    monkeypatch.setattr(distributed, 'get_dcp_world_rank', lambda: (dcp, 0))
    monkeypatch.setattr(attention, '_enable_fa3', lambda *args: False)
    dense = Mock()
    monkeypatch.setattr(attention, 'TritonAttentionImpl', dense)
    spec = PagedAttentionBuildSpec(
        num_heads=4, head_dim=128, scale=None, num_kv_heads=1, v_head_dim=128,
        alibi=False, sliding_window=None, logit_softcapping=0.0, causal=False,
        use_flash_mla=False, mla_index_topk=None, learnable_sink=False, block_sparse_size=1)
    if dcp > 1:
        with pytest.raises(ValueError, match=r'causal=False.*Use dcp=1'):
            attention._build_paged_attention(spec)
        dense.assert_not_called()
    else:
        attention._build_paged_attention(spec)
        assert dense.call_args.kwargs['causal'] is False


@pytest.mark.parametrize('dcp', [1, 2, 4, 8])
@pytest.mark.parametrize('method,arch', [
    ('dflash', 'DFlashDraftModel'),
    ('dspark', 'Qwen3DSparkModel'),
    ('eagle3', 'Eagle3LlamaForCausalLM'),
    ('eagle3', 'Eagle3DeepseekV2ForCausalLM'),
    ('deepseek_mtp', None),
])
def test_speculative_dcp_layout_guard(monkeypatch, tmp_path, dcp, method, arch):
    from lmdeploy.pytorch.spec_decode import config as module

    monkeypatch.setattr(module, 'config_from_pretrained',
                        lambda *args, **kwargs: SimpleNamespace(architectures=[arch]))
    build_draft = Mock()
    monkeypatch.setattr(module.SpecDecodeConfig, 'from_config', build_draft)
    dist_config = DistConfig(tp=8, dcp=dcp)
    incompatible = dcp > 1 and (method in ('dflash', 'dspark') or arch == 'Eagle3LlamaForCausalLM')
    kwargs = dict(target_model='target',
                  speculative_config=SpeculativeConfig(method=method, model=str(tmp_path), num_speculative_tokens=4),
                  engine_config=PytorchEngineConfig(tp=8, dcp=dcp),
                  cache_config=CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=8),
                  dist_config=dist_config)
    if incompatible:
        with pytest.raises(ValueError, match=r'(dflash|dspark|draft_arch=Eagle3LlamaForCausalLM).*dcp=1'):
            ConfigBuilder.build_specdecode_config(**kwargs)
        build_draft.assert_not_called()
    else:
        ConfigBuilder.build_specdecode_config(**kwargs)
        assert build_draft.call_args.kwargs['dist_config'].dcp == dcp


@pytest.mark.parametrize('method', ['deepseek_mtp', 'qwen3_5_mtp'])
def test_mtp_draft_preserves_dp_replica_and_kv_page_layout(monkeypatch, tmp_path, method):
    load_model = Mock()
    monkeypatch.setattr(ModelConfig, 'from_pretrained', load_model)
    engine = PytorchEngineConfig(tp=8, dp=2, dp_rank=1, ep=8, dcp=2)
    target = DistConfig.from_engine_config(engine)
    cache = CacheConfig(max_batches=4, block_size=64, dcp=2, num_cpu_blocks=0, num_gpu_blocks=8)
    spec = SpeculativeConfig(method=method, num_speculative_tokens=2)
    draft = ConfigBuilder.build_specdecode_config(str(tmp_path), spec, engine, cache, target)

    assert load_model.call_args.kwargs['dist_config'] == target
    assert draft.dist_config == target
    assert (draft.dist_config.attn_tp, draft.dist_config.dp_rank, draft.dist_config.dcp) == (4, 1, 2)
    assert (draft.cache_config.block_size, draft.cache_config.dcp, draft.cache_config.num_gpu_blocks) == (64, 2, 8)
