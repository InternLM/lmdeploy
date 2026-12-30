# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.config import BackendConfig


def test_removed_env_cannot_enable_cli_default_or_python_off(monkeypatch):
    import os
    import subprocess
    import sys

    # The old setting was read during import. A fresh interpreter is essential.
    monkeypatch.setenv('LMDEPLOY_ENABLE_BATCH_INVARIANT', '1')
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    subprocess.run([sys.executable, '-c', """
import argparse, os
from lmdeploy.cli.utils import ArgumentHelper
from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
parser = argparse.ArgumentParser()
ArgumentHelper.enable_batch_invariant(parser)
assert parser.parse_args(['--enable-batch-invariant']).enable_batch_invariant
for value in (parser.parse_args([]).enable_batch_invariant, False):
    cfg = PytorchEngineConfig(max_batch_size=4, enable_batch_invariant=value)
    ConfigBuilder.prepare_cuda_mode(cfg)
    effective = ConfigBuilder.update_engine_config(cfg)
    assert not effective.enable_batch_invariant
    assert not ConfigBuilder.build_backend_config(effective).enable_batch_invariant
assert policy._cuda_engine_mode is False and 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
"""], check=True, env=os.environ.copy())


def test_config_flag_and_backend_propagation(monkeypatch):
    from lmdeploy.pytorch.engine import config_builder as mod
    calls = []
    monkeypatch.setattr(mod, 'apply_backend_policy', lambda device, cfg: calls.append((device, cfg)))
    original = PytorchEngineConfig(max_batch_size=4, enable_batch_invariant=True)
    updated = mod.ConfigBuilder.update_engine_config(original)
    assert updated.enable_batch_invariant
    assert original is not updated
    assert calls[0][0] == 'cuda'
    assert calls[0][1].enable_batch_invariant


@pytest.mark.parametrize('kwargs', [dict(ep=2), dict(enable_eplb=True), dict(dcp=2, tp=2), dict(quant_policy=8)])
def test_unsupported_configs_fail_before_policy(monkeypatch, kwargs):
    from lmdeploy.pytorch.engine import config_builder as mod
    monkeypatch.setattr(mod, 'apply_backend_policy', lambda *args: pytest.fail('policy applied before validation'))
    with pytest.raises(ValueError, match='enable_batch_invariant'):
        mod.ConfigBuilder.update_engine_config(PytorchEngineConfig(enable_batch_invariant=True, **kwargs))


def test_non_cuda_rejected():
    with pytest.raises(ValueError, match='CUDA'):
        PytorchEngineConfig(enable_batch_invariant=True, device_type='ascend')


def test_policy_rejects_late_env_change(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as mod
    monkeypatch.setattr(mod, '_cuda_engine_mode', None)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    monkeypatch.setattr(mod, '_cuda_initialized', lambda: True)
    with pytest.raises(RuntimeError, match='already initialized'):
        mod.apply_batch_invariant_policy(BackendConfig(enable_batch_invariant=True))


def test_disabled_policy_is_noop(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as mod
    monkeypatch.setattr(mod, '_set_torch_precision_policy', lambda: pytest.fail('disabled policy mutated torch'))
    mod.apply_batch_invariant_policy(BackendConfig())


def test_fa3_metadata_split_policy(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.attention import fa3
    calls = []
    monkeypatch.setattr(fa3, '_get_meta_flashattn', lambda **kw: calls.append(kw))
    ctx = SimpleNamespace(model_config=SimpleNamespace(block_size=64, dtype=torch.bfloat16),
                          input_ids=torch.zeros(1, 2), is_decoding=True)
    meta = SimpleNamespace(q_seqlens=torch.ones(2), kv_seqlens=torch.ones(2, dtype=torch.int32),
                           block_offsets=torch.zeros(2, 4, dtype=torch.int32))
    for enabled in (False, True):
        monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', enabled)
        fa3.build_fa3_metadata(meta, ctx, num_heads_q=8, num_heads_kv=2, head_size=128, sliding_window=None)
        assert calls[-1]['num_splits'] == int(enabled)
        assert fa3.FA3AttentionMetaBuilder._needs_scheduler(ctx, meta) == enabled


def test_fa3_standard_uses_fixed_split_only_when_enabled(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.attention.fa3 import FA3Impl
    impl = FA3Impl.__new__(FA3Impl)
    impl.scale, impl.causal, impl.sliding_window, impl.logit_softcapping = 1.0, True, None, 0.0
    calls = []
    impl._get_scheduler_metadata = lambda _: None
    impl.flash_attn_with_kvcache_v3 = lambda q, *args, **kw: (calls.append(kw) or q)
    impl.paged_attention_fwd = lambda q, *args, **kw: (calls.append(kw) or q)
    q = torch.zeros(2, 4, 16)
    meta = SimpleNamespace(quant_policy=0, block_offsets=None, kv_seqlens=torch.ones(2, dtype=torch.int32),
                           cu_seqlens_q=None)
    for enabled in (False, True):
        monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', enabled)
        assert impl._decoding_standard(q, q, q, meta, 1).shape == q.shape
        assert calls[-1].get('num_splits') == (1 if enabled else None)


@pytest.mark.parametrize('enabled', [False, True])
def test_glm_short_prefill_dispatch_is_batch_independent(enabled):
    from lmdeploy.pytorch.models.glm5_next import Glm5NextSparseAttention
    layer = Glm5NextSparseAttention.__new__(Glm5NextSparseAttention)
    torch.nn.Module.__init__(layer)
    layer.enable_batch_invariant = enabled
    layer.kv_lora_rank, layer.v_head_dim, layer.index_topk = 4, 4, 2048
    selected = []
    layer._kpool_indices = lambda *args, **kwargs: selected.append(kwargs['return_indices'])
    layer._forward_prefill_mha = lambda *args: 'dense'
    layer._absorbed_query = lambda query, heads: query
    layer.decode_attn_fwd = SimpleNamespace(forward=lambda query, *args, **kwargs: query)
    layer.vc = lambda query, output: output.copy_(query)
    q = torch.zeros(3, 2, 4)
    for max_length in (100, 2049):
        result = layer._forward_attention(
            q, q, q, q, q, past_key_value=[q, q],
            attn_metadata=SimpleNamespace(is_decoding=False, max_kv_seqlen=max_length),
            tail_k=None, tail_score=None, state_ids=None)
        expect_sparse = enabled or max_length > 2048
        assert selected[-1] == expect_sparse
        assert isinstance(result, torch.Tensor) == expect_sparse


def test_fa3_graph_metadata_uses_same_split_on_capture_and_replay(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.attention import fa3
    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    splits = []
    monkeypatch.setattr(fa3, '_get_meta_flashattn',
                        lambda **kw: (splits.append(kw['num_splits']) or torch.zeros(4, dtype=torch.int32)))
    builder = fa3.FA3AttentionMetaBuilder(8, 2, 128, 128, (-1, -1), True, False)
    inputs = dict(q_seqlens=torch.ones(2), kv_seqlens=torch.ones(2, dtype=torch.int32),
                  block_offsets=torch.zeros(2, 4, dtype=torch.int32))
    ctx = SimpleNamespace(model_config=SimpleNamespace(block_size=64, dtype=torch.bfloat16))
    graph = SimpleNamespace(decode_query_len=1, num_blocks=4, block_size=64)
    buffer = builder.make_cudagraph_buffer(graph, inputs, ctx)
    builder.fill_cudagraph_buffer(graph, inputs, ctx, buffer)
    assert splits == [1, 1]


def test_quantized_model_rejected_before_weight_loading():
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    agent = SimpleNamespace(backend_config=BackendConfig(enable_batch_invariant=True),
                            dist_config=DistConfig(),
                            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type='other'),
                                                        quant_config=SimpleNamespace(quant_method='fp8')))
    with pytest.raises(ValueError, match='quantized model weights'):
        BaseModelAgent._build_model(agent)


@pytest.mark.parametrize('language_only', [False, True])
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_glm_model_scope_guard(language_only, dtype):
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration
    from lmdeploy.pytorch.models.patch import build_model_context
    with build_model_context(BuildModelContext(enable_batch_invariant=True, language_model_only=language_only)):
        with pytest.raises(ValueError, match='BF16 activations'):
            Glm5NextForConditionalGeneration(None, None, dtype=dtype)


@pytest.mark.parametrize('language_only', [False, True])
def test_glm_bf16_reaches_vision_factory_without_language_guard(monkeypatch, language_only):
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models import glm5_next as mod
    from lmdeploy.pytorch.models.patch import build_model_context

    class ReachedVisionFactory(Exception):
        pass

    def vision(*args, **kwargs):
        raise ReachedVisionFactory

    monkeypatch.setattr(mod, 'Glm5NextVisionModel', vision)
    monkeypatch.setattr(mod, 'Glm5NextInputProcessor', lambda *args, **kwargs: object())
    config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=45, num_experts_per_tok=8),
                             vision_config=SimpleNamespace())
    with build_model_context(BuildModelContext(enable_batch_invariant=True, language_model_only=language_only)):
        with pytest.raises(ReachedVisionFactory):
            mod.Glm5NextForConditionalGeneration(config, None, dtype=torch.bfloat16)


@pytest.mark.parametrize('decoding', [False, True])
def test_dense_mla_invariant_guard(monkeypatch, decoding):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.attention.mla import FlashMLAImpl
    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    impl = FlashMLAImpl.__new__(FlashMLAImpl)
    with pytest.raises(RuntimeError, match='dense FlashMLA'):
        if decoding:
            impl._forward_decoding(None, None, None)
        else:
            impl._forward_prefill(None, None, None, None)


@pytest.mark.parametrize('change', [{}, {'quant_dtype': torch.float8_e5m2}, {'weight_block_size': [64, 128]},
                                    {'activation_scheme': 'static'}, {'scale_fmt': 'ue8m0'}, {'quant_method': 'awq'}])
def test_glm_fp8_quantization_scope(change):
    from lmdeploy.pytorch.backends.cuda.batch_invariant import validate_batch_invariant_quantization
    from lmdeploy.pytorch.config import QuantizationConfig
    args = dict(quant_method='fp8', quant_dtype=torch.float8_e4m3fn, weight_block_size=[128, 128],
                activation_scheme='dynamic')
    args.update(change)
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type='glm5_next'), dtype=torch.bfloat16,
                            quant_config=QuantizationConfig(**args))
    if change:
        with pytest.raises(ValueError, match='quantized model weights'):
            validate_batch_invariant_quantization(model)
    else:
        validate_batch_invariant_quantization(model)


@pytest.mark.parametrize('field,value', [
    (None, None), ('tp_size', 1), ('fp32_lm_head', False),
    ('num_hidden_layers', 48), ('model_type', 'qwen3_5'), ('fp8_quant_scope', None),
    ('lmdeploy_patched', False), ('activation_scheme', 'static'), ('quant_dtype', torch.float8_e5m2),
    ('weight_block_size', (64, 128)), ('dtype', torch.float16),
])
def test_qwen35_online_moe_only_bi_scope(field, value):
    from lmdeploy.pytorch.backends.cuda.batch_invariant import validate_batch_invariant_quantization
    from lmdeploy.pytorch.config import QuantizationConfig

    topology = dict(tp_size=4, dp_size=1, ep_size=1)
    text = SimpleNamespace(num_hidden_layers=40, hidden_size=2048, num_experts=256, num_experts_per_tok=8)
    hf = SimpleNamespace(model_type='qwen3_5_moe', text_config=text, quantization_config={'lmdeploy_patched': True})
    quant = QuantizationConfig(quant_method='fp8', activation_scheme='dynamic', quant_dtype=torch.float8_e4m3fn,
                               fp8_quant_scope='moe_only', weight_block_size=[128, 128])
    model = SimpleNamespace(hf_config=hf, quant_config=quant, dtype=torch.bfloat16, fp32_lm_head=True)
    if field is None:
        validate_batch_invariant_quantization(model, **topology)
        # Official block-FP8 checkpoints do not carry online conversion metadata.
        hf.quantization_config = {}
        quant.fp8_quant_scope = None
        model.fp32_lm_head = False
        for tp in (1, 2, 4, 8):
            validate_batch_invariant_quantization(model, tp_size=tp)
        validate_batch_invariant_quantization(model, dp_size=4, tp_size=1, ep_size=4)
        validate_batch_invariant_quantization(model, dp_size=2, tp_size=2, ep_size=1)
        return
    if field in topology:
        topology[field] = value
    elif field in hf.quantization_config:
        hf.quantization_config[field] = value
    else:
        obj = next(obj for obj in (model, hf, text, quant) if hasattr(obj, field))
        setattr(obj, field, value)
    with pytest.raises(ValueError, match='quantized model weights'):
        validate_batch_invariant_quantization(model, **topology)


@pytest.mark.parametrize('provider,available', [('triton', True), ('gluon', True), ('auto', False)])
def test_fp8_provider_guard(monkeypatch, provider, available):
    from lmdeploy.pytorch.backends.blockedf8_modules import LinearBlockedF8BuildSpec
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules as mod
    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    monkeypatch.setattr(mod, 'blocked_fp8_gemm_backend', provider)
    monkeypatch.setattr(mod, '_supports_deep_gemm', lambda *a: available)
    spec = LinearBlockedF8BuildSpec(4096, 1024, 128, False, torch.bfloat16, torch.float8_e4m3fn, None)
    with pytest.raises(RuntimeError, match='validated auto provider'):
        mod._build_linear_blocked_f8(spec)


@pytest.mark.parametrize('backend', ['default', 'deepgemm_mega_moe'])
@pytest.mark.parametrize('dp,ep,tp,attn', [(4, 4, 1, 1), (2, 4, 2, 2), (4, 4, 2, 1), (4, 8, 2, 2), (2, 8, 4, 4)])
def test_bi_ep_config_supported(monkeypatch, backend, dp, ep, tp, attn):
    from lmdeploy.pytorch.engine import config_builder as mod
    monkeypatch.setattr(mod, 'apply_backend_policy', lambda *args: None)
    config = PytorchEngineConfig(enable_batch_invariant=True, dp=dp, ep=ep, tp=tp,
                                 max_batch_size=8, moe_backend=backend)
    dist = mod.ConfigBuilder.build_dist_config(mod.ConfigBuilder.update_engine_config(config))
    assert (dist.attn_tp, dist.mlp_tp, dist.moe_tp) == (attn, tp, 1)


@pytest.mark.parametrize('kwargs', [dict(attn_tp_size=1), dict(mlp_tp_size=3), dict(moe_tp_size=2)])
def test_bi_ep_rejects_incompatible_groups(monkeypatch, kwargs):
    from lmdeploy.pytorch.engine import config_builder as mod
    monkeypatch.setattr(mod, 'apply_backend_policy', lambda *args: pytest.fail('unsupported'))
    config = PytorchEngineConfig(enable_batch_invariant=True, dp=2, ep=4, tp=2, **kwargs)
    with pytest.raises(ValueError, match='enable_batch_invariant'):
        mod.ConfigBuilder.update_engine_config(config)


def test_dp4ep4_microbatch_outside_scope(monkeypatch):
    from lmdeploy.pytorch.engine import config_builder as mod
    monkeypatch.setattr(mod, 'apply_backend_policy', lambda *args: pytest.fail('unsupported'))
    with pytest.raises(ValueError, match='without microbatch'):
        mod.ConfigBuilder.update_engine_config(
            PytorchEngineConfig(enable_batch_invariant=True, dp=4, ep=4, enable_microbatch=True))


@pytest.mark.parametrize('ep', [4, 8])
@pytest.mark.parametrize('supported', [False, True])
def test_bf16_ep_scope(ep, supported):
    from lmdeploy.pytorch.backends.cuda.batch_invariant import validate_batch_invariant_quantization
    from lmdeploy.pytorch.config import QuantizationConfig
    model = SimpleNamespace(quant_config=QuantizationConfig(), dtype=torch.bfloat16,
                            hf_config=SimpleNamespace(model_type='glm5_next' if supported else 'other'))
    if supported:
        validate_batch_invariant_quantization(model, ep_size=ep)
    else:
        with pytest.raises(ValueError, match='BF16 EP'):
            validate_batch_invariant_quantization(model, ep_size=ep)


@pytest.mark.parametrize('kwargs', [dict(tp=4, enable_microbatch=True)])
def test_non_ep_topology_holes_rejected_before_policy(monkeypatch, kwargs):
    from lmdeploy.pytorch.engine import config_builder as mod
    monkeypatch.setattr(mod, 'apply_backend_policy', lambda *args: pytest.fail('unsupported policy applied'))
    with pytest.raises(ValueError, match='microbatch'):
        mod.ConfigBuilder.update_engine_config(PytorchEngineConfig(enable_batch_invariant=True, **kwargs))


@pytest.mark.parametrize('kwargs', [dict(dp=2, tp=4), dict(dp=4, tp=4), dict(dp=2, tp=1, mlp_tp_size=4)])
def test_dp_tp_without_ep_allowed_under_bi(monkeypatch, kwargs):
    from lmdeploy.pytorch.engine import config_builder as mod
    monkeypatch.setattr(mod, 'apply_backend_policy', lambda *args: None)
    cfg = mod.ConfigBuilder.update_engine_config(PytorchEngineConfig(enable_batch_invariant=True, **kwargs))
    assert cfg.enable_batch_invariant is True


@pytest.mark.parametrize('quant_name,allowed', [
    ('NONE', True), ('FP8', True), ('FP8_E5M2', True), ('INT4', False), ('INT8', False),
])
def test_bi_quant_policy_scope(monkeypatch, quant_name, allowed):
    from lmdeploy.pytorch.config import QuantPolicy
    from lmdeploy.pytorch.engine import config_builder as mod
    quant_policy = getattr(QuantPolicy, quant_name)
    monkeypatch.setattr(mod, 'apply_backend_policy', lambda *args: None)
    cfg = PytorchEngineConfig(enable_batch_invariant=True, quant_policy=quant_policy)
    if allowed:
        assert mod.ConfigBuilder.update_engine_config(cfg).quant_policy == quant_policy
    else:
        with pytest.raises(ValueError, match='quantized KV cache'):
            mod.ConfigBuilder.update_engine_config(cfg)


@pytest.mark.parametrize('first', [False, True])
def test_process_mode_rejects_mixed_engines(monkeypatch, first):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.engine.config_builder import ConfigBuilder

    monkeypatch.setattr(policy, '_cuda_engine_mode', None)
    monkeypatch.setattr(policy, '_cuda_initialized', lambda: False)
    for name in ('CUBLAS_WORKSPACE_CONFIG', 'CUBLASLT_WORKSPACE_SIZE'):
        monkeypatch.delenv(name, raising=False)
    cfg = PytorchEngineConfig(max_batch_size=1, enable_batch_invariant=first)
    ConfigBuilder.prepare_cuda_mode(cfg)
    ConfigBuilder.prepare_cuda_mode(cfg)
    with pytest.raises(RuntimeError, match='separate process'):
        ConfigBuilder.update_engine_config(PytorchEngineConfig(max_batch_size=1, enable_batch_invariant=not first))
    assert policy._cuda_engine_mode == first


def test_vl_sets_cublas_before_images(monkeypatch):
    import os

    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.serve.core.vl_async_engine import VLAsyncEngine
    from lmdeploy.vl import engine

    monkeypatch.setattr(policy, '_cuda_engine_mode', None)
    monkeypatch.setattr(policy, '_cuda_initialized', lambda: False)
    for name in ('CUBLAS_WORKSPACE_CONFIG', 'CUBLASLT_WORKSPACE_SIZE'):
        monkeypatch.delenv(name, raising=False)

    class AtVisionBoundary(Exception):
        pass

    def check(*args, **kwargs):
        assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':16:8'
        assert os.environ['CUBLASLT_WORKSPACE_SIZE'] == '1'
        raise AtVisionBoundary

    monkeypatch.setattr(engine, 'ImageEncoder', check)
    with pytest.raises(AtVisionBoundary):
        VLAsyncEngine('unused', backend='pytorch',
                      backend_config=PytorchEngineConfig(enable_batch_invariant=True))


@pytest.mark.parametrize('bi', [False, True])
@pytest.mark.parametrize('size', [17, 2047, 2048, 2049])
def test_short_dsa_producer(monkeypatch, bi, size):
    score = bi or size > 2048
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.nsa import TritonNSAIndexFP8Impl

    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', bi)
    impl = object.__new__(TritonNSAIndexFP8Impl)
    impl._allow_short_prefill_scoring_skip = True
    impl.topk = 2048
    indices = torch.tensor([[0]])
    impl._score_and_select = lambda *args: indices
    meta = SimpleNamespace(is_decoding=False, global_max_kv_seqlen=size, max_kv_seqlen=size)
    got = impl._maybe_score_and_select(None, None, None, meta)
    assert got is (indices if score else None)

    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import FlashMLAImpl, FlashMLASparseImpl
    attn = object.__new__(FlashMLASparseImpl)
    attn.dcp_world_size, attn.mla_index_topk = 1, impl.topk
    attn._flatten_prefill_kv_cache = lambda *a, **kw: (None, None)
    attn._prefill_sparse = lambda q, k, idx, m: idx
    monkeypatch.setattr(FlashMLAImpl, '_forward_prefill', lambda *a, **kw: 'dense')
    output = attn._forward_prefill(torch.ones(1), None, None, meta, nsa_indices=got)
    if score:
        assert output is indices
    else:
        assert output == 'dense'


@pytest.mark.parametrize('bi', [False, True])
def test_kpool_target_rejected_only_for_bi(tmp_path, bi):
    from peft import LoraConfig
    from safetensors.torch import save_file

    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.glm5_next import Glm5NextSparseAttention
    from lmdeploy.pytorch.models.patch import add_adapters, build_model_context

    config = SimpleNamespace(hidden_size=256, index_n_heads=2, index_head_dim=128, index_topk=2048,
                             q_lora_rank=128, index_kpool=4)
    model = torch.nn.Module()
    model.ctx_mgr = None
    # Resolve the real target linear through named_modules and a local PEFT config.
    with build_model_context(BuildModelContext(enable_batch_invariant=bi)):
        model.indexer = Glm5NextSparseAttention._build_indexer(None, config, 0, torch.bfloat16, 'cpu')
    LoraConfig(r=1, lora_alpha=1, target_modules=['weights_proj']).save_pretrained(tmp_path)
    prefix = 'base_model.model.indexer.weights_proj.'
    save_file({prefix + 'lora_A.weight': torch.ones(1, config.hidden_size),
               prefix + 'lora_B.weight': torch.full((config.index_n_heads, 1), 2.)},
              str(tmp_path / 'adapter_model.safetensors'))
    if bi:
        with pytest.raises(ValueError, match='KPool weights_proj LoRA'):
            add_adapters(model, {'delta': str(tmp_path)}, device=torch.device('cpu'))
        assert not model.indexer.weights_proj.lora_adapters
    else:
        add_adapters(model, {'delta': str(tmp_path)}, device=torch.device('cpu'))
        adapter = model.indexer.weights_proj.lora_adapters['weights_proj']
        assert (adapter.lora_A == 1).all() and (adapter.lora_B == 2).all()


@pytest.mark.parametrize('role', ['kv_consumer', 'kv_producer', 'kv_both'])
@pytest.mark.parametrize('mode', ['off', 'flag'])
def test_mooncake_store_preserves_bi_policy(mode, role):
    """Real CUDA policy initialization is irreversible within the test
    process."""
    import subprocess
    import sys

    subprocess.run([sys.executable, '-c', """
import sys
from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
from lmdeploy.pytorch.engine import config_builder as mod

mode, role = sys.argv[1:]
cfg = PytorchEngineConfig(max_batch_size=4, enable_batch_invariant=mode == 'flag',
                          kv_transfer_config={'kv_connector': 'MooncakeStoreConnector', 'kv_role': role})
updated = mod.ConfigBuilder.update_engine_config(cfg)
assert updated.kv_transfer_config.kv_role == role
assert updated.enable_batch_invariant == (mode == 'flag')
assert policy.is_batch_invariant_policy_enabled() == (mode == 'flag')
""", mode, role], check=True)
