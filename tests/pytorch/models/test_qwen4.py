# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner
from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.config import BackendConfig, CacheConfig, ModelConfig, QuantizationConfig
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.layout import ContiguousStateCacheLayout, PackedStateCacheLayout
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.cache_engine.schema import build_state_cache_tensor_specs
from lmdeploy.pytorch.engine.cache_engine.view import NamedCacheView
from lmdeploy.pytorch.engine.model_agent.agent import model_forward
from lmdeploy.pytorch.model_inputs import BuildModelContext, ModelInputs
from lmdeploy.pytorch.models.patch import build_patched_model
from lmdeploy.pytorch.models.qwen3_vl import Qwen3VLVisionModel, Qwen3VLVisionPatchEmbed
from lmdeploy.pytorch.models.qwen4 import Qwen4GatedRMSNorm, Qwen4MoeTopKRouter
from lmdeploy.pytorch.models.qwen4_attention import Qwen4Attention, Qwen4Indexer
from lmdeploy.pytorch.nn.moe.blocked_fp8 import FusedMoEBlockedF8
from lmdeploy.pytorch.nn.moe.default import FusedMoE
from lmdeploy.pytorch.strategies.ar import ARStrategyFactory


def _config(fp8=False):
    config = PretrainedConfig(model_type='qwen4_moe', architectures=['Qwen4MoeForConditionalGeneration'],
                              tie_word_embeddings=False)
    config.text_config = PretrainedConfig(
        model_type='qwen4_moe_text',
        dtype='bfloat16',
        hidden_size=128,
        hidden_act='silu',
        num_hidden_layers=4,
        layer_types=['linear_attention', 'linear_attention', 'full_attention', 'linear_attention'],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        mamba_ssm_dtype='float32',
        output_gate_type='sigmoid',
        rms_norm_eps=1e-6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        indexer_head_dim=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        partial_rotary_factor=0.25,
        max_position_embeddings=256,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        hc_count=2,
        hc_lowrank=8,
        vocab_size=128,
        bos_token_id=2,
        eos_token_id=2,
        pad_token_id=None,
        ple_layer_ids=[2],
        ngram_size=3,
        ple_embed_dim=128,
        ngram_vocab_size_base=32,
        heads_per_ngram=2,
        ple_conv_kernel_size=4,
        split_ngram_parts=2,
        make_ngram_vocab_size_divisible_by=4,
    )
    if fp8:
        config.quantization_config = dict(quant_method='fp8', activation_scheme='dynamic', weight_block_size=[128, 128])
    return config


def _build_cpu_model(fp8=False, *, multimodal=False, language_model_only=False, device=None, **text_overrides):
    config = _config(fp8)
    if multimodal:
        config.vision_config = PretrainedConfig(
            hidden_size=32, intermediate_size=64, hidden_act='gelu_pytorch_tanh',
            out_hidden_size=128, num_heads=4, num_position_embeddings=16, depth=1,
            patch_size=2, temporal_patch_size=2, in_channels=3, spatial_merge_size=2,
            deepstack_visual_indexes=[])
        config.image_token_id = 127
        config.text_config.rope_parameters = dict(
            rope_type='default', mrope_section=[11, 11, 10], mrope_interleaved=True)
    config.text_config.update(text_overrides)
    model_config = AutoModelConfigBuilder.build(config, device_type='cuda', language_model_only=language_model_only)
    model_config.dtype = torch.bfloat16
    build_ctx = BuildModelContext(language_model_only=language_model_only,
                                  state_cache_is_indexed=model_config.state_cache_is_indexed,
                                  quant_config=QuantizationConfig.from_config(config))
    cpu = torch.device('cpu') if device is None else device
    model = build_patched_model(model_config, device=cpu, build_model_ctx=build_ctx)
    return model, model_config


@pytest.mark.parametrize('numerics, message', [('unknown', 'must be default or hopper_reference'),
                                               ('hopper_reference', 'requires an NVIDIA SM90 GPU')])
def test_qwen4_rejects_unsupported_numerics_on_cpu(numerics, message):
    config = _config()
    config.lmdeploy_qwen4_numerics = numerics
    model_config = AutoModelConfigBuilder.build(config, device_type='cuda')
    model_config.dtype = torch.bfloat16
    with pytest.raises(ValueError, match=message):
        build_patched_model(model_config, device=torch.device('cpu'))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Requires CUDA SM90')
def test_qwen4_hopper_reference_is_selected_per_model():
    from lmdeploy.pytorch.config import override_hf_config

    def build(hopper_reference, value_head_dim=128):
        config = _config()
        config.text_config.linear_key_head_dim = 128
        config.text_config.linear_value_head_dim = value_head_dim
        model_config = AutoModelConfigBuilder.build(config, device_type='cuda')
        model_config.dtype = torch.bfloat16
        if hopper_reference:
            override_hf_config(model_config.hf_config, {'lmdeploy_qwen4_numerics': 'hopper_reference'})
        build_ctx = BuildModelContext(state_cache_is_indexed=True)
        return build_patched_model(model_config, build_model_ctx=build_ctx)

    default, reference = build(False), build(True)
    for model, expected in ((default, False), (reference, True), (build(False), False)):
        for module_type, count in ((Qwen4GatedRMSNorm, 3), (Qwen4Attention, 1), (Qwen4Indexer, 1)):
            modes = [module.hopper_reference for module in model.modules() if isinstance(module, module_type)]
            assert modes == [expected] * count
    with pytest.raises(ValueError, match='128-wide GDN value heads'):
        build(True, value_head_dim=64)


@pytest.mark.parametrize('spec_options', [
    {'is_draft_model': True},
    {'spec_method': 'qwen3_5_mtp'},
    {'num_spec_tokens': 1},
])
def test_qwen4_rejects_speculative_config(spec_options):
    with pytest.raises(ValueError, match='Qwen4 does not yet support speculative decoding'):
        ModelConfig.from_hf_config(_config(), device_type='cuda', **spec_options)


@pytest.mark.parametrize('sparse_kind', ['full_attention', 'indexed_attention'])
def test_qwen4_config_uses_indexed_state_and_operator_block_caches(sparse_kind):
    config = _config()
    config.text_config.layer_types[2] = sparse_kind
    model_config = AutoModelConfigBuilder.build(config, device_type='cuda')
    assert model_config.llm_config is config.text_config
    assert model_config.num_layers == 4
    assert model_config.num_key_value_heads == 1
    assert model_config.is_gated_delta and model_config.state_cache_is_indexed
    assert model_config.reserve_dsa_score_workspace
    assert not model_config.use_standard_kv_cache
    assert [(spec.name, spec.shape, spec.dtype, list(spec.layer_ids)) for spec in model_config.state_cache_specs] == [
        ('state_0', (128, 3), torch.bfloat16, [0, 1, 3]),
        ('state_1', (2, 32, 32), torch.float32, [0, 1, 3]),
        ('qwen4_ple_tokens', (2, ), torch.int64, [1]),
        ('qwen4_ple_conv', (9, 256), torch.bfloat16, [1]),
    ]
    with pytest.raises(ValueError, match='quant_policy=0'):
        model_config.update_cache_config_func(CacheConfig(1, 64, 0, 0, quant_policy=QuantPolicy.FP8))
    with pytest.raises(ValueError, match='tp=1'):
        AutoModelConfigBuilder.build(config, tp=2)
    config.quantization_config = dict(quant_method='modelopt', quant_algo='MIXED_PRECISION')
    with pytest.raises(ValueError, match='official dynamic'):
        AutoModelConfigBuilder.build(config)


def test_qwen4_local_prefix_config_requires_full_qsa_pages():
    from lmdeploy.messages import KVTransferConfig
    from lmdeploy.pytorch.disagg.config import EngineRole

    model_config = AutoModelConfigBuilder.build(_config(), device_type='cuda')
    assert model_config.prefix_caching_unsupported_reason is None
    cache = CacheConfig(2, 64, 0, 16, enable_prefix_caching=True, prefill_save_alignment=64)
    model_config.update_cache_config_func(cache)
    assert cache.enable_prefix_caching and cache.prefix_cache_block_aligned and cache.prefix_cache_exact_kv
    cache.prefill_save_alignment = 68
    with pytest.raises(ValueError, match='prefill_save_alignment'):
        model_config.update_cache_config_func(cache)

    cache.enable_prefix_caching = False
    model_config.update_cache_config_func(cache)
    cache.enable_prefix_caching = True
    cache.prefill_save_alignment = 64
    cache.role = EngineRole.Prefill
    with pytest.raises(ValueError, match='without KV transfer'):
        model_config.update_cache_config_func(cache)
    cache.role = EngineRole.Hybrid
    cache.kv_transfer_config = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    with pytest.raises(ValueError, match='without KV transfer'):
        model_config.update_cache_config_func(cache)


@pytest.mark.parametrize(
    'batch,length,overrides,eligible,width', [
        (1, 64, {}, True, 64),
        (2, 65, {}, True, 128),
        (2, 2051, {}, True, 2051),
        (2, 2052, {}, True, 2051),
        (3, 24, {}, True, 64),
        (4, 16416, {}, True, 2051),
        (4, 20480, {}, True, 2051),
        (4, 20481, {}, False, None),
        (5, 24, {}, False, None),
        (8, 8192, {'capture_sizes': [8, 16, 32]}, True, 2051),
        (16, 8193, {'capture_sizes': [8, 16, 32]}, True, 2051),
        (32, 9216, {'capture_sizes': [8, 16, 32]}, True, 2051),
        (15, 9216, {'capture_sizes': [8, 16, 32]}, False, None),
        (29, 9216, {'capture_sizes': [8, 16, 29, 32]}, True, 2051),
        (32, 20481, {'capture_sizes': [8, 16, 32]}, False, None),
        (33, 9216, {'capture_sizes': [32, 33]}, False, None),
        (1, 24, {'capture_sizes': [2]}, False, None),
        (3, 24, {'capture_sizes': [1, 2, 4]}, False, None),
        (3, 24, {'capture_sizes': [3, 4]}, True, 64),
        (2, 24, {'is_decoding': False}, False, None),
        (2, 24, {'max_q_seqlen': 2}, False, None),
        (2, 24, {'ssm_state_meta': None}, False, None),
    ])
def test_qwen4_full_graph_dispatch(monkeypatch, batch, length, overrides, eligible, width):
    monkeypatch.setattr('lmdeploy.pytorch.models.qwen4_attention.qsa_graph_tile_size', lambda: 64)
    model, _ = _build_cpu_model()
    state_ids = torch.arange(batch)
    inputs = torch.zeros((1, batch), dtype=torch.long)
    context_kwargs = dict(is_decoding=True, dp_meta=None, enable_microbatch=False, max_q_seqlen=1,
                          max_kv_seqlen=length, q_seqlens=torch.ones(batch, dtype=torch.long),
                          ssm_state_meta=SSMStateMetadata(state_ids[:, None], state_ids, state_ids[:, None]),
                          ssm_prefill_meta=None)
    configured = overrides.get('capture_sizes')
    cache_config = CacheConfig(max(configured or [4]), 64, 0, 400, cudagraph_capture_batch_sizes=configured)
    context_kwargs['is_dummy'] = False
    context = SimpleNamespace(**(context_kwargs | overrides), cache_config=cache_config)
    with model.ctx_mgr.context(context):
        assert model.support_cuda_graph(inputs) is eligible
        if eligible:
            assert model.get_cudagraph_extra_key()[0] == width


def test_qwen4_competitive_graph_capacity_uses_only_usable_pages(monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.models.qwen4_attention.qsa_graph_tile_size', lambda: 64)
    model, _ = _build_cpu_model()
    state_ids = torch.arange(2)
    inputs = torch.zeros((1, 2), dtype=torch.long)
    cache = CacheConfig(2, 64, 0, 66, num_reserved_gpu_blocks=1)
    context = SimpleNamespace(is_decoding=True, is_dummy=True, dp_meta=None, enable_microbatch=False,
                              max_q_seqlen=1, max_kv_seqlen=1, q_seqlens=torch.ones(2, dtype=torch.long),
                              ssm_state_meta=SSMStateMetadata(state_ids[:, None], state_ids, state_ids[:, None]),
                              ssm_prefill_meta=None, cache_config=cache)
    assert model.get_decode_warmup_variants(2) == ({}, {'qsa_warmup_len': 2052}, {'qsa_warmup_len': 4097})
    assert model.get_decode_warmup_variants(4) == ({},)
    with model.ctx_mgr.context(context):
        assert model.support_cuda_graph(inputs, qsa_warmup_len=4097)
        assert model.get_cudagraph_extra_key(qsa_warmup_len=4097) == (2051, 1040)
        context.is_dummy = False
        context.max_kv_seqlen = 4160
        assert model.support_cuda_graph(inputs)
        assert model.get_cudagraph_extra_key() == (2051, 1040)
        context.max_kv_seqlen = 4161
        assert not model.support_cuda_graph(inputs)


@pytest.mark.parametrize('max_batches,configured,expected', [
    (4, None, [1, 2, 3, 4]),
    (4, [1, 3], [1, 3, 4]),
    (4, [1, 2, 4], [1, 2, 4]),
    (8, None, [1, 2, 3, 4]),
    (32, None, [1, 2, 3, 4]),
    (32, [1, 4, 7, 8, 16], [1, 4, 7, 8, 16, 32]),
    (40, [1, 4, 8, 16, 32], [1, 4, 8, 16, 32]),
])
def test_qwen4_runner_uses_exact_capture_batches(max_batches, configured, expected):
    runner = object.__new__(CUDAGraphRunner)
    runner.model, _ = _build_cpu_model()
    runner.cache_config = CacheConfig(max_batches, 64, 0, 400, cudagraph_capture_batch_sizes=configured)
    assert runner.get_capture_batch_sizes() == expected
    for batch in expected:
        assert runner._get_capture_tokens(batch) == batch


def test_qwen4_only_admits_new_graphs_with_device_headroom(monkeypatch):
    model, _ = _build_cpu_model()
    available = 0
    device = torch.device('cuda')
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (available, 100 * 1024**3))
    keys = [(3, True, False, 1, width) for width in range(64, 8 * 64 + 1, 64)]
    key = (3, True, False, 1, 9 * 64)
    assert not model.can_capture_cudagraph(key, (), device)
    available = 20 * 1024**3
    assert model.can_capture_cudagraph(key, (), device)
    assert not model.can_capture_cudagraph(key, keys, device)
    assert model.can_capture_cudagraph((3, True, False, 1, 2051, 5120), keys, device)


@pytest.mark.parametrize('fp8', [False, True])
@torch.inference_mode()
def test_qwen4_checkpoint_weight_formats(fp8):
    model, _ = _build_cpu_model(fp8)
    layer = model.model.layers[0]
    experts = layer.mlp.experts
    embedding_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    assert isinstance(layer.mlp.gate, Qwen4MoeTopKRouter)
    assert isinstance(experts, FusedMoEBlockedF8 if fp8 else FusedMoE)
    assert layer.mlp.shared_expert.gate_up_proj.weight.dtype == torch.bfloat16
    assert layer.linear_attn.in_proj_qkv.weight.dtype == torch.bfloat16
    assert layer.linear_attn.norm.activation == 'sigmoid'
    assert layer.linear_attn.conv1d.causal_conv1d_func.activation == 'silu'
    assert model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.dtype == embedding_dtype

    prefix = 'model.language_model.layers.0.'
    projection_b = torch.full((2, 128), 3, dtype=torch.bfloat16)
    projection_a = torch.full((2, 128), 7, dtype=torch.bfloat16)
    model.load_weights([(prefix + 'linear_attn.in_proj_a.weight', projection_a)])
    with pytest.raises(ValueError, match='checkpoint is missing'):
        model.process_weights_after_loading()
    model.load_weights([(prefix + 'linear_attn.in_proj_b.weight', projection_b)])
    torch.testing.assert_close(layer.linear_attn.in_proj_ba.weight, torch.cat([projection_b, projection_a]))

    if fp8:
        weight = torch.full((128, 128), 3, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = torch.tensor([[0.25]])
        gate = prefix + 'mlp.experts.1.gate_proj.'
        model.load_weights([(gate + 'weight_scale_inv', scale)])
        with pytest.raises(ValueError, match='must have dtype'):
            model.load_weights([(gate + 'weight', weight.bfloat16())])
        model.load_weights([(gate + 'weight', weight)])
        torch.testing.assert_close(experts.gate_up.weight[1, :128].float(), weight.float())
        torch.testing.assert_close(experts.gate_up.weight_scale_inv[1, :1], scale)
    else:
        weight = torch.arange(2, dtype=torch.bfloat16).view(-1, 1, 1).expand_as(experts.gate_up.weight).clone()
        model.load_weights([(prefix + 'mlp.experts.gate_up_proj', weight)])
        torch.testing.assert_close(experts.gate_up.weight, weight)

    with pytest.raises(ValueError, match='duplicate Qwen4 checkpoint tensor'):
        model.load_weights([(prefix + 'linear_attn.in_proj_b.weight', projection_b)])


@pytest.mark.parametrize('fp8', [False, True])
@torch.inference_mode()
def test_qwen4_vision_weights_stay_bf16(fp8):
    model, config = _build_cpu_model(fp8, multimodal=True, device='cpu')
    assert config.use_mrope
    assert model.visual.patch_embed.use_linear_projection
    param = model.visual.blocks[0].attn.qkv.weight
    key = 'model.visual.blocks.0.attn.qkv.weight'
    weight = torch.arange(param.numel()).reshape_as(param).remainder(13)
    with pytest.raises(ValueError, match='must be BF16'):
        model.load_weights([(key, weight.float())])
    model.load_weights([(key, weight.bfloat16())])
    torch.testing.assert_close(param, weight.bfloat16())
    with pytest.raises(ValueError, match='duplicate Qwen4 checkpoint tensor'):
        model.load_weights([(key, weight.bfloat16())])

    text_model, config = _build_cpu_model(fp8, multimodal=True, language_model_only=True)
    assert not config.use_mrope and text_model.visual is None
    text_model.load_weights([(key, weight.bfloat16())])


@torch.inference_mode()
def test_flattened_vision_patch_projection_preserves_checkpoint_layout():
    config = SimpleNamespace(patch_size=2, temporal_patch_size=2, in_channels=3, hidden_size=32)
    patch_embed = Qwen3VLVisionPatchEmbed(config, dtype=torch.bfloat16, use_linear_projection=True)
    pixels = torch.arange(96, dtype=torch.float32).reshape(4, 24) / 128 - 0.5
    weight = torch.arange(768, dtype=torch.float32).reshape(32, 3, 2, 2, 2) / 1024
    bias = torch.arange(32, dtype=torch.float32) / 32
    patch_embed.proj.weight.copy_(weight)
    patch_embed.proj.bias.copy_(bias)
    expected = torch.nn.functional.linear(pixels.bfloat16(), weight.bfloat16().flatten(1), bias.bfloat16())
    torch.testing.assert_close(patch_embed(pixels), expected, rtol=0, atol=0)

    qwen3_patch = Qwen3VLVisionPatchEmbed(config, dtype=torch.bfloat16)
    qwen3_patch.load_state_dict(patch_embed.state_dict(), strict=True)
    reference = qwen3_patch.proj(pixels.bfloat16().reshape(4, 3, 2, 2, 2)).reshape(4, 32)
    calls = []
    qwen3_patch.proj.register_forward_hook(lambda *_: calls.append(True))
    torch.testing.assert_close(qwen3_patch(pixels), reference, rtol=0, atol=0)
    assert calls == [True]


@torch.inference_mode()
def test_qwen4_vision_merger_gelu_negative_tail():
    model, _ = _build_cpu_model(multimodal=True)
    values = torch.tensor([-5.25, -3.140625, 0.0, 0.75], dtype=torch.bfloat16)
    expected = torch.nn.functional.gelu(values.double()).to(values.dtype)
    torch.testing.assert_close(model.visual.merger.act_fn(values), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Qwen4 vision rotary device arithmetic')
def test_qwen4_vision_rotary_builds_inverse_frequencies_on_device():
    config = PretrainedConfig(hidden_size=72, intermediate_size=128, hidden_act='gelu_pytorch_tanh',
                              out_hidden_size=128, num_heads=1, num_position_embeddings=16, depth=1,
                              patch_size=2, temporal_patch_size=2, in_channels=3, spatial_merge_size=2)
    vision = Qwen3VLVisionModel(config, dtype=torch.bfloat16, device='cuda', qwen4_numerics=True)
    exponents = torch.arange(0, 36, 2, device='cuda', dtype=torch.float32) / 36
    expected = (10000.0**exponents).reciprocal()
    torch.testing.assert_close(vision.rotary_pos_emb.inv_freq, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_qwen4_merges_images_at_packed_offsets(monkeypatch):
    from lmdeploy.vl.constants import Modality

    model, _ = _build_cpu_model(multimodal=True)
    model.get_input_embeddings().weight.fill_(1)
    placeholder = model.config.image_token_id

    def image(start, height, width):
        return dict(modality=Modality.IMAGE, offset=(start, start + 2), image_token_id=placeholder,
                    pixel_values=torch.ones(8, 24), image_grid_thw=torch.tensor([1, height, width]))

    processor = model.get_input_processor()
    images = [processor.preprocess_input([], [item]).input_multimodals
              for item in (image(5, 2, 4), image(18, 4, 2))]
    assert images[0]['mm_data'][0].mrope_pos_ids.tolist() == [[0, 0, 0], [0, 0, 1]]
    assert images[1]['mm_data'][0].mrope_pos_ids.tolist() == [[0, 0, 0], [0, 1, 0]]
    expected_rows = torch.arange(2, 6, dtype=torch.bfloat16).reshape(-1, 1).expand(4, 128)

    def visual(pixels, *, cu_seqlens, rotary_pos_emb, pos_embeds):
        assert pixels.shape == (16, 24)
        assert cu_seqlens.tolist() == [8, 16]
        return expected_rows, []

    monkeypatch.setattr(model.visual, 'forward', visual)
    # A plain text request contains the same ID and must keep its token embedding.
    input_ids = torch.tensor([[1, placeholder, placeholder, 2, placeholder, 3, 4, 5, placeholder, placeholder]])
    context = SimpleNamespace(input_ids=input_ids, position_ids=torch.arange(10)[None],
                              mrope_position_ids=torch.zeros(3, 10, dtype=torch.long), input_embeddings=None,
                              input_multimodals=[images[0], {}, images[1]], q_start_loc=torch.tensor([0, 4, 6]),
                              q_seqlens=torch.tensor([4, 2, 4]), kv_seqlens=torch.tensor([8, 2, 20]),
                              attn_metadata=None)
    prepared = model.prepare_inputs_for_generation([], context=context)
    expected = torch.ones((1, 10, 128), dtype=torch.bfloat16)
    expected[0, [1, 2, 8, 9]] = expected_rows
    torch.testing.assert_close(prepared['inputs_embeds'], expected)
    assert prepared['input_ids'] is input_ids
    assert prepared['mrope_position_ids'] is context.mrope_position_ids


@torch.inference_mode()
def test_qwen4_fp8_expert_shards_reject_broadcast_and_reshaping():
    model, _ = _build_cpu_model(fp8=True, hidden_size=256, moe_intermediate_size=384)
    experts = model.model.layers[0].mlp.experts
    prefix = 'model.language_model.layers.0.mlp.experts.1.'
    for name, param, shape in (
        ('gate_proj.weight', experts.gate_up.weight[1, :384], (384, 256)),
        ('up_proj.weight', experts.gate_up.weight[1, 384:], (384, 256)),
        ('down_proj.weight', experts.down.weight[1], (256, 384)),
        ('gate_proj.weight_scale_inv', experts.gate_up.weight_scale_inv[1, :3], (3, 2)),
        ('up_proj.weight_scale_inv', experts.gate_up.weight_scale_inv[1, 3:], (3, 2)),
        ('down_proj.weight_scale_inv', experts.down.weight_scale_inv[1], (2, 3)),
    ):
        param.copy_(torch.zeros_like(param))
        weight = torch.ones(shape).to(param.dtype)
        for invalid in (weight[:1, :1], weight.T):
            with pytest.raises(ValueError, match='must have shape'):
                model.load_weights([(prefix + name, invalid)])
            torch.testing.assert_close(param.float(), torch.zeros(shape))
        model.load_weights([(prefix + name, weight)])
        torch.testing.assert_close(param.float(), weight.float())


_sm90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@pytest.mark.parametrize('device', [
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(not _sm90, reason='SM90 only')),
])
@torch.inference_mode()
def test_qwen4_router_prefers_lower_expert_ids_at_the_cutoff(device):
    config = SimpleNamespace(hidden_size=1, num_experts=256, num_experts_per_tok=8)
    router = Qwen4MoeTopKRouter(config, dtype=torch.bfloat16, device=device)
    high_ids = [4, 17, 19, 97, 113, 147, 206]
    router.weight[high_ids] = 2
    router.weight[[18, 66, 101]] = 1

    scores, weights, ids = router(torch.tensor([[1], [0]], dtype=torch.bfloat16, device=device))
    expected_ids = torch.tensor([high_ids + [18], list(range(8))], device=device)
    torch.testing.assert_close(ids, expected_ids)
    selected_scores = scores.gather(-1, expected_ids)
    torch.testing.assert_close(weights, selected_scores / selected_scores.sum(dim=-1, keepdim=True))


@pytest.mark.skipif(not _sm90 or Qwen4MoeTopKRouter._sm90_router(torch.device('cuda')) is None,
                    reason='Requires SM90 and Triton 3.7')
@torch.inference_mode()
def test_qwen4_sm90_router_breaks_rounded_score_ties_and_renormalizes():
    config = SimpleNamespace(hidden_size=1, num_experts=256, num_experts_per_tok=8)
    router = Qwen4MoeTopKRouter(config, dtype=torch.bfloat16, device='cuda')
    router.weight.fill_(-10)
    router.weight[:9] = 0
    router.weight[8] = 2.0**-25

    scores, weights, ids = router(torch.ones((1, 1), dtype=torch.bfloat16, device='cuda'))

    # Expert 8 has a greater logit, but expf rounds its neighbors to the same score.
    assert torch.equal(scores[:, :9], scores[:, :1].expand(-1, 9))
    assert ids.tolist() == [list(range(8))]
    # The release accumulates and normalizes the FP32 scores before returning them.
    assert weights.view(torch.int32).tolist() == [[0x3E000001] * 8]


@torch.inference_mode()
def test_qwen4_shared_expert_sum_retains_fp32_through_the_residual_input(monkeypatch):
    model, _ = _build_cpu_model()
    mlp = model.model.layers[0].mlp
    x = torch.zeros(1, 2, 128, dtype=torch.bfloat16)
    routed = torch.full((2, 128), 1.0, dtype=torch.bfloat16)
    shared = torch.full_like(routed, 0.125)
    gate = torch.full((2, 1), 0.75, dtype=torch.bfloat16)
    monkeypatch.setattr(mlp.experts, 'forward', lambda *_: routed)
    monkeypatch.setattr(mlp.shared_expert, 'forward', lambda _: shared)
    monkeypatch.setattr(mlp.shared_expert_gate, 'forward', lambda _: gate)
    output = mlp(x)
    torch.testing.assert_close(output, (routed.float() + shared.float() * gate.float().sigmoid()).view_as(x))


@torch.inference_mode()
def test_qwen4_eager_runner_routes_ple_gdn_qsa_and_final_mixer(monkeypatch):
    model, model_config = _build_cpu_model()
    specs = build_state_cache_tensor_specs(model_config.states_shapes, model_config.state_cache_specs)
    tensors = ContiguousStateCacheLayout(specs).allocate(2, device='cpu').tensor_views
    state = NamedCacheView(specs, tensors)
    for layer_id in (0, 1, 3):
        state.layer('state_0', layer_id).fill_(layer_id)

    metadata = SimpleNamespace(block_offsets=torch.zeros(1, 1, dtype=torch.long))
    context = SimpleNamespace(input_ids=torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 1]]),
                              input_embeddings=None, input_multimodals=None, mrope_position_ids=None,
                              attn_metadata=metadata,
                              is_chunk=False, state_offsets=torch.tensor([1]), named_state_caches=state,
                              global_is_decoding=lambda: False)
    events = []
    gdn_metadata = object()

    def build_gdn_meta(num_tokens, kernel_size, state_ids, attn_metadata):
        assert num_tokens == 2 and kernel_size == 4
        assert state_ids is context.state_offsets and attn_metadata is metadata
        return gdn_metadata

    def gdn(hidden_states, past_state, meta, *, is_chunk):
        assert meta is gdn_metadata and past_state[1].dtype == torch.float32 and not is_chunk
        events.append(('gdn', int(past_state[0][0, 0, 0])))
        return torch.zeros_like(hidden_states)

    def qsa(hidden_states, rotary_pos_emb, attn_metadata):
        assert attn_metadata is metadata and metadata.block_offsets.dtype == torch.int32
        assert rotary_pos_emb[0].shape == (2, 64)
        events.append(('qsa', 2))
        return torch.zeros_like(hidden_states)

    def ple(residual, input_ids, layer_context):
        assert input_ids is context.input_ids and layer_context is context
        events.append(('ple', 1))
        return residual + 1

    model.model.embed_tokens.weight.fill_(1)
    monkeypatch.setattr(model.model, 'gated_delta_meta_builder', build_gdn_meta)
    for layer in model.model.layers:
        if layer.is_linear_attention:
            monkeypatch.setattr(layer.linear_attn, 'forward', gdn)
        else:
            monkeypatch.setattr(layer.self_attn, 'forward', qsa)
        monkeypatch.setattr(layer.mlp, 'forward', torch.zeros_like)
    monkeypatch.setattr(model.model.layers[1].ple, 'forward', ple)

    def final_mix(residual):
        torch.testing.assert_close(residual, torch.full_like(residual, 2))
        events.append(('mix', 4))
        return residual[..., :128], None

    monkeypatch.setattr(model.model.hyper_connection_mixer, 'mix', final_mix)
    # Bypass the runner's GPU pool allocation and execute its real eager path.
    runner = object.__new__(CUDAGraphRunner)
    runner.model = model
    runner.ctx_mgr = model.ctx_mgr
    runner.enable_graph = model.support_cuda_graph
    runner._piecewise_graph_manager = None
    with model.ctx_mgr.context(context):
        inputs = runner.prepare_inputs_for_generation([], context=context)
        output = runner(**inputs)
    assert events == [('gdn', 0), ('ple', 1), ('gdn', 1), ('qsa', 2), ('gdn', 3), ('mix', 4)]
    torch.testing.assert_close(output['hidden_states'], torch.full((1, 2, 128), 2, dtype=torch.bfloat16))


@pytest.mark.parametrize('tokens', [2, 512])
@pytest.mark.parametrize('observer', ['lambda', 'hook'])
@torch.inference_mode()
def test_qwen4_hc_fusion_preserves_legacy_layer_dispatch(monkeypatch, tokens, observer):
    from lmdeploy.pytorch.models import qwen4

    text = qwen4.Qwen4TextModel.__new__(qwen4.Qwen4TextModel)
    torch.nn.Module.__init__(text)
    text.hc_count = 4
    text.conv_kernel_size = 4
    text.embed_tokens = lambda ids: torch.zeros((*ids.shape, 2048), dtype=torch.bfloat16)
    text.rotary_emb = lambda hidden, positions: (hidden, hidden)
    text.gated_delta_meta_builder = lambda *args: None
    text.hyper_connection_mixer = SimpleNamespace(mix=lambda residual: (residual[..., :2048], None))
    layer = qwen4.Qwen4DecoderLayer.__new__(qwen4.Qwen4DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.ple = None
    text.layers = torch.nn.ModuleList([layer])
    calls = []

    def legacy_forward(residual, *args):
        calls.append('forward')
        return residual

    if observer == 'lambda':
        monkeypatch.setattr(layer, 'forward', legacy_forward)
    else:
        monkeypatch.setattr(type(layer), 'forward', lambda self, *args: legacy_forward(*args))

        def observe(module, inputs, result):
            assert module is layer and result is inputs[0]
            calls.append('hook')

        layer.register_forward_hook(observe)

    monkeypatch.setattr(qwen4, '_sm90', lambda device: True)
    decoding = tokens == 2
    context = SimpleNamespace(state_offsets=None, global_is_decoding=lambda: decoding,
                              is_decoding=decoding, is_dummy=False)
    ids = torch.ones(1, tokens, dtype=torch.int64)
    assert text(ids, ids, context, None).shape == (1, tokens, 2048)
    assert calls == (['forward'] if observer == 'lambda' else ['forward', 'hook'])


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Hopper Qwen4 CUDA graph')
@torch.inference_mode()
def test_qwen4_full_graph_replays_live_qsa_gdn_and_ple_state():
    from lmdeploy.pytorch.models.qwen4_attention import qsa_graph_tile_size
    pytest.importorskip('flashinfer.sparse')
    if qsa_graph_tile_size() is None:
        pytest.skip('FlashInfer graph split geometry is unavailable')
    device = torch.device('cuda')
    config = _config()
    model_config = AutoModelConfigBuilder.build(config, device_type='cuda')
    cache_config = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=4)
    model_config.hf_config = config
    model_config.dtype = torch.bfloat16
    model_config.block_size = cache_config.block_size
    build_ctx = BuildModelContext(state_cache_is_indexed=True, strategy_factory=ARStrategyFactory(model_config))
    model = build_patched_model(model_config, device=device, build_model_ctx=build_ctx)
    generator = torch.Generator(device=device).manual_seed(91)
    for param in model.parameters():
        param.uniform_(-0.06, 0.06, generator=generator)
    for layer in model.model.layers:
        layer.mlp.experts.update_weights()
    state_specs = build_state_cache_tensor_specs(model_config.states_shapes, model_config.state_cache_specs)
    block_plan = build_block_cache_plan(
        model_config, cache_config, 1, request_collector=lambda ctx: collect_block_cache_requests(model, ctx))
    graph = CUDAGraphRunner(model, model_config, cache_config, BackendConfig(eager_mode=False), device)
    eager = CUDAGraphRunner(model, model_config, cache_config, BackendConfig(eager_mode=True), device)

    def make_caches():
        block = block_plan.allocate(4, device)
        state = PackedStateCacheLayout(state_specs).allocate(8, device)
        cache = SimpleNamespace(gpu_cache=[], cache_config=cache_config, routed_experts_cache=None,
                                block_caches=NamedCacheView(block_plan.tensor_specs, block.tensor_views))
        state_cache = SimpleNamespace(state_caches=[], compact_plan=SimpleNamespace(unit_specs=(True, )),
                                      named_state_caches=NamedCacheView(state_specs, state.tensor_views))
        return cache, state_cache, (*block.pools, *state.pools)

    graph_cache, graph_state, graph_pools = make_caches()
    eager_cache, eager_state, eager_pools = make_caches()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def step(ids, lengths, history, pages, src, dst, *, decode, dummy=False):
        lengths_gpu = torch.tensor(lengths, device=device)
        dst_gpu = torch.tensor(dst, device=device)
        kv_lengths = [start + length for start, length in zip(history, lengths, strict=True)]
        compact = SSMStateMetadata(dst_gpu[:, None], torch.tensor(src, device=device), dst_gpu[:, None])
        prefill = None if decode else SSMPrefillMetadata.from_lengths(lengths, history).to_device(device)
        inputs = ModelInputs(input_ids=torch.tensor([ids], device=device), seq_length=lengths_gpu,
                             history_lengths=torch.tensor(history, device=device),
                             block_offsets=torch.tensor(pages, device=device)[:, None],
                             is_decoding=decode, num_ignored_history=torch.zeros_like(lengths_gpu),
                             max_q_seqlen=max(lengths), max_kv_seqlen=max(kv_lengths), sum_kv_seqlen=sum(kv_lengths),
                             state_offsets=dst_gpu, ssm_state_meta=compact, ssm_prefill_meta=prefill, is_dummy=dummy)
        stream.wait_stream(torch.cuda.current_stream())
        actual = model_forward(graph, inputs, model_config, graph_cache, graph_state, stream)['hidden_states']
        torch.cuda.current_stream().wait_stream(stream)
        if not dummy:
            expected = model_forward(eager, inputs, model_config, eager_cache, eager_state)['hidden_states']
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual_pool, expected_pool in zip(graph_pools, eager_pools, strict=True):
            torch.testing.assert_close(actual_pool.tensor.view(torch.uint8), expected_pool.tensor.view(torch.uint8))

    try:
        for batch in (1, 2):
            step([17] * batch, [1] * batch, [0] * batch, [1] * batch, [-1] * batch, [-1] * batch,
                 decode=True, dummy=True)
        assert len(graph._full_graph_runners) == 2
        assert all(bucket._graph is not None for bucket in graph._full_graph_runners.values())

        step([5, 6, 7, 11, 12], [3, 2], [0, 0], [1, 2], [0, 0], [1, 2], decode=False)
        step([8, 13], [1, 1], [3, 2], [1, 2], [1, 2], [3, 4], decode=True)
        step([14, 9], [1, 1], [3, 4], [2, 1], [4, 3], [2, 1], decode=True)
        step([10], [1], [5], [1], [1], [3], decode=True)

        # A new request reuses the former second request's page and state unit.
        step([30, 31, 32], [3], [0], [2], [0], [2], decode=False)
        step([33, 15], [1, 1], [3, 6], [2, 1], [2, 3], [4, 1], decode=True)
        assert len(graph._full_graph_runners) == 2
    finally:
        stream.synchronize()
        graph.reset()


@torch.inference_mode()
def test_qwen4_reload_refreshes_materialized_gdn_decay():
    from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

    model, _ = _build_cpu_model()
    gdn = model.model.layers[0].linear_attn
    gdn.A_log.zero_()
    previous = gdn.get_A_log_exp()
    torch.testing.assert_close(previous, -torch.ones_like(previous))
    model.load_weights([('model.language_model.layers.0.linear_attn.A_log', torch.ones_like(gdn.A_log))])
    process_weights_after_loading(gdn)
    assert gdn.get_A_log_exp().data_ptr() == previous.data_ptr()
    torch.testing.assert_close(previous, -torch.ones_like(previous).exp())
