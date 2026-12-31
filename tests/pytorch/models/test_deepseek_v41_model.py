# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def _first_accessible_dir(*paths: str | None) -> Path:
    """Return the first existing, traversable directory, ignoring OSError on
    unreadable parents."""
    for p in paths:
        if not p:
            continue
        try:
            if Path(p).is_dir():
                return Path(p)
        except OSError:  # py<=3.12: is_dir() raises on unreadable parents
            pass
    return Path('nonexistent-meta-dir')


META_DIR = _first_accessible_dir(
    os.environ.get('LMDEPLOY_DSV41_TEST_META'),
    '/work/scratch/meta',
    '/home/daixu/GLM5.3-flash/ds-v41-flash-work/meta',
)
META_CONFIG = META_DIR / 'config.json'
META_INDEX = META_DIR / 'model.safetensors.index.json'
META_INFERENCE_DIR = META_DIR / 'inference'

HAS_META = META_CONFIG.is_file() and META_INDEX.is_file()
HAS_CUDA = torch.cuda.is_available()
HAS_CUDA_FP8 = HAS_CUDA and torch.cuda.get_device_capability() >= (8, 9)
HAS_SM90 = HAS_CUDA and torch.cuda.get_device_capability() >= (9, 0)


def _ref_precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    """Exact reference from meta/inference/model.py:369-389."""
    freqs = 1.0 / (base**(torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    freqs = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def _ref_apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    y = x.clone()
    xc = torch.view_as_complex(y.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if xc.ndim == 3:
        freqs_cis = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * freqs_cis).flatten(-2).to(x.dtype)


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    return (weight.float() * (xf * torch.rsqrt(var + eps))).to(x.dtype)


def _make_v41_checkpoint_tensors(model, *, dense: bool = False):
    """Yield every logical V4.1 checkpoint tensor with exact global shapes."""
    params = dict(model.named_parameters())
    params['head.weight'] = model.head.weight
    args = model.args
    block = getattr(model.layers[0].attn.wq_a_wkv, 'block_size', 1)
    for name in sorted(model.expected_checkpoint_weight_names()):
        if '.ffn.experts.' in name:
            rows, cols = ((args.dim, args.moe_inter_dim) if '.w2.' in name else (args.moe_inter_dim, args.dim))
            if name.endswith('.weight'):
                yield name, torch.full((rows, cols // 2), 17, dtype=torch.int8)
            else:
                yield name, torch.full((rows, cols // 32), 127, dtype=torch.uint8)
            continue
        scale = name.endswith('.scale')
        if scale and dense:
            continue
        field = name.rsplit('.', 1)[0]
        if field.endswith('.attn.wo_a'):
            shape = (args.o_groups * args.o_lora_rank, args.n_heads * args.head_dim // args.o_groups)
        elif field.endswith('.attn.wq_a'):
            shape = (args.q_lora_rank, args.dim)
        elif field.endswith('.attn.wkv'):
            shape = (args.head_dim, args.dim)
        elif '.shared_experts.' in field:
            shape = (args.dim, args.moe_inter_dim) if field.endswith('.w2') else (args.moe_inter_dim, args.dim)
        else:
            param = params[field + '.weight_scale_inv' if scale else name]
            dtype = torch.bfloat16 if dense and param.dtype == torch.float8_e4m3fn else param.dtype
            yield name, torch.ones_like(param, dtype=dtype)
            continue
        if scale:
            yield name, torch.ones(tuple(n // block for n in shape))
        else:
            dtype = torch.bfloat16 if dense or not model._is_quantized() else torch.float8_e4m3fn
            yield name, torch.ones(shape, dtype=dtype)


def _make_tiny_v41_config(num_layers: int = 6, quantized: bool = False):
    """Build a tiny 6-layer DeepSeek-V4.1 config exercising cr=0, cr=2, cr=1,
    KV/index sharing, and candidates."""
    from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config

    quant_cfg = None
    if quantized:
        quant_cfg = {
            'quant_method': 'fp8',
            'activation_scheme': 'dynamic',
            'weight_block_size': [32, 32],
            'scale_fmt': 'ue8m0',
            'expert_dtype': 'fp4',
        }
    return DeepseekV41Config(
        architectures=['DeepseekV41ForCausalLM'],
        dtype='bfloat16',
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        image_token_id=129264,
        quantization_config=quant_cfg,
        expert_dtype='fp4',
        text_config={
            'vocab_size': 256,
            'hidden_size': 256,
            'moe_intermediate_size': 128,
            'num_hidden_layers': num_layers,
            'num_attention_heads': 8,
            'num_key_value_heads': 1,
            'head_dim': 512,
            'qk_rope_head_dim': 64,
            'q_lora_rank': 64,
            'o_lora_rank': 64,
            'o_groups': 4,
            'hidden_act': 'silu',
            'swiglu_limit': 10.0,
            'rms_norm_eps': 1e-20,
            'attention_bias': False,
            'tie_word_embeddings': False,
            'max_position_embeddings': 1048576,
            'rope_theta': 10000,
            'rope_scaling': {
                'rope_type': 'yarn',
                'factor': 16,
                'beta_fast': 32,
                'beta_slow': 1,
                'original_max_position_embeddings': 65536,
            },
            'n_routed_experts': 8,
            'n_shared_experts': 1,
            'num_experts_per_tok': 2,
            'scoring_func': 'sqrtsoftplus',
            'topk_method': 'noaux_tc',
            'norm_topk_prob': True,
            'routed_scaling_factor': 1.5,
            'sliding_window': 128,
            # L0: cr=0, L1: cr=2 (kv+idx source), L2: cr=2 (consumer),
            # L3: cr=1 (kv+idx+candidate source), L4: cr=1 (consumer), L5: cr=1 (idx source using candidates)
            'compress_ratios': [0, 2, 2, 1, 1, 1],
            'compress_rope_theta': 160000,
            'kv_source_layer_ids': [1, 3],
            'index_source_layer_ids': [1, 3, 5],
            'index_n_heads': 8,
            'index_head_dim': 128,
            'index_topk': 16,
            'candidate_source_layer_id': 3,
            'candidate_topk_blocks': 4,
            'candidate_block_size': 8,
            'hc_mult': 4,
            'hc_sinkhorn_iters': 5,
            'hc_eps': 1e-6,
            'engram_layer_ids': [],
            'engram_num_embeddings': [],
            'engram_max_ngram_size': 1,
            'engram_vocab_size': 0,
            'engram_n_heads': 0,
            'engram_head_dim': 0,
            'engram_pad_token_id': 2,
            'engram_compressed_vocab_size': 0,
            'num_nextn_predict_layers': 0,
            'dspark_block_size': 0,
            'dspark_noise_token_id': None,
            'dspark_target_layer_ids': [],
        },
        vision_config=None,
    )


def _load_ref_inference_model():
    """Import meta/inference/model.py cleanly without colliding with
    tests/pytorch/kernel."""
    if not META_INFERENCE_DIR.is_dir():
        return None
    import importlib

    path_str = str(META_INFERENCE_DIR)
    saved = {k: sys.modules.pop(k) for k in ('model', 'kernel', 'engram', 'vision', 'image_processor')
             if k in sys.modules}
    sys.path.insert(0, path_str)
    try:
        return importlib.import_module('model')
    finally:
        if path_str in sys.path:
            sys.path.remove(path_str)
        for k in ('model', 'kernel', 'engram', 'vision', 'image_processor'):
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def _build_ctx_for_config(
    hf_config,
    *,
    enable_return_routed_experts: bool = False,
    enable_deterministic: bool = False,
    language_model_only: bool = False,
):
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.models.patch import BuildModelContext

    qcfg = QuantizationConfig.from_config(hf_config)
    return BuildModelContext(
        quant_config=qcfg,
        enable_return_routed_experts=enable_return_routed_experts,
        enable_deterministic=enable_deterministic,
        language_model_only=language_model_only,
        fp32_lm_head=False,
        tie_word_embeddings=False,
    )


class TestDeepseekV41ConfigAndBuilder:

    @pytest.mark.skipif(not HAS_META, reason='meta/config.json not present')
    def test_config_from_pretrained_and_builder(self):
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.hf_configs.configuration_deepseek_v41 import (
            DeepseekV41Config,
            DeepseekV41TextConfig,
            DeepseekV41VisionConfig,
        )
        from lmdeploy.pytorch.config import CacheConfig, ModelConfig, QuantizationConfig
        from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder

        cfg = config_from_pretrained(str(META_CONFIG))
        assert isinstance(cfg, DeepseekV41Config)
        assert isinstance(cfg.text_config, DeepseekV41TextConfig)
        assert isinstance(cfg.vision_config, DeepseekV41VisionConfig)
        assert cfg.model_type == 'deepseek_v41'
        assert cfg.hidden_size == 5120
        assert cfg.num_hidden_layers == 40
        assert cfg.num_attention_heads == 64
        assert cfg.num_key_value_heads == 1
        assert cfg.rms_norm_eps == 1e-20
        assert cfg.expert_dtype == 'fp4'
        assert cfg.quantization_config['weight_block_size'] == [32, 32]
        assert cfg.quantization_config['expert_dtype'] == 'fp4'
        assert cfg._model_path == str(META_DIR.resolve())
        assert cfg.bos_token_id == 0
        assert cfg.eos_token_id == 1
        assert cfg.pad_token_id == 2
        assert cfg.image_token_id == 129264
        assert cfg.rope_scaling['factor'] == 16
        assert cfg.rope_scaling['original_max_position_embeddings'] == 65536
        assert len(cfg.compress_ratios) == 43

        # Also test loading from directory path.
        cfg_dir = config_from_pretrained(str(META_DIR))
        assert cfg_dir._model_path == str(META_DIR)

        qcfg = QuantizationConfig.from_config(cfg)
        assert qcfg.quant_method == 'fp8'
        assert getattr(qcfg, 'expert_dtype', None) == 'fp4'
        assert list(qcfg.weight_block_size) == [32, 32]

        model_cfg = DeepseekV41ModelConfigBuilder.build(cfg, model_path=str(META_DIR), tp=4)
        assert isinstance(model_cfg, ModelConfig)
        assert model_cfg.use_standard_kv_cache is False
        assert model_cfg.block_size == 64
        assert model_cfg.num_layers == 40
        assert model_cfg.head_dim == 512
        assert model_cfg.sliding_window == 128

        specs = {spec.name: spec for spec in model_cfg.state_cache_specs}
        assert set(specs) == {'v41_window_kv_fp8', 'v41_compress_state_r2', 'v41_engram_history'}
        assert specs['v41_window_kv_fp8'].shape == (144, 584)
        assert specs['v41_window_kv_fp8'].dtype == torch.float8_e4m3fn
        assert specs['v41_window_kv_fp8'].layer_ids == list(range(40))
        assert specs['v41_compress_state_r2'].shape == (2, 2, 512)
        assert specs['v41_compress_state_r2'].dtype == torch.float32
        assert specs['v41_compress_state_r2'].layer_ids == [2, 8, 14]
        assert specs['v41_engram_history'].shape == (3, )
        assert specs['v41_engram_history'].dtype == torch.int32
        assert specs['v41_engram_history'].layer_ids == [0]

        cache_cfg = CacheConfig(max_batches=4, block_size=128, num_cpu_blocks=2, num_gpu_blocks=4, window_size=128)
        cache_cfg.kernel_block_size = 128
        model_cfg.update_cache_config_func(cache_cfg)
        assert cache_cfg.block_size == 64
        assert cache_cfg.kernel_block_size == 64
        assert cache_cfg.window_size == -1

        # Verify ModelConfig.from_pretrained resolves DeepseekV41ModelConfigBuilder and dtype=bf16.
        dev_type = 'cuda' if HAS_CUDA else 'cpu'
        mc_pre = ModelConfig.from_pretrained(str(META_DIR), dtype='auto', device_type=dev_type)
        assert mc_pre.use_standard_kv_cache is False
        assert mc_pre.block_size == 64
        if HAS_CUDA:
            assert mc_pre.dtype == torch.bfloat16

    def test_module_map_registration(self):
        from lmdeploy.pytorch.models.module_map import MODULE_MAP

        assert 'DeepseekV41ForCausalLM' in MODULE_MAP
        assert MODULE_MAP['DeepseekV41ForCausalLM'].endswith('.deepseek_v41.DeepseekV41ForCausalLM')

    def test_check_env_no_tile_kernels_or_hadamard(self):
        import inspect

        from lmdeploy.pytorch.configurations.deepseek_v41 import _check_env_v41

        src = inspect.getsource(_check_env_v41)
        assert 'tile_kernels' not in src
        assert 'fast_hadamard_transform' not in src
        for pkg in ('flash_mla', 'deep_gemm', 'tilelang', 'tokenizers'):
            assert pkg in src
        _check_env_v41(device='cpu')


class TestDeepseekV41CacheCollectionAndManifest:

    @pytest.mark.skipif(not HAS_META, reason='meta/ not present')
    def test_collect_block_cache_requests_4_owners_only(self):
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.pytorch.config import CacheConfig, ModelConfig
        from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
        from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
        from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        hf_config = config_from_pretrained(str(META_CONFIG))
        model_cfg = ModelConfig.from_hf_config(
            hf_config, model_path=str(META_DIR), device_type='cuda' if HAS_CUDA else 'cpu'
        )
        bm_ctx = _build_ctx_for_config(hf_config)
        ctx_mgr = StepContextManager(bm_ctx)

        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(hf_config, ctx_mgr, dtype=torch.bfloat16, device='meta')

        assert model.routed_experts_shape == (40, 6)
        assert not hasattr(model, 'hc_head_fn')

        geom = BlockCacheGeometry(logical_block_size=64, kernel_block_size=64)
        reqs = collect_block_cache_requests(model, BlockCacheRequestContext(geometry=geom))
        by_name: dict[str, list] = {}
        for req in reqs:
            by_name.setdefault(req.name, []).append(req)

        # Exactly 4 main KV rows (3x r=2 + 1x r=1) and 4 index-K rows (3x r=2 + 1x r=1).
        assert len(by_name['v41_compressed_kv_r2_fp8']) == 3
        assert len(by_name['v41_compressed_kv_r1_fp8']) == 1
        assert len(by_name['v41_index_kv_r2']) == 3
        assert len(by_name['v41_index_kv_r1']) == 1
        assert len(reqs) == 8

        assert by_name['v41_compressed_kv_r2_fp8'][0].shape == (32, 584)
        assert by_name['v41_compressed_kv_r1_fp8'][0].shape == (64, 584)
        assert by_name['v41_index_kv_r2'][0].shape == (32, 1, 132)
        assert by_name['v41_index_kv_r1'][0].shape == (64, 1, 132)

        cache_cfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=2, num_gpu_blocks=4, window_size=-1)
        cache_cfg.kernel_block_size = 64
        plan_no_r3 = build_block_cache_plan(
            model_cfg,
            cache_cfg,
            world_size=1,
            request_collector=lambda ctx: collect_block_cache_requests(model, ctx),
            routed_experts_shape=None,
        )
        plan_r3 = build_block_cache_plan(
            model_cfg,
            cache_cfg,
            world_size=1,
            request_collector=lambda ctx: collect_block_cache_requests(model, ctx),
            routed_experts_shape=model.routed_experts_shape,
        )
        raw_kv = (3 * 32 + 64) * (584 + 132)
        raw_r3 = 64 * 40 * 6 * 2
        assert plan_no_r3.logical_block_nbytes >= raw_kv
        assert plan_r3.logical_block_nbytes >= plan_no_r3.logical_block_nbytes + raw_r3

    @pytest.mark.skipif(not HAS_META, reason='meta/model.safetensors.index.json not present')
    def test_full_96085_key_manifest(self, monkeypatch):
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod
        from lmdeploy.pytorch.models.patch import build_model_context

        with open(META_INDEX, encoding='utf-8') as f:
            weight_map = json.load(f)['weight_map']
        all_keys = set(weight_map.keys())
        assert len(all_keys) == 96085

        hf_config = config_from_pretrained(str(META_CONFIG))
        bm_ctx = _build_ctx_for_config(hf_config, language_model_only=True)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(hf_config, ctx_mgr, dtype=torch.bfloat16, device='meta')

        unused = {k for k in all_keys if model.is_unused_checkpoint_weight(k)}
        expected_unused = {
            k for k in all_keys
            if k.startswith(('mtp.', 'vision.', 'aligner.'))
            or k in {'image_start', 'image_end', 'image_newline'}
            or k in {
                'layers.1.engram.embed.weight',
                'layers.1.engram.embed.scale',
                'layers.14.engram.embed.weight',
                'layers.14.engram.embed.scale',
            }
        }
        assert unused == expected_unused

        active_keys = all_keys - unused
        assert len(active_keys) == 93414
        assert model.expected_checkpoint_weight_names(include_external=False) == active_keys
        assert model.expected_checkpoint_weight_names(include_external=True) == (
            active_keys
            | {
                'layers.1.engram.embed.weight',
                'layers.1.engram.embed.scale',
                'layers.14.engram.embed.weight',
                'layers.14.engram.embed.scale',
            }
        )

        # Stream all 96,085 keys through load_weights with mocked load_weight & wo_a dequant (0 unhandled, 0 missing).
        monkeypatch.setattr(v41_model_mod, 'load_weight', lambda param, w, **kw: None)
        monkeypatch.setattr(
            v41_model_mod,
            '_dequantize_wo_a_shard',
            lambda w, s, world_size=1, rank=0: torch.empty((8 * 1024, 4096), dtype=torch.bfloat16, device='meta'),
        )
        dummy = torch.empty((1,), device='meta')
        # Reverse order on one layer's wo_a to exercise scale-before-weight buffering.
        ordered_keys = sorted(all_keys, reverse=True)

        def meta_tensor(key):
            if '.ffn.experts.' not in key:
                return dummy
            rows, cols = model.args.moe_inter_dim, model.args.dim
            if '.w2.' in key:
                rows, cols = cols, rows
            scale = key.endswith('.scale')
            return torch.empty((rows, cols // (32 if scale else 2)), dtype=torch.uint8, device='meta')

        model.load_weights((k, meta_tensor(k)) for k in ordered_keys)
        assert not model._load_buffers
        assert model.get_missing_checkpoint_weights(include_external=False) == set()
        model.process_weights_after_loading()

        # Negative test: unexpected key raises.
        with pytest.raises(ValueError, match='Unexpected DeepSeek-V4.1'):
            model.load_weights([('layers.0.attn.nonexistent_weight', dummy)])

        # Negative test: missing key raises during initial load (and is skipped after initial load succeeds).
        assert model._has_completed_initial_load is True
        model._loaded_checkpoint_keys.remove('layers.39.ffn.gate.bias_vl')
        model.process_weights_after_loading()
        model._has_completed_initial_load = False
        with pytest.raises(RuntimeError, match='Missing 1 DeepSeek-V4.1'):
            model.process_weights_after_loading()

    def test_wo_a_dequantize_arbitrary_order_and_block32(self):
        from lmdeploy.pytorch.models.deepseek_v41.model import _dequantize_wo_a_shard

        torch.manual_seed(0)
        w_f32 = torch.randn(256, 128) * 0.5
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        s_e8m0 = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float32).repeat(8, 1).to(torch.float8_e8m0fnu)
        out = _dequantize_wo_a_shard(w_fp8, s_e8m0, world_size=1, rank=0)
        assert out.shape == (256, 128)
        assert out.dtype == torch.bfloat16
        ref = (w_fp8.float().view(8, 32, 4, 32) * s_e8m0.float().view(8, 1, 4, 1)).view(256, 128).bfloat16()
        torch.testing.assert_close(out, ref)


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
class TestDeepseekV41MathParity:

    def test_dual_rope_and_yarn_parity(self):
        from lmdeploy.pytorch.backends.rotary_embedding import RopeType, YarnParameters
        from lmdeploy.pytorch.nn import ApplyRotaryEmb
        from lmdeploy.pytorch.nn.rotary_embedding import build_rotary_embedding

        dim = 64
        max_pos = 1024
        device = torch.device('cuda')
        positions = torch.tensor([[0, 1, 2, 3, 17, 63, 64, 127, 128, 511, 1023]], device=device, dtype=torch.long)
        ref_in = torch.empty(0, dtype=torch.float32, device=device)

        # Plain RoPE (cr == 0, theta=10000).
        plain = build_rotary_embedding(
            dim=dim, max_position_embeddings=1048576, base=10000.0, emb_type=RopeType.Default, device=device
        )
        cos_p, sin_p = plain(ref_in, positions)
        cos_p = cos_p[0, :, :dim // 2].contiguous()
        sin_p = sin_p[0, :, :dim // 2].contiguous()
        ref_p = _ref_precompute_freqs_cis(dim, max_pos, 0, 10000.0, 1.0, 32, 1)[positions[0].cpu()].to(device)
        torch.testing.assert_close(cos_p, ref_p.real, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sin_p, ref_p.imag, atol=1e-5, rtol=1e-5)

        # YaRN RoPE (cr > 0, theta=160000, factor=16, orig=65536, NO mscale).
        yarn = build_rotary_embedding(
            dim=dim,
            max_position_embeddings=65536,
            base=160000.0,
            scaling_factor=16.0,
            emb_type=RopeType.Yarn,
            yarn_params=YarnParameters(beta_fast=32, beta_slow=1, attention_factor=1.0, truncate=True),
            device=device,
        )
        cos_y, sin_y = yarn(ref_in, positions)
        cos_y = cos_y[0, :, :dim // 2].contiguous()
        sin_y = sin_y[0, :, :dim // 2].contiguous()
        ref_y = _ref_precompute_freqs_cis(dim, max_pos, 65536, 160000.0, 16.0, 32, 1)[positions[0].cpu()].to(device)
        torch.testing.assert_close(cos_y, ref_y.real, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sin_y, ref_y.imag, atol=1e-5, rtol=1e-5)

        # Forward + inverse (conj) complex RoPE parity.
        torch.manual_seed(7)
        x = torch.randn(1, positions.size(1), 4, dim, device=device, dtype=torch.bfloat16)
        apply_rope = ApplyRotaryEmb(enable_fp32_compute=True)
        out = apply_rope.forward_single(x.clone(), cos_y, sin_y, inplace=False, complex_mode=True)
        ref_out = _ref_apply_rotary_emb(x, ref_y, inverse=False)
        torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)

        inv = apply_rope.forward_single(out.clone(), cos_y, -sin_y, inplace=False, complex_mode=True)
        torch.testing.assert_close(inv, x, atol=2e-2, rtol=2e-2)

    def test_rms_norm_1e20_parity(self):
        from lmdeploy.pytorch.nn import RMSNorm

        device = torch.device('cuda')
        dim = 5120
        norm = RMSNorm(dim, eps=1e-20, dtype=torch.bfloat16, device=device)
        torch.manual_seed(3)
        norm.weight.copy_(torch.randn(dim, device=device, dtype=torch.bfloat16))
        x = torch.randn(1, 5, dim, device=device, dtype=torch.bfloat16)
        out = norm(x)
        ref = _ref_rms_norm(x, norm.weight, eps=1e-20)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        # Zero input must stay finite (no NaN from dividing by 0 if eps underflowed to BF16).
        z = torch.zeros(1, 2, dim, device=device, dtype=torch.bfloat16)
        z_out = norm(z)
        assert torch.isfinite(z_out).all()
        assert (z_out == 0).all()

    def test_shifted_mhc_parity(self):
        from lmdeploy.pytorch.nn import HcPrePost

        torch.manual_seed(11)
        device = torch.device('cuda')
        b, s, hc, d = 1, 7, 4, 256
        mix_hc = (2 + hc) * hc
        hc_eps = 1e-6
        norm_eps = 1e-20
        iters = 20

        op = HcPrePost(hc, sinkhorn_iters=iters, eps=hc_eps)
        x = torch.randn(b, s, hc, d, device=device, dtype=torch.bfloat16)
        sub_out = torch.randn(b, s, d, device=device, dtype=torch.bfloat16)
        fn = torch.randn(mix_hc, hc * d, device=device, dtype=torch.float32) * 0.05
        scale = torch.randn(3, device=device, dtype=torch.float32)
        base = torch.randn(mix_hc, device=device, dtype=torch.float32)

        pre_mix = torch.zeros(b, s, hc, device=device, dtype=torch.float32)
        pre_mix[..., 0] = 1.0

        next_pre, post, comb = op.hc_mixes(x, fn, scale, base, norm_eps)
        collapsed = op.pre_reduce(x, pre_mix, x.dtype)
        expanded = op.post_expand(sub_out, x, post, comb)

        # Reference shifted mHC matching meta/inference/model.py:950-968.
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
        mixes = F.linear(xf, fn) * rsqrt
        ref_pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + hc_eps
        ref_post = 2.0 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
        c = (mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]).view(b, s, hc, hc)
        c = c.softmax(dim=-1) + hc_eps
        c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
        for _ in range(iters - 1):
            c = c / (c.sum(dim=-1, keepdim=True) + hc_eps)
            c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
        ref_collapsed = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)
        ref_expanded = (
            ref_post.unsqueeze(-1) * sub_out.float().unsqueeze(-2)
            + torch.einsum('bsij,bsid->bsjd', c, x.float())
        ).to(x.dtype)

        torch.testing.assert_close(next_pre, ref_pre, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(post, ref_post, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(comb, c, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(collapsed, ref_collapsed, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(expanded, ref_expanded, atol=2e-2, rtol=2e-2)

    def test_gate_sqrtsoftplus_and_vl_bias(self):
        from lmdeploy.pytorch.models.deepseek_v41.model import V41Args, V41Gate

        torch.manual_seed(5)
        device = torch.device('cuda')
        cfg = _make_tiny_v41_config()
        args = V41Args.from_config(cfg)
        gate = V41Gate(args, dtype=torch.bfloat16, device=device)
        gate.weight.copy_(torch.randn_like(gate.weight) * 0.2)
        gate.bias.copy_(torch.randn_like(gate.bias) * 0.1)
        gate.bias_vl.copy_(torch.tensor([10.0, 0, 0, 0, 0, 0, 0, 10.0], device=device))

        x = torch.randn(4, args.dim, device=device, dtype=torch.bfloat16)
        w, idx = gate(x)
        raw = F.softplus(F.linear(x.float(), gate.weight.float())).sqrt()
        ref_idx = (raw + gate.bias).topk(args.n_activated_experts, dim=-1).indices
        ref_w = raw.gather(1, ref_idx)
        ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20) * args.route_scale
        assert torch.equal(idx, ref_idx)
        torch.testing.assert_close(w, ref_w, atol=1e-6, rtol=1e-6)

        img_mask = torch.tensor([False, True, False, True], device=device)
        w_vl, idx_vl = gate(x, image_mask=img_mask)
        assert torch.equal(idx_vl[0], idx[0])
        assert set(idx_vl[1].tolist()) == {0, 7}
        # Weights still use unbiased scores.
        ref_w_vl1 = raw[1:2].gather(1, idx_vl[1:2])
        ref_w_vl1 = ref_w_vl1 / (ref_w_vl1.sum(dim=-1, keepdim=True) + 1e-20) * args.route_scale
        torch.testing.assert_close(w_vl[1:2], ref_w_vl1, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
class TestDeepseekV41TinyForward:

    def _init_deterministic_tiny_model(
        self,
        cfg,
        device,
        *,
        enable_return_routed_experts: bool = True,
        enable_deterministic: bool = False,
        ctx_mgr=None,
        weight_std: float = 0.05,
        expert_scale_exp: int = 122,
    ):
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

        bm_ctx = _build_ctx_for_config(
            cfg,
            enable_return_routed_experts=enable_return_routed_experts,
            enable_deterministic=enable_deterministic,
        )
        if ctx_mgr is None:
            ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device=device)

        torch.manual_seed(42)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith('norm.weight'):
                    p.fill_(1.0)
                elif name.endswith('attn_sink'):
                    p.uniform_(-0.2, 0.2)
                elif 'hc_' in name and name.endswith('_fn'):
                    p.normal_(0.0, 0.02)
                elif 'hc_' in name and (name.endswith('_scale') or name.endswith('_base')):
                    p.uniform_(-0.1, 0.1)
                elif name.endswith(('gate.bias', 'gate.bias_vl')):
                    p.uniform_(-0.05, 0.05)
                elif p.dtype == torch.int8:
                    # Small valid FP4 nibbles (0x01/0x02/0x09 -> +0.5/+1.0/-0.5) packed.
                    vals = torch.tensor([0x11, 0x19, 0x91, 0x00, 0x29], dtype=torch.uint8, device=device)
                    idx = torch.randint(0, vals.numel(), p.shape, device=device)
                    p.view(torch.uint8).copy_(vals[idx])
                elif p.dtype == torch.float8_e8m0fnu:
                    # Keep MoE outputs well-scaled before backend weight packing.
                    p.view(torch.uint8).fill_(expert_scale_exp)
                else:
                    p.normal_(0.0, weight_std)
        process_weights_after_loading(model)
        model.eval()
        return model, ctx_mgr

    def _allocate_caches(self, model, cfg, device, num_blocks: int = 8, num_slots: int = 4):
        from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
        from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext

        geom = BlockCacheGeometry(logical_block_size=64, kernel_block_size=64)
        collect_block_cache_requests(model, BlockCacheRequestContext(geometry=geom))

        ratios = list(cfg.compress_ratios)[:cfg.num_hidden_layers]
        kv_sources = [lid for lid in cfg.kv_source_layer_ids if lid < cfg.num_hidden_layers]
        r2_sources = [lid for lid in kv_sources if ratios[lid] == 2]
        r1_sources = [lid for lid in kv_sources if ratios[lid] == 1]
        named_state = {
            'v41_window_kv_fp8': torch.zeros(
                (cfg.num_hidden_layers, num_slots, cfg.sliding_window, 584),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            'v41_compress_state_r2': {
                lid: torch.zeros((num_slots, 2, 2, cfg.head_dim), dtype=torch.float32, device=device)
                for lid in r2_sources
            },
            'v41_engram_history': {
                0: torch.full((num_slots, 3), -1, dtype=torch.int32, device=device),
            },
        }

        class _StateView:
            def __init__(self, data):
                self._data = data

            def layer(self, name, lid):
                entry = self._data[name]
                return entry[lid]

        block_caches = {
            'v41_compressed_kv_r2_fp8': torch.zeros(
                (max(1, len(r2_sources)), num_blocks, 32, 584), dtype=torch.float8_e4m3fn, device=device
            ),
            'v41_index_kv_r2': torch.zeros(
                (max(1, len(r2_sources)), num_blocks, 32, 1, 132), dtype=torch.uint8, device=device
            ),
            'v41_compressed_kv_r1_fp8': torch.zeros(
                (max(1, len(r1_sources)), num_blocks, 64, 584), dtype=torch.float8_e4m3fn, device=device
            ),
            'v41_index_kv_r1': torch.zeros(
                (max(1, len(r1_sources)), num_blocks, 64, 1, 132), dtype=torch.uint8, device=device
            ),
        }
        return _StateView(named_state), block_caches

    def _run_step(
        self,
        model,
        ctx_mgr,
        state_view,
        block_caches,
        token_ids: list[int],
        history_len: int,
        slot_id: int,
        block_offsets: list[int],
        *,
        is_decoding: bool,
        inputs_embeds: torch.Tensor | None = None,
        extra_kwargs: dict | None = None,
    ):
        from lmdeploy.pytorch.backends.attention import AttentionMetadata
        from lmdeploy.pytorch.config import CacheConfig
        from lmdeploy.pytorch.model_inputs import StepContext

        device = torch.device('cuda')
        q_len = len(token_ids)
        kv_len = history_len + q_len
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        position_ids = torch.arange(history_len, kv_len, dtype=torch.long, device=device).unsqueeze(0)
        q_seqlens = torch.tensor([q_len], dtype=torch.long, device=device)
        kv_seqlens = torch.tensor([kv_len], dtype=torch.int32, device=device)
        q_start_loc = torch.tensor([0], dtype=torch.long, device=device)
        bo = torch.tensor([block_offsets], dtype=torch.int32, device=device)
        state_ids = torch.tensor([slot_id], dtype=torch.long, device=device)
        attn_meta = AttentionMetadata(
            is_decoding=is_decoding,
            block_offsets=bo,
            q_start_loc=q_start_loc,
            q_seqlens=q_seqlens,
            kv_seqlens=kv_seqlens,
            fill_seqlens=q_seqlens,
            quant_policy=0,
        )
        cache_cfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=2, num_gpu_blocks=8, window_size=-1)
        cache_cfg.kernel_block_size = 64
        step_ctx = StepContext(
            input_ids=input_ids,
            model_config=None,
            cache_config=cache_cfg,
            block_offsets=bo,
            position_ids=position_ids,
            attention_mask=None,
            q_seqlens=q_seqlens,
            kv_seqlens=kv_seqlens,
            q_start_loc=q_start_loc,
            kv_caches=[],
            is_decoding=is_decoding,
            sum_kv_seqlen=kv_len,
            max_kv_seqlen=kv_len,
            max_q_seqlen=q_len,
            attn_metadata=attn_meta,
            state_offsets=state_ids,
            named_state_caches=state_view,
            block_caches=block_caches,
        )
        kwargs = extra_kwargs or {}
        with ctx_mgr.context(step_ctx), torch.inference_mode():
            out = model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=[],
                attn_metadata=attn_meta,
                inputs_embeds=inputs_embeds,
                state_ids=state_ids,
                **kwargs,
            )
            hidden = out['hidden_states'] if isinstance(out, dict) else out
            logits = model.get_logits(hidden)
        return out, logits

    def test_tiny_6layer_prefill_chunked_decode_and_r3(self):
        device = torch.device('cuda')
        cfg = _make_tiny_v41_config(num_layers=6, quantized=False)
        model, ctx_mgr = self._init_deterministic_tiny_model(cfg, device, enable_return_routed_experts=True)
        # Ensure well-separated per-layer routing biases so tiny FP8-window rounding cannot flip ties
        # across chunk boundaries while still varying top-2 expert order per layer.
        with torch.no_grad():
            for lid, blk in enumerate(model.layers):
                blk.ffn.gate.bias.zero_()
                blk.ffn.gate.bias[lid % cfg.n_routed_experts] = 2.0
                blk.ffn.gate.bias[(lid * 3 + 2) % cfg.n_routed_experts] = 1.0
        tokens = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]

        # Capture exact gate indices via forward hooks to verify R3 records exact pre-EP order.
        hooked_indices: dict[int, torch.Tensor] = {}
        hooks = [
            blk.ffn.gate.register_forward_hook(
                lambda _m, _inp, out, _lid=lid: hooked_indices.__setitem__(_lid, out[1].detach().clone())
            )
            for lid, blk in enumerate(model.layers)
        ]
        try:
            # Full prefill in slot 0.
            st_full, bc_full = self._allocate_caches(model, cfg, device)
            out_full, logits_full = self._run_step(
                model, ctx_mgr, st_full, bc_full, tokens, 0, slot_id=0, block_offsets=[0, 1], is_decoding=False
            )
        finally:
            for h in hooks:
                h.remove()

        assert isinstance(out_full, dict)
        r3_full = out_full['all_routed_experts']
        assert r3_full.shape == (len(tokens), 6, 2)
        assert r3_full.dtype == torch.uint16
        assert int(r3_full.int().max()) < cfg.n_routed_experts
        assert (r3_full.int() != torch.iinfo(torch.uint16).max).all()
        for lid in range(6):
            assert torch.equal(r3_full[:, lid, :].int(), hooked_indices[lid].int())
        assert torch.isfinite(logits_full).all()

        # Odd-boundary chunked prefill (5 + 4 + 2) + 1-token decode in slot 1 (same model, fresh caches).
        st_ch, bc_ch = self._allocate_caches(model, cfg, device)
        chunks = [(tokens[:5], False), (tokens[5:9], False), (tokens[9:11], False), (tokens[11:12], True)]
        pos = 0
        r3_parts = []
        logit_parts = []
        for chunk, is_dec in chunks:
            o, lg = self._run_step(
                model, ctx_mgr, st_ch, bc_ch, chunk, pos, slot_id=1, block_offsets=[2, 3], is_decoding=is_dec
            )
            r3_parts.append(o['all_routed_experts'])
            logit_parts.append(lg)
            pos += len(chunk)

        r3_chunked = torch.cat(r3_parts, dim=0)
        logits_chunked = torch.cat(logit_parts, dim=1)
        assert r3_chunked.shape == r3_full.shape
        assert torch.equal(r3_chunked, r3_full)
        cos_all = F.cosine_similarity(logits_chunked[0].float(), logits_full[0].float(), dim=-1)
        assert float(cos_all.min()) > 0.999
        torch.testing.assert_close(logits_chunked[0, :5], logits_full[0, :5], atol=1e-3, rtol=1e-3)

        # Verify inputs_embeds path matches input_ids on a single-token prefill.
        st_emb, bc_emb = self._allocate_caches(model, cfg, device)
        emb = model.embed(torch.tensor([tokens[:1]], device=device))
        _, lg_emb = self._run_step(
            model,
            ctx_mgr,
            st_emb,
            bc_emb,
            tokens[:1],
            0,
            slot_id=0,
            block_offsets=[0, 1],
            is_decoding=False,
            inputs_embeds=emb,
        )
        torch.testing.assert_close(lg_emb[0, 0], logits_full[0, 0], atol=1e-2, rtol=1e-2)

        # Verify image inputs are rejected cleanly in text-only mode.
        with pytest.raises(NotImplementedError, match='text-only mode'):
            self._run_step(
                model,
                ctx_mgr,
                st_emb,
                bc_emb,
                tokens[:1],
                0,
                slot_id=0,
                block_offsets=[0, 1],
                is_decoding=False,
                extra_kwargs={'pixel_values': torch.zeros(1, 3, 14, 14, device=device)},
            )

    def test_tiny_6layer_vs_reference_inference(self):
        """Compare tiny 6-layer synthetic forward against official
        meta/inference/model.py."""
        ref_mod = _load_ref_inference_model()
        if ref_mod is None:
            pytest.skip('meta/inference/model.py not present')

        device = torch.device('cuda')
        cfg = _make_tiny_v41_config(num_layers=6, quantized=False)
        model, ctx_mgr = self._init_deterministic_tiny_model(cfg, device, enable_return_routed_experts=True)

        # Build matching official Transformer with identical weights.
        ref_args = ref_mod.ModelArgs(
            max_batch_size=1,
            max_seq_len=256,
            temperature=0.0,
            dtype='bf16',
            expert_dtype='fp4',
            vocab_size=cfg.vocab_size,
            dim=cfg.hidden_size,
            moe_inter_dim=cfg.moe_intermediate_size,
            n_layers=6,
            n_mtp_layers=0,
            n_heads=cfg.num_attention_heads,
            n_routed_experts=cfg.n_routed_experts,
            n_shared_experts=1,
            n_activated_experts=cfg.num_experts_per_tok,
            score_func='sqrtsoftplus',
            norm_topk_prob=True,
            route_scale=1.5,
            swiglu_limit=10.0,
            q_lora_rank=cfg.q_lora_rank,
            head_dim=cfg.head_dim,
            rope_head_dim=cfg.qk_rope_head_dim,
            norm_eps=1e-20,
            o_groups=cfg.o_groups,
            o_lora_rank=cfg.o_lora_rank,
            window_size=cfg.sliding_window,
            compress_ratios=(0, 2, 2, 1, 1, 1),
            kv_source_layers=(1, 3),
            index_source_layers=(1, 3, 5),
            compress_rope_theta=160000.0,
            original_seq_len=65536,
            rope_theta=10000.0,
            rope_factor=16,
            beta_fast=32,
            beta_slow=1,
            index_n_heads=cfg.index_n_heads,
            index_head_dim=cfg.index_head_dim,
            index_topk=cfg.index_topk,
            candidate_source_layer=3,
            candidate_topk_blocks=4,
            candidate_block_size=8,
            hc_mult=4,
            hc_sinkhorn_iters=5,
            hc_eps=1e-6,
            engram_layer_ids=(),
            engram_num_embeddings=(),
            vision_n_layers=0,
            dspark_block_size=0,
            dspark_target_layer_ids=(),
        )
        with ref_mod.set_dtype(torch.bfloat16):
            ref_model = ref_mod.Transformer(ref_args).to(device).eval()

        with torch.no_grad():
            ref_model.embed.weight.copy_(model.embed.weight)
            ref_model.norm.weight.copy_(model.norm.weight)
            ref_model.head.weight.copy_(model.head.weight.float())
            for lid, (blk, rblk) in enumerate(zip(model.layers, ref_model.layers)):
                rblk.attn_norm.weight.copy_(blk.attn_norm.weight)
                rblk.ffn_norm.weight.copy_(blk.ffn_norm.weight)
                for attr in ('hc_attn_fn', 'hc_ffn_fn', 'hc_attn_base', 'hc_ffn_base', 'hc_attn_scale', 'hc_ffn_scale'):
                    getattr(rblk, attr).copy_(getattr(blk, attr))
                rblk.attn.attn_sink.copy_(blk.attn.attn_sink)
                q_rank = cfg.q_lora_rank
                rblk.attn.wq_a.weight.copy_(blk.attn.wq_a_wkv.weight[:q_rank])
                rblk.attn.q_norm.weight.copy_(blk.attn.q_norm.weight)
                rblk.attn.wq_b.weight.copy_(blk.attn.wq_b.weight)
                rblk.attn.wkv.weight.copy_(blk.attn.wq_a_wkv.weight[q_rank:])
                rblk.attn.kv_norm.weight.copy_(blk.attn.kv_norm.weight)
                # DeepseekV4BMM stores [G, group_in, o_lora_rank]; ref stores [G * o_lora_rank, group_in].
                rblk.attn.wo_a.weight.copy_(blk.attn.wo_a.weight.transpose(-1, -2).reshape_as(rblk.attn.wo_a.weight))
                rblk.attn.wo_b.weight.copy_(blk.attn.wo_b.weight)
                if blk.attn.compressor is not None:
                    rblk.attn.compressor.norm.weight.copy_(blk.attn.compressor.norm.weight)
                    rblk.attn.compressor.wkv.weight.copy_(blk.attn.compressor.wkv.weight)
                    if blk.attn.compressor.wgate is not None:
                        rblk.attn.compressor.wgate.weight.copy_(blk.attn.compressor.wgate.weight)
                if blk.attn.indexer is not None:
                    rblk.attn.indexer.wq_b.weight.copy_(blk.attn.indexer.wq_b.weight)
                    rblk.attn.indexer.weights_proj.weight.copy_(blk.attn.indexer.weights_proj.weight)
                    if blk.attn.indexer.owns_k:
                        rblk.attn.indexer.wk.weight.copy_(blk.attn.indexer.wk.weight)
                        rblk.attn.indexer.k_norm.weight.copy_(blk.attn.indexer.k_norm.weight)
                rblk.ffn.gate.weight.copy_(blk.ffn.gate.weight)
                rblk.ffn.gate.bias.copy_(blk.ffn.gate.bias)
                inter = cfg.moe_intermediate_size
                rblk.ffn.shared_experts.w1.weight.copy_(blk.ffn.shared_experts.w13.weight[:inter])
                rblk.ffn.shared_experts.w3.weight.copy_(blk.ffn.shared_experts.w13.weight[inter:])
                rblk.ffn.shared_experts.w2.weight.copy_(blk.ffn.shared_experts.w2.weight)
                for eid in range(cfg.n_routed_experts):
                    rexp = rblk.ffn.experts[eid]
                    gu_w = blk.ffn.experts.gate_up.weight[eid]
                    gu_s = blk.ffn.experts.gate_up.scale[eid]
                    rexp.w1.weight.view(torch.uint8).copy_(gu_w[:inter].view(torch.uint8))
                    rexp.w1.scale.view(torch.uint8).copy_(gu_s[:inter].view(torch.uint8))
                    rexp.w3.weight.view(torch.uint8).copy_(gu_w[inter:].view(torch.uint8))
                    rexp.w3.scale.view(torch.uint8).copy_(gu_s[inter:].view(torch.uint8))
                    rexp.w2.weight.view(torch.uint8).copy_(blk.ffn.experts.down.weight[eid].view(torch.uint8))
                    rexp.w2.scale.view(torch.uint8).copy_(blk.ffn.experts.down.scale[eid].view(torch.uint8))

        tokens = [12, 34, 56, 78, 90, 111, 222]
        x_ids = torch.tensor([tokens[:6]], dtype=torch.long, device=device)
        x_next = torch.tensor([tokens[6:]], dtype=torch.long, device=device)
        ref_mod.get_window_topk_idxs.cache_clear()
        with torch.device(device), ref_mod.set_dtype(torch.bfloat16):
            _, ref_logits_pre, _ = ref_model(x_ids, start_pos=0)
            _, ref_logits_dec, _ = ref_model(x_next, start_pos=6)

        st, bc = self._allocate_caches(model, cfg, device)
        _, lmd_logits_pre = self._run_step(model, ctx_mgr, st, bc, tokens[:6], 0, 0, [0, 1], is_decoding=False)
        _, lmd_logits_dec = self._run_step(model, ctx_mgr, st, bc, tokens[6:], 6, 0, [0, 1], is_decoding=True)

        # Compare prefill last token and decode token logits (allowing FP8-KV vs FP4-KV tolerance).
        cos_pre = F.cosine_similarity(lmd_logits_pre[0, -1].float(), ref_logits_pre[0].float(), dim=-1).item()
        cos_dec = F.cosine_similarity(lmd_logits_dec[0, -1].float(), ref_logits_dec[0].float(), dim=-1).item()
        assert cos_pre > 0.98, f'Prefill cosine similarity too low: {cos_pre}'
        assert cos_dec > 0.98, f'Decode cosine similarity too low: {cos_dec}'

    def test_tiny_quantized_block32_load_and_forward(self):
        """Exercise FP8 [32, 32] UE8M0 linear + wo_a scale-before-weight +
        strict load_weights + forward."""
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

        device = torch.device('cuda')
        cfg = _make_tiny_v41_config(num_layers=6, quantized=True)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=True)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device=device)

        assert model.layers[0].attn.wq_a_wkv.block_size == 32
        assert model.layers[0].ffn.shared_experts.w13.block_size == 32
        assert model.layers[1].attn.indexer.wq_b.block_size == 32

        torch.manual_seed(99)
        params = dict(model.named_parameters())
        expected = model.expected_checkpoint_weight_names(include_external=False)
        tensors: dict[str, torch.Tensor] = {}

        def _make_fp8_pair(out_f: int, in_f: int):
            w = (torch.randn(out_f, in_f) * 0.5).to(torch.float8_e4m3fn)
            s = torch.full((out_f // 32, in_f // 32), 122, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            return w, s

        for name in sorted(expected):
            if name.endswith('.wo_a.weight'):
                wo_in = cfg.num_attention_heads * cfg.head_dim // cfg.o_groups
                w, s = _make_fp8_pair(cfg.o_groups * cfg.o_lora_rank, wo_in)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif name.endswith('.wo_a.scale'):
                continue
            elif name.endswith('.attn.wq_a.weight'):
                w, s = _make_fp8_pair(cfg.q_lora_rank, cfg.hidden_size)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif name.endswith('.attn.wkv.weight'):
                w, s = _make_fp8_pair(cfg.head_dim, cfg.hidden_size)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif name.endswith(('.attn.wq_a.scale', '.attn.wkv.scale')):
                continue
            elif '.shared_experts.' in name and name.endswith('.weight'):
                if '.w2.' in name:
                    w, s = _make_fp8_pair(cfg.hidden_size, cfg.moe_intermediate_size)
                else:
                    w, s = _make_fp8_pair(cfg.moe_intermediate_size, cfg.hidden_size)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif '.shared_experts.' in name and name.endswith('.scale'):
                continue
            elif '.ffn.experts.' in name and name.endswith('.weight'):
                in_f, out_f = (
                    (cfg.moe_intermediate_size, cfg.hidden_size)
                    if '.w2.' in name
                    else (cfg.hidden_size, cfg.moe_intermediate_size)
                )
                tensors[name] = torch.full((out_f, in_f // 2), 0x11, dtype=torch.int8)
            elif '.ffn.experts.' in name and name.endswith('.scale'):
                in_f, out_f = (
                    (cfg.moe_intermediate_size, cfg.hidden_size)
                    if '.w2.' in name
                    else (cfg.hidden_size, cfg.moe_intermediate_size)
                )
                tensors[name] = torch.full((out_f, in_f // 32), 122, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            elif name.endswith('.scale'):
                w_param = params[name[:-6] + '.weight']
                tensors[name] = torch.full(
                    (w_param.size(0) // 32, w_param.size(1) // 32), 122, dtype=torch.uint8
                ).view(torch.float8_e8m0fnu)
            else:
                p = params[name]
                if p.dtype == torch.float8_e4m3fn:
                    tensors[name] = (torch.randn(p.shape) * 0.5).to(torch.float8_e4m3fn)
                elif name.endswith('norm.weight'):
                    tensors[name] = torch.ones(p.shape, dtype=torch.bfloat16)
                elif 'compressor.' in name and name.endswith(('.wkv.weight', '.wgate.weight')):
                    # Checkpoint stores compressor weights in BF16; r=2 promotes to FP32 on load.
                    tensors[name] = torch.randn(p.shape, dtype=torch.bfloat16) * 0.05
                else:
                    tensors[name] = torch.randn(p.shape, dtype=p.dtype) * 0.05

        assert set(tensors) == expected
        # Stream in two shards with .scale appearing before .weight for wo_a.
        items = [(k, tensors[k]) for k in sorted(tensors, reverse=True)]
        mid = len(items) // 2
        model.load_weights(items[:mid])
        model.load_weights(items[mid:])
        process_weights_after_loading(model)
        assert not model._load_buffers
        assert model.layers[1].attn.compressor.wkv.weight.dtype == torch.float32
        assert model.layers[3].attn.compressor.wkv.weight.dtype == torch.bfloat16

        st, bc = self._allocate_caches(model, cfg, device)
        out, logits = self._run_step(model, ctx_mgr, st, bc, [1, 2, 3, 4], 0, 0, [0, 1], is_decoding=False)
        assert torch.isfinite(logits).all()
        assert out['all_routed_experts'].shape == (4, 6, 2)

        # Unpaired wo_a buffer must fail on process_weights_after_loading.
        model.load_weights([('layers.0.attn.wo_a.scale', tensors['layers.0.attn.wo_a.scale'])])
        with pytest.raises(RuntimeError, match='Unpaired wo_a'):
            model.process_weights_after_loading()
        model._load_buffers.clear()

    def test_engram_block32_quant_config(self, tmp_path):
        """Verify V41Engram works cleanly with block_size=32 FP8
        quant_config."""
        from lmdeploy.pytorch.models.deepseek_v41.engram import EngramLayout, V41Engram
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=6, quantized=True)
        layout = EngramLayout.from_config({
            'engram_layer_ids': [1],
            'engram_num_embeddings': [17],
            'engram_max_ngram_size': 2,
            'engram_vocab_size': 16,
            'engram_n_heads': 1,
            'engram_head_dim': 32,
        })
        bm_ctx = _build_ctx_for_config(cfg)
        device = torch.device('cuda')
        with build_model_context(bm_ctx):
            mod = V41Engram(
                layer_id=1,
                layer_hash_index=0,
                layout=layout,
                hidden_size=64,
                hc_mult=4,
                norm_eps=1e-20,
                quant_config=cfg.quantization_config,
                dtype=torch.bfloat16,
                device=device,
                placement='cpu',
            )
        assert mod.wkv.block_size == 32
        w_u8 = torch.zeros((17, 32), dtype=torch.uint8)
        s_u8 = torch.full((17, 1), 127, dtype=torch.uint8)
        mod.store.set_tables(w_u8, s_u8, 0, 17)
        mod.wkv.weight.copy_(torch.zeros_like(mod.wkv.weight))
        mod.wkv.weight_scale_inv.fill_(1.0)
        mod.wkv.update_weights()
        x = torch.randn(1, 3, 4, 64, device=device, dtype=torch.bfloat16)
        out = mod(x, torch.tensor([[0], [1], [2]], device=device))
        assert out.shape == x.shape
        assert torch.isfinite(out).all()

    def test_engram_placement_and_load_external_weights_dist_group(self, monkeypatch):
        """Verify auto placement uses attn_tp (not global world_size) and
        load_external_weights accepts DistGroup."""
        from types import SimpleNamespace

        from lmdeploy.pytorch.distributed import DistGroup
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod

        # Auto placement selects 'gpu' for TP8 or intra-node NVLink >= 8 (DP8+EP8), else 'cpu'.
        monkeypatch.delenv('LMDEPLOY_ENGRAM_PLACEMENT', raising=False)
        monkeypatch.setattr(v41_model_mod, 'check_intra_node_nvlink_p2p', lambda device=None: (False, 1))
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn': (1, 0))
        assert v41_model_mod._resolve_engram_placement() == 'cpu'
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn': (4, 0))
        assert v41_model_mod._resolve_engram_placement() == 'cpu'
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn': (8, 0))
        assert v41_model_mod._resolve_engram_placement() == 'gpu'
        # DP8+EP8 with intra-node NVLink P2P (attn_tp=1, local_ws=8) auto-selects 'gpu'; DP4 stays 'cpu'.
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn': (1, 0))
        monkeypatch.setattr(v41_model_mod, 'check_intra_node_nvlink_p2p', lambda device=None: (True, 8))
        assert v41_model_mod._resolve_engram_placement() == 'gpu'
        monkeypatch.setattr(v41_model_mod, 'check_intra_node_nvlink_p2p', lambda device=None: (True, 4))
        assert v41_model_mod._resolve_engram_placement() == 'cpu'
        monkeypatch.setattr(v41_model_mod, 'check_intra_node_nvlink_p2p', lambda device=None: (False, 8))
        assert v41_model_mod._resolve_engram_placement() == 'cpu'

        # Build a lightweight instance without allocating weights to verify DistGroup handling (no .world_size).
        real_dg_tp1 = DistGroup(rank=0)
        assert not hasattr(real_dg_tp1, 'world_size')
        sentinel_pg = object()
        real_dg_tp4 = DistGroup(rank=2, cpu_group=sentinel_pg, gpu_group=sentinel_pg)
        assert not hasattr(real_dg_tp4, 'world_size')

        for tp_ws, dg, expected_tp_group in ((1, real_dg_tp1, None), (4, real_dg_tp4, real_dg_tp4)):
            captured = {}

            class _FakeStore:
                is_loaded = False

            class _FakeEngram:
                def __init__(self):
                    self.store = _FakeStore()

                def load_embed_from_source(self, **kwargs):
                    captured.update(kwargs)
                    self.store.is_loaded = True

            fake_model = object.__new__(v41_model_mod.DeepseekV41ForCausalLM)
            fake_model.config = SimpleNamespace(_model_path=None, _name_or_path=None)
            fake_model.engram_layout = SimpleNamespace(layer_ids=(1,))
            fake_model.engram_hasher = object()
            fake_model._engram_embed_names = frozenset({
                'layers.1.engram.embed.weight',
                'layers.1.engram.embed.scale',
            })
            fake_model._loaded_external_keys = set()
            fake_model._online_engram_invalidated_layers = set()
            fake_model.layers = [
                SimpleNamespace(layer_id=0, engram=None),
                SimpleNamespace(layer_id=1, engram=_FakeEngram()),
            ]
            monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn', _ws=tp_ws: (_ws, 0))
            monkeypatch.setattr(
                v41_model_mod,
                'get_dist_manager',
                lambda _dg=dg: SimpleNamespace(current_context=lambda: SimpleNamespace(tp_group=_dg)),
            )
            fake_model.load_external_weights('/tmp/fake_v41', runai_uri='s3://bucket/model', device='cuda:0')
            assert captured['tp_group'] is expected_tp_group
            assert captured['model_path'] == '/tmp/fake_v41'
            assert captured['runai_uri'] == 's3://bucket/model'
            assert captured['tensor_name_prefix'] == 'layers.1.engram.embed'


def _make_engram_v41_config(
    *,
    hidden_size: int = 256,
    hc_sinkhorn_iters: int = 5,
    engram_layer_ids: list[int] | None = None,
    n_routed_experts: int = 4,
    num_experts_per_tok: int = 1,
    model_path: str | None = None,
):
    from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config
    from lmdeploy.pytorch.models.deepseek_v41.engram import EngramLayout

    e_layers = [1] if engram_layer_ids is None else list(engram_layer_ids)
    e_num_emb: list[int] = []
    if e_layers:
        layout = EngramLayout.from_config({
            'engram_layer_ids': e_layers,
            'engram_max_ngram_size': 4,
            'engram_vocab_size': 16,
            'engram_n_heads': 1,
            'engram_head_dim': 32,
        })
        assert layout is not None
        e_num_emb = list(layout.num_embeddings)
    text_cfg = {
        'vocab_size': 256,
        'hidden_size': hidden_size,
        'moe_intermediate_size': 128,
        'num_hidden_layers': 4,
        'num_attention_heads': 8,
        'num_key_value_heads': 1,
        'head_dim': 512,
        'qk_rope_head_dim': 64,
        'q_lora_rank': 64,
        'o_lora_rank': 64,
        'o_groups': 4,
        'hidden_act': 'silu',
        'swiglu_limit': 10.0,
        'rms_norm_eps': 1e-20,
        'attention_bias': False,
        'tie_word_embeddings': False,
        'max_position_embeddings': 1048576,
        'rope_theta': 10000,
        'rope_scaling': {
            'rope_type': 'yarn',
            'factor': 16,
            'beta_fast': 32,
            'beta_slow': 1,
            'original_max_position_embeddings': 65536,
        },
        'n_routed_experts': n_routed_experts,
        'n_shared_experts': 1,
        'num_experts_per_tok': num_experts_per_tok,
        'scoring_func': 'sqrtsoftplus',
        'topk_method': 'noaux_tc',
        'norm_topk_prob': True,
        'routed_scaling_factor': 1.5,
        'sliding_window': 128,
        # L0: cr=0, L1: cr=2 (kv+idx source), L2: cr=1 (kv+idx+cand source), L3: cr=1 (idx consumer)
        'compress_ratios': [0, 2, 1, 1],
        'compress_rope_theta': 160000,
        'kv_source_layer_ids': [1, 2],
        'index_source_layer_ids': [1, 2, 3],
        'index_n_heads': 8,
        'index_head_dim': 128,
        'index_topk': 16,
        'candidate_source_layer_id': 2,
        'candidate_topk_blocks': 4,
        'candidate_block_size': 8,
        'hc_mult': 4,
        'hc_sinkhorn_iters': hc_sinkhorn_iters,
        'hc_eps': 1e-6,
        'engram_layer_ids': e_layers,
        'engram_num_embeddings': e_num_emb,
        'engram_max_ngram_size': 4 if e_layers else 1,
        'engram_vocab_size': 16 if e_layers else 0,
        'engram_n_heads': 1 if e_layers else 0,
        'engram_head_dim': 32 if e_layers else 0,
        'engram_pad_token_id': 2,
        'engram_compressed_vocab_size': 256 if e_layers else 0,
        'num_nextn_predict_layers': 0,
        'dspark_block_size': 0,
        'dspark_noise_token_id': None,
        'dspark_target_layer_ids': [],
    }
    return DeepseekV41Config(
        architectures=['DeepseekV41ForCausalLM'],
        dtype='bfloat16',
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        image_token_id=129264,
        quantization_config=None,
        expert_dtype='fp4',
        text_config=text_cfg,
        vision_config=None,
        _model_path=model_path,
    )


def _write_tiny_engram_ckpt(ckpt_dir: Path, cfg) -> None:
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from lmdeploy.pytorch.models.deepseek_v41.engram import EngramLayout, V41Engram

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab = {f'tok{i}': i for i in range(cfg.vocab_size)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token='tok0'))
    tok.save(str(ckpt_dir / 'tokenizer.json'))

    layout = EngramLayout.from_config(cfg.text_config)
    if layout is None:
        return
    gen = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    shard_name = 'model-engram.safetensors'
    for lid, n_rows in zip(layout.layer_ids, layout.num_embeddings):
        w_name, s_name = V41Engram.embed_tensor_names(lid)
        w_fp8 = (torch.randn((n_rows, layout.head_dim), generator=gen) * 0.5).to(torch.float8_e4m3fn)
        s_u8 = torch.randint(120, 128, (n_rows, layout.head_dim // 32), generator=gen, dtype=torch.uint8)
        tensors[w_name] = w_fp8
        tensors[s_name] = s_u8.view(torch.float8_e8m0fnu)
        weight_map[w_name] = shard_name
        weight_map[s_name] = shard_name
    save_file(tensors, str(ckpt_dir / shard_name))
    (ckpt_dir / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': weight_map}))


def _load_model_engram_tables(model, ckpt_dir: Path, shm_dir: Path, device: torch.device) -> None:
    if model.engram_hasher is None and model.engram_layout is not None:
        model._init_engram_hasher(str(ckpt_dir), device=device)
    for layer in model.layers:
        if layer.engram is not None:
            layer.engram.load_embed_from_source(str(ckpt_dir), device=device, shm_dir=str(shm_dir), chunk_bytes=512)


def _close_model_engram_tables(model) -> None:
    for layer in model.layers:
        if layer.engram is not None:
            layer.engram.store.close()


def _make_batch_step(
    token_ids_1d: list[int],
    q_lens: list[int],
    kv_lens: list[int],
    slot_ids: list[int],
    block_offsets: list[list[int]],
    state_view,
    block_caches,
    device: torch.device,
    *,
    is_decoding: bool,
    num_gpu_blocks: int = 8,
    model_config=None,
):
    from lmdeploy.pytorch.backends.attention import AttentionMetadata
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.model_inputs import StepContext

    input_ids = torch.tensor([token_ids_1d], dtype=torch.long, device=device)
    pos_list: list[int] = []
    for ql, kvl in zip(q_lens, kv_lens):
        pos_list.extend(range(kvl - ql, kvl))
    position_ids = torch.tensor([pos_list], dtype=torch.long, device=device)
    q_seqlens = torch.tensor(q_lens, dtype=torch.int32, device=device)
    kv_seqlens = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    q_start_loc = torch.tensor([sum(q_lens[:i]) for i in range(len(q_lens))], dtype=torch.int32, device=device)
    bo = torch.tensor(block_offsets, dtype=torch.int32, device=device)
    s_ids = torch.tensor(slot_ids, dtype=torch.long, device=device)
    attn_meta = AttentionMetadata(
        is_decoding=is_decoding,
        block_offsets=bo,
        q_start_loc=q_start_loc,
        q_seqlens=q_seqlens,
        kv_seqlens=kv_seqlens,
        fill_seqlens=q_seqlens,
        quant_policy=0,
    )
    cache_cfg = CacheConfig(
        max_batches=max(4, len(q_lens)),
        block_size=64,
        num_cpu_blocks=2,
        num_gpu_blocks=num_gpu_blocks,
        window_size=-1,
    )
    cache_cfg.kernel_block_size = 64
    step_ctx = StepContext(
        input_ids=input_ids,
        model_config=model_config,
        cache_config=cache_cfg,
        block_offsets=bo,
        position_ids=position_ids,
        attention_mask=None,
        q_seqlens=q_seqlens,
        kv_seqlens=kv_seqlens,
        q_start_loc=q_start_loc,
        kv_caches=[],
        is_decoding=is_decoding,
        sum_kv_seqlen=sum(kv_lens),
        max_kv_seqlen=max(kv_lens),
        swa_q_lengths=tuple(q_lens),
        max_q_seqlen=max(q_lens),
        attn_metadata=attn_meta,
        state_offsets=s_ids,
        named_state_caches=state_view,
        block_caches=block_caches,
    )
    if not is_decoding and len(q_lens) > 1:
        from types import SimpleNamespace
        step_ctx.prefill_layout = SimpleNamespace(lengths=tuple(q_lens), remaining=())
    return step_ctx, dict(
        input_ids=input_ids,
        position_ids=position_ids,
        past_key_values=[],
        attn_metadata=attn_meta,
        inputs_embeds=None,
        state_ids=s_ids,
    )


@pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
class TestDeepseekV41C8cPerfAndCudaGraph:
    _init_deterministic_tiny_model = TestDeepseekV41TinyForward._init_deterministic_tiny_model
    _allocate_caches = TestDeepseekV41TinyForward._allocate_caches
    _run_step = TestDeepseekV41TinyForward._run_step

    def test_shifted_mhc_5120_and_l0_presum_parity_and_refresh(self, tmp_path, monkeypatch):
        """Verify fused TileLang shifted mHC-5120 + L0 pre-sum parity, boundary
        count, fallback, and refresh."""
        if torch.cuda.get_device_capability()[0] < 9:
            pytest.skip('SM90+ required for shifted_mhc_5120')

        from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_shifted_5120 as mhc
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_shifted_5120 import presum_hc_fn

        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        monkeypatch.setenv('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', '1')
        device = torch.device('cuda:0')
        ckpt_dir = tmp_path / 'ckpt'
        cfg = _make_engram_v41_config(hidden_size=5120, hc_sinkhorn_iters=20, engram_layer_ids=[1])
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)

        # Deterministic build context keeps L0 pre-sum disabled and skips shifted_mhc warmup.
        det_model, _ = self._init_deterministic_tiny_model(
            cfg, device, enable_return_routed_experts=False, enable_deterministic=True
        )
        assert det_model.enable_deterministic is True
        assert det_model._l0_hc_attn_fn_sum is None
        assert det_model._shifted_mhc_warmed is False
        _close_model_engram_tables(det_model)
        del det_model

        model, ctx_mgr = self._init_deterministic_tiny_model(
            cfg,
            device,
            enable_return_routed_experts=False,
            enable_deterministic=False,
            weight_std=0.01,
            expert_scale_exp=116,
        )
        try:
            _load_model_engram_tables(model, ckpt_dir, tmp_path / 'shm', device)
            assert model._shifted_mhc_warmed is True
            assert model._l0_hc_attn_fn_sum is not None
            assert torch.equal(model._l0_hc_attn_fn_sum, presum_hc_fn(model.layers[0].hc_attn_fn, 4))
            assert model._engram_stream is not None
            # Separate gate biases so tiny rounding cannot flip top-1 routing across fused vs fallback.
            with torch.no_grad():
                for lid, blk in enumerate(model.layers):
                    blk.ffn.gate.bias.zero_()
                    blk.ffn.gate.bias[lid % 4] = 2.0

            orig_fused = mhc.shifted_mhc_post_proj_norm
            orig_l0 = mhc.l0_hc_mixes
            counts = {'fused': 0, 'l0': 0}

            def _spy_fused(*args, **kwargs):
                counts['fused'] += 1
                return orig_fused(*args, **kwargs)

            def _spy_l0(*args, **kwargs):
                counts['l0'] += 1
                return orig_l0(*args, **kwargs)

            monkeypatch.setattr(mhc, 'shifted_mhc_post_proj_norm', _spy_fused)
            monkeypatch.setattr(mhc, 'l0_hc_mixes', _spy_l0)

            def _compare_run(
                tokens: list[int],
                is_decoding: bool,
                expected_fused: int,
                *,
                min_cos: float = 0.9999,
                max_abs_tol: float = 1e-2,
            ):
                st_f, bc_f = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=2)
                st_r, bc_r = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=2)
                counts['fused'] = 0
                counts['l0'] = 0
                model.enable_deterministic = False
                h_f, lg_f = self._run_step(
                    model, ctx_mgr, st_f, bc_f, tokens, 0, slot_id=0, block_offsets=[1, 2, 3], is_decoding=is_decoding
                )
                assert counts['fused'] == expected_fused
                assert counts['l0'] == 1

                counts['fused'] = 0
                counts['l0'] = 0
                model.enable_deterministic = True
                h_r, lg_r = self._run_step(
                    model, ctx_mgr, st_r, bc_r, tokens, 0, slot_id=0, block_offsets=[1, 2, 3], is_decoding=is_decoding
                )
                assert counts['fused'] == 0
                assert counts['l0'] == 0
                model.enable_deterministic = False

                cos_h = F.cosine_similarity(h_f.reshape(-1, 5120).float(), h_r.reshape(-1, 5120).float(), dim=-1)
                assert float(cos_h.min()) > min_cos, f'T={len(tokens)} hidden cos={float(cos_h.min())}'
                max_diff_h = float((h_f.float() - h_r.float()).abs().max())
                assert max_diff_h <= max_abs_tol, f'T={len(tokens)} hidden max_diff={max_diff_h}'
                cos_lg = F.cosine_similarity(lg_f.reshape(-1, 256).float(), lg_r.reshape(-1, 256).float(), dim=-1)
                assert float(cos_lg.min()) > min_cos, f'T={len(tokens)} logits cos={float(cos_lg.min())}'

            # 4 layers with Engram on L1: 4 attn->ffn + 3 ffn->attn - 1 (L0->L1 Engram) = 6 interior boundaries.
            _compare_run([7], is_decoding=True, expected_fused=6)  # tile_n=2
            _compare_run(list(range(1, 17)), is_decoding=False, expected_fused=6)  # tile_n=6
            # Longer tails use the BF16x2 projection path.
            toks_129 = [i % 200 + 3 for i in range(129)]
            _compare_run(toks_129, is_decoding=False, expected_fused=0, min_cos=0.995, max_abs_tol=0.05)
            # Without l0_hc_mixes or hc_mixes_prefill splits, M > 128 mHC matches deterministic 7-kernel bitwise.
            saved_l0_sum = model._l0_hc_attn_fn_sum
            saved_hc_splits = [(ly._hc_attn_fn_hi, ly._hc_ffn_fn_hi) for ly in model.layers]
            model._l0_hc_attn_fn_sum = None
            for ly in model.layers:
                ly._hc_attn_fn_hi = None
                ly._hc_ffn_fn_hi = None
            try:
                st_a, bc_a = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=2)
                st_b, bc_b = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=2)
                model.enable_deterministic = False
                for ly in model.layers:
                    ly.ffn.gate.enable_deterministic = True
                    ly.ffn.shared_experts.enable_deterministic = True
                    if ly.attn.compressor is not None:
                        ly.attn.compressor.enable_deterministic = True
                h_a, _ = self._run_step(model, ctx_mgr, st_a, bc_a, toks_129, 0, 0, [1, 2, 3], is_decoding=False)
                model.enable_deterministic = True
                h_b, _ = self._run_step(model, ctx_mgr, st_b, bc_b, toks_129, 0, 0, [1, 2, 3], is_decoding=False)
                model.enable_deterministic = False
                assert torch.equal(h_a, h_b)
            finally:
                model._l0_hc_attn_fn_sum = saved_l0_sum
                for ly, (a_hi, f_hi) in zip(model.layers, saved_hc_splits):
                    ly._hc_attn_fn_hi = a_hi
                    ly._hc_ffn_fn_hi = f_hi

            # Verify L0 pre-sum refreshes after in-place RL weight update + process_weights_after_loading().
            old_sum = model._l0_hc_attn_fn_sum.clone()
            with torch.no_grad():
                model.layers[0].hc_attn_fn.mul_(-0.75).add_(0.005)
            model.process_weights_after_loading()
            assert not torch.equal(model._l0_hc_attn_fn_sum, old_sum)
            assert torch.equal(model._l0_hc_attn_fn_sum, presum_hc_fn(model.layers[0].hc_attn_fn, 4))
            _compare_run([42], is_decoding=True, expected_fused=6)

            # Verify dim=5120 fused mHC + L0 pre-sum + UVA Engram captures and replays with zero host syncs.
            if not model.layers[1].engram.store.has_uva:
                pytest.skip('CUDA UVA host registration unavailable in this container')
            monkeypatch.setattr(mhc, 'shifted_mhc_post_proj_norm', orig_fused)
            monkeypatch.setattr(mhc, 'l0_hc_mixes', orig_l0)
            st_g, bc_g = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=2)
            st_e, bc_e = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=2)
            ctx_w, kw_w = _make_batch_step([5], [1], [1], [0], [[0, 1]], st_g, bc_g, device, is_decoding=True)
            with ctx_mgr.context(ctx_w), torch.inference_mode():
                _ = model(**kw_w)
            ctx_e1, kw_e1 = _make_batch_step([5], [1], [1], [0], [[0, 1]], st_e, bc_e, device, is_decoding=True)
            with ctx_mgr.context(ctx_e1), torch.inference_mode():
                _ = model(**kw_e1)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            try:
                with torch.cuda.stream(cap_stream), ctx_mgr.context(ctx_w), torch.inference_mode():
                    with torch.cuda.graph(graph, stream=cap_stream):
                        torch.cuda.set_sync_debug_mode('error')
                        h_buf = model(**kw_w)
                        lg_buf = model.get_logits(h_buf)
                        torch.cuda.set_sync_debug_mode(0)
                    torch.cuda.set_sync_debug_mode('error')
                    kw_w['input_ids'].fill_(19)
                    kw_w['position_ids'].fill_(1)
                    kw_w['attn_metadata'].kv_seqlens.fill_(2)
                    graph.replay()
                    torch.cuda.set_sync_debug_mode(0)
                torch.cuda.current_stream(device).wait_stream(cap_stream)
            finally:
                torch.cuda.set_sync_debug_mode(0)

            ctx_e2, kw_e2 = _make_batch_step([19], [1], [2], [0], [[0, 1]], st_e, bc_e, device, is_decoding=True)
            with ctx_mgr.context(ctx_e2), torch.inference_mode():
                h_ref = model(**kw_e2)
                lg_ref = model.get_logits(h_ref)
            cos_g = F.cosine_similarity(lg_buf.reshape(-1).float(), lg_ref.reshape(-1).float(), dim=-1).item()
            assert cos_g > 0.9999, f'dim=5120 CUDA graph replay cos={cos_g}'
            del graph
            torch.cuda.synchronize()
        finally:
            _close_model_engram_tables(model)

    @pytest.mark.parametrize('placement', ['cpu', 'gpu'])
    def test_async_engram_prefetch_parity(self, tmp_path, monkeypatch, placement):
        """Verify async Engram prefetch matches inline bitwise and skips long
        CPU eager prefills."""
        from lmdeploy.pytorch.models.deepseek_v41.engram import V41Engram

        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', placement)
        device = torch.device('cuda:0')
        ckpt_dir = tmp_path / f'ckpt_{placement}'
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1, 3])
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)

        model, ctx_mgr = self._init_deterministic_tiny_model(cfg, device, enable_return_routed_experts=True)
        try:
            _load_model_engram_tables(model, ckpt_dir, tmp_path / f'shm_{placement}', device)
            if placement == 'cpu':
                if not model.layers[1].engram.store.has_uva:
                    pytest.skip('CUDA UVA host registration unavailable in this container')
                assert model.layers[1].engram.store.has_uva
                assert model.layers[3].engram.store.has_uva

            orig_pf = V41Engram.prefetch_local
            orig_fwd = V41Engram.forward
            pf_layers: list[int] = []
            fwd_had_pf: list[int] = []

            def _spy_pf(self_eng, *args, **kwargs):
                res = orig_pf(self_eng, *args, **kwargs)
                if res is not None:
                    pf_layers.append(self_eng.layer_id)
                return res

            def _spy_fwd(self_eng, *args, **kwargs):
                if kwargs.get('prefetched') is not None or kwargs.get('prefetched_kv') is not None:
                    fwd_had_pf.append(self_eng.layer_id)
                return orig_fwd(self_eng, *args, **kwargs)

            monkeypatch.setattr(V41Engram, 'prefetch_local', _spy_pf)
            monkeypatch.setattr(V41Engram, 'forward', _spy_fwd)

            st_pf, bc_pf = self._allocate_caches(model, cfg, device, num_blocks=20, num_slots=4)
            st_in, bc_in = self._allocate_caches(model, cfg, device, num_blocks=20, num_slots=4)
            ctx_pf, kw_pf = _make_batch_step(
                [11, 22, 33, 44], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 2, 3],
                [[0, 1], [2, 3], [4, 5], [6, 7]], st_pf, bc_pf, device, is_decoding=True, num_gpu_blocks=20
            )
            with ctx_mgr.context(ctx_pf), torch.inference_mode():
                out_pf = model(**kw_pf)
                lg_pf = model.get_logits(out_pf['hidden_states'])
            assert pf_layers == [1, 3]
            assert fwd_had_pf == [1, 3]

            # Force prefetch_local -> None (also exercises the zero-prefetch stream join guard).
            monkeypatch.setattr(V41Engram, 'prefetch_local', lambda self_eng, *a, **k: None)
            fwd_had_pf.clear()
            ctx_in, kw_in = _make_batch_step(
                [11, 22, 33, 44], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 2, 3],
                [[0, 1], [2, 3], [4, 5], [6, 7]], st_in, bc_in, device, is_decoding=True, num_gpu_blocks=20
            )
            with ctx_mgr.context(ctx_in), torch.inference_mode():
                out_in = model(**kw_in)
                lg_in = model.get_logits(out_in['hidden_states'])
            assert fwd_had_pf == []
            assert torch.equal(out_pf['hidden_states'], out_in['hidden_states'])
            assert torch.equal(lg_pf, lg_in)
            assert torch.equal(out_pf['all_routed_experts'], out_in['all_routed_experts'])

            # Long eager CPU prefill (> _ENGRAM_UVA_MAX_TOKENS) prefetches asynchronously via UVA
            # and matches the inline pinned-staging path bitwise.
            if placement == 'cpu':
                monkeypatch.setattr(V41Engram, 'prefetch_local', _spy_pf)
                pf_layers.clear()
                fwd_had_pf.clear()
                st_long, bc_long = self._allocate_caches(model, cfg, device, num_blocks=20, num_slots=2)
                st_long_in, bc_long_in = self._allocate_caches(model, cfg, device, num_blocks=20, num_slots=2)
                long_tokens = [i % 250 + 3 for i in range(1025)]
                ctx_l, kw_l = _make_batch_step(
                    long_tokens, [1025], [1025], [0], [list(range(17))],
                    st_long, bc_long, device, is_decoding=False, num_gpu_blocks=20
                )
                with ctx_mgr.context(ctx_l), torch.inference_mode():
                    out_l_pf = model(**kw_l)
                assert pf_layers == [1, 3]
                assert fwd_had_pf == [1, 3]

                monkeypatch.setattr(V41Engram, 'prefetch_local', lambda self_eng, *a, **k: None)
                fwd_had_pf.clear()
                ctx_li, kw_li = _make_batch_step(
                    long_tokens, [1025], [1025], [0], [list(range(17))],
                    st_long_in, bc_long_in, device, is_decoding=False, num_gpu_blocks=20
                )
                with ctx_mgr.context(ctx_li), torch.inference_mode():
                    out_l_in = model(**kw_li)
                assert fwd_had_pf == []
                assert torch.equal(out_l_pf['hidden_states'], out_l_in['hidden_states'])
                assert torch.equal(out_l_pf['all_routed_experts'], out_l_in['all_routed_experts'])

                # Pinned DMA runs on a background worker for large eager prefill only.
                monkeypatch.setattr(type(model.layers[1].engram.store), 'has_uva', property(lambda _self: False))
                assert model._can_prefetch_engram(model.layers[1], 1025, False, False)
                assert not model._can_prefetch_engram(model.layers[1], 1025, False, True)
                assert not model._can_prefetch_engram(model.layers[1], 8, True, False)
        finally:
            _close_model_engram_tables(model)

    def test_cudagraph_bucket_cap_and_support_gate(self, tmp_path, monkeypatch):
        """Verify block_offsets bucket cap (321,977 -> 256), DP alignment, and
        UVA support gate."""
        from types import SimpleNamespace

        from lmdeploy.pytorch.model_inputs import step_ctx_manager
        from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta

        device = torch.device('cuda:0')
        ckpt_dir = tmp_path / 'ckpt_gate'
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)

        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        model, ctx_mgr = self._init_deterministic_tiny_model(cfg, device, enable_return_routed_experts=False)
        try:
            _load_model_engram_tables(model, ckpt_dir, tmp_path / 'shm_uva', device)
            if not model.layers[1].engram.store.has_uva:
                pytest.skip('CUDA UVA host registration unavailable in this container')
            st, bc = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=2)

            with step_ctx_manager(ctx_mgr):
                ctx_pre, kw_pre = _make_batch_step([1], [1], [1], [0], [[0]], st, bc, device, is_decoding=False)
                with ctx_mgr.context(ctx_pre):
                    assert model.support_cuda_graph(**kw_pre) is False

                ctx_dec, kw_dec = _make_batch_step(
                    [1, 2], [1, 1], [1, 1], [0, 1], [[0], [0]], st, bc, device, is_decoding=True, num_gpu_blocks=321977
                )
                with ctx_mgr.context(ctx_dec):
                    assert model.support_cuda_graph(**kw_dec) is True
                    # get_cudagraph_extra_key is called by CUDAGraphRunner without attn_metadata in kwargs.
                    assert model.get_cudagraph_extra_key(state_ids=kw_dec['state_ids']) == (256, )
                    gm = CudaGraphMeta(
                        max_batchs=4,
                        max_tokens=4,
                        num_blocks=321977,
                        is_decoding=True,
                        device=device,
                        input_buffers={},
                        output_buffers={},
                        vocab_size=256,
                        is_ssm=True,
                        block_size=64,
                        decode_query_len=1,
                    )
                    bufs = model.make_buffers_cudagraph(gm, **kw_dec)
                    assert gm.num_blocks == 256
                    assert bufs['block_offsets'].shape == (4, 256)
                    assert bufs['state_ids'].shape == (4, )

                # Crossing 256 -> 257 blocks doubles the bucket to 512.
                ctx_256, _ = _make_batch_step(
                    [1], [1], [1], [0], [[0] * 256], st, bc, device, is_decoding=True, num_gpu_blocks=321977
                )
                ctx_257, _ = _make_batch_step(
                    [1], [1], [1], [0], [[0] * 257], st, bc, device, is_decoding=True, num_gpu_blocks=321977
                )
                with ctx_mgr.context(ctx_256):
                    assert model.get_cudagraph_extra_key() == (256, )
                with ctx_mgr.context(ctx_257):
                    assert model.get_cudagraph_extra_key() == (512, )

                # DP ranks with different trailing padding widths agree via dp_meta.max_kv_seqlen.
                ctx_300, kw_300 = _make_batch_step(
                    [1], [1], [128], [0], [[0] * 300], st, bc, device, is_decoding=True, num_gpu_blocks=321977
                )
                ctx_300.dp_meta = SimpleNamespace(max_kv_seqlen=128, dp_is_decoding=True)
                gm.input_buffers = bufs
                with ctx_mgr.context(ctx_300):
                    assert model.get_cudagraph_extra_key() == (256, )
                    filled = model.fill_buffers_cudagraph(gm, **kw_300)
                    assert filled['attn_metadata'].block_offsets.shape == (4, 256)

                # Without dp_meta, wider block_offsets into a smaller bucket must raise rather than truncate.
                ctx_bad, kw_bad = _make_batch_step(
                    [1], [1], [128], [0], [[0] * 300], st, bc, device, is_decoding=True, num_gpu_blocks=321977
                )
                with ctx_mgr.context(ctx_bad), pytest.raises(ValueError, match='exceeds CUDA graph bucket capacity'):
                    model.fill_buffers_cudagraph(gm, **kw_bad)

                # Reload CPU Engram with UVA disabled -> support_cuda_graph returns False cleanly.
                monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '0')
                _load_model_engram_tables(model, ckpt_dir, tmp_path / 'shm_nouva', device)
                assert not model.layers[1].engram.store.has_uva
                with ctx_mgr.context(ctx_dec):
                    assert model.support_cuda_graph(**kw_dec) is False
        finally:
            _close_model_engram_tables(model)

    @pytest.mark.parametrize('enable_r3', [False, True])
    def test_cudagraph_capture_and_replay_end_to_end(self, tmp_path, monkeypatch, enable_r3):
        """End-to-end CUDASingleGraphRunner + CUDAGraph replay with Engram UVA,
        padded state_ids, and R3."""
        from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
        from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder
        from lmdeploy.pytorch.model_inputs import step_ctx_manager

        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        device = torch.device('cuda:0')
        ckpt_dir = tmp_path / f'ckpt_cg_{enable_r3}'
        cfg = _make_engram_v41_config(
            hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1, 3], n_routed_experts=8, num_experts_per_tok=2
        )
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)
        model_cfg = DeepseekV41ModelConfigBuilder.build(cfg, model_path=str(ckpt_dir), tp=1)
        assert bool(model_cfg.states_shapes)

        model, ctx_mgr = self._init_deterministic_tiny_model(cfg, device, enable_return_routed_experts=enable_r3)
        # Separate gate biases so tiny numerical rounding cannot flip top-2 experts across runs.
        with torch.no_grad():
            for lid, blk in enumerate(model.layers):
                blk.ffn.gate.bias.zero_()
                blk.ffn.gate.bias[lid % 8] = 2.0
                blk.ffn.gate.bias[(lid * 3 + 1) % 8] = 1.0
        try:
            _load_model_engram_tables(model, ckpt_dir, tmp_path / f'shm_cg_{enable_r3}', device)
            if not model.layers[1].engram.store.has_uva:
                pytest.skip('CUDA UVA host registration unavailable in this container')
            st_g, bc_g = self._allocate_caches(model, cfg, device, num_blocks=16, num_slots=6)
            st_e, bc_e = self._allocate_caches(model, cfg, device, num_blocks=16, num_slots=6)

            # Seed slot 0 (which must remain untouched by padded slot=-1 rows!) and active slots 1, 2.
            sentinel_win = torch.ones_like(st_g._data['v41_window_kv_fp8'][:, 0]).clone()
            st_g._data['v41_window_kv_fp8'][:, 0].copy_(sentinel_win)
            st_g._data['v41_engram_history'][0][0].copy_(torch.tensor([7, 8, 9], dtype=torch.int32, device=device))

            runner = CUDASingleGraphRunner(
                model,
                max_batches=4,
                max_tokens=4,
                num_blocks=321977,
                is_decoding=True,
                decode_query_len=1,
                pool=torch.cuda.graphs.graph_pool_handle(),
                model_config=model_cfg,
                device=device,
            )

            # Step 1 (capture with batch=2 padded into max_batches=4; capture returns warmup output).
            # Physical block 0 is reserved by CacheConfigBuilder (num_reserved_gpu_blocks=1) for padded graph rows.
            ctx_g1, kw_g1 = _make_batch_step(
                [10, 20], [1, 1], [1, 1], [1, 2], [[1, 2], [3, 4]],
                st_g, bc_g, device, is_decoding=True, num_gpu_blocks=16, model_config=model_cfg
            )
            run_stream = torch.cuda.Stream(device=device)
            run_stream.wait_stream(torch.cuda.current_stream(device))
            orig_model_fwd = runner._model_forward

            def _checked_model_fwd(*args, **kwargs):
                # Enforce zero host syncs strictly during capture body (capture_begin/end itself syncs).
                if torch.cuda.is_current_stream_capturing():
                    torch.cuda.set_sync_debug_mode('error')
                    try:
                        return orig_model_fwd(*args, **kwargs)
                    finally:
                        torch.cuda.set_sync_debug_mode(0)
                return orig_model_fwd(*args, **kwargs)

            monkeypatch.setattr(runner, '_model_forward', _checked_model_fwd)
            with (
                step_ctx_manager(ctx_mgr),
                torch.cuda.stream(run_stream),
                ctx_mgr.context(ctx_g1),
                torch.inference_mode(),
            ):
                out_g1 = runner.capture(**kw_g1)
                lg_g1 = model.get_logits(out_g1['hidden_states'])
            torch.cuda.current_stream(device).wait_stream(run_stream)
            assert runner.meta.num_blocks == 256
            assert runner.meta.input_buffers['block_offsets'].shape == (4, 256)

            ctx_e1, kw_e1 = _make_batch_step(
                [10, 20], [1, 1], [1, 1], [1, 2], [[1, 2], [3, 4]],
                st_e, bc_e, device, is_decoding=True, num_gpu_blocks=16, model_config=model_cfg
            )
            with ctx_mgr.context(ctx_e1), torch.inference_mode():
                out_e1 = model.make_output_buffers(model(**kw_e1))
                lg_e1 = model.get_logits(out_e1['hidden_states'])
            torch.testing.assert_close(lg_g1, lg_e1, atol=2e-2, rtol=2e-2)

            # Step 2 (replay with updated tokens/positions/kv_seqlens) under strict zero-sync enforcement.
            ctx_g2, kw_g2 = _make_batch_step(
                [35, 45], [1, 1], [2, 2], [1, 2], [[1, 2], [3, 4]],
                st_g, bc_g, device, is_decoding=True, num_gpu_blocks=16, model_config=model_cfg
            )
            next_ids = torch.tensor([[60, 70]], dtype=torch.long, device=device)
            next_pos = torch.tensor([[2, 2]], dtype=torch.long, device=device)
            next_kv = torch.tensor([3, 3], dtype=torch.int32, device=device)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode('error')
            try:
                with (
                    step_ctx_manager(ctx_mgr),
                    torch.cuda.stream(run_stream),
                    ctx_mgr.context(ctx_g2),
                    torch.inference_mode(),
                ):
                    out_g2 = runner.forward(**kw_g2)
                    lg_g2 = model.get_logits(out_g2['hidden_states'])
                    # Also test direct CUDAGraph replay with in-place mutation of the runner's graph input buffers.
                    runner.meta.input_buffers['input_ids'][:, :2].copy_(next_ids)
                    runner.meta.input_buffers['position_ids'][:, :2].copy_(next_pos)
                    runner.meta.input_buffers['kv_seqlens'][:2].copy_(next_kv)
                    runner._graph.replay()
                    out_g3 = model.get_outputs_cudagraph(runner.meta.output_buffers, input_ids=kw_g2['input_ids'])
                    lg_g3 = model.get_logits(out_g3['hidden_states'])
                torch.cuda.current_stream(device).wait_stream(run_stream)
            finally:
                torch.cuda.set_sync_debug_mode(0)

            ctx_e2, kw_e2 = _make_batch_step(
                [35, 45], [1, 1], [2, 2], [1, 2], [[1, 2], [3, 4]],
                st_e, bc_e, device, is_decoding=True, num_gpu_blocks=16, model_config=model_cfg
            )
            ctx_e3, kw_e3 = _make_batch_step(
                [60, 70], [1, 1], [3, 3], [1, 2], [[1, 2], [3, 4]],
                st_e, bc_e, device, is_decoding=True, num_gpu_blocks=16, model_config=model_cfg
            )
            with torch.inference_mode():
                with ctx_mgr.context(ctx_e2):
                    out_e2 = model.make_output_buffers(model(**kw_e2))
                    lg_e2 = model.get_logits(out_e2['hidden_states'])
                with ctx_mgr.context(ctx_e3):
                    out_e3 = model.make_output_buffers(model(**kw_e3))
                    lg_e3 = model.get_logits(out_e3['hidden_states'])

            assert out_g2['hidden_states'].shape == (1, 2, 256)
            assert out_g3['hidden_states'].shape == (1, 2, 256)
            cos2 = F.cosine_similarity(lg_g2.reshape(-1, 256).float(), lg_e2.reshape(-1, 256).float(), dim=-1)
            cos3 = F.cosine_similarity(lg_g3.reshape(-1, 256).float(), lg_e3.reshape(-1, 256).float(), dim=-1)
            assert float(cos2.min()) > 0.9999, f'step2 cos={cos2.tolist()}'
            assert float(cos3.min()) > 0.9999, f'step3 cos={cos3.tolist()}'
            torch.testing.assert_close(lg_g2, lg_e2, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(lg_g3, lg_e3, atol=2e-2, rtol=2e-2)
            if enable_r3:
                assert out_g2['all_routed_experts'].shape == (2, 4, 2)
                assert out_g3['all_routed_experts'].shape == (2, 4, 2)
                assert torch.equal(out_g2['all_routed_experts'], out_e2['all_routed_experts'])
                assert torch.equal(out_g3['all_routed_experts'], out_e3['all_routed_experts'])
            else:
                assert 'all_routed_experts' not in out_g2

            # Verify padded state_ids=-1 rows did not overwrite slot 0 window KV or Engram history.
            assert torch.equal(st_g._data['v41_window_kv_fp8'][:, 0], sentinel_win)
            assert torch.equal(
                st_g._data['v41_engram_history'][0][0], torch.tensor([7, 8, 9], dtype=torch.int32, device=device)
            )
            del runner
            torch.cuda.synchronize()
        finally:
            _close_model_engram_tables(model)


def _clone_state_and_block_caches(state_view, block_caches):
    new_data = {}
    for k, v in state_view._data.items():
        if isinstance(v, dict):
            new_data[k] = {lid: t.clone() for lid, t in v.items()}
        else:
            new_data[k] = v.clone()
    new_bc = {k: t.clone() for k, t in block_caches.items()}
    return type(state_view)(new_data), new_bc


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
class TestDeepseekV41C12aDecoderReplay:
    _init_deterministic_tiny_model = TestDeepseekV41TinyForward._init_deterministic_tiny_model
    _allocate_caches = TestDeepseekV41TinyForward._allocate_caches
    _run_step = TestDeepseekV41TinyForward._run_step

    def test_decoder_replay_guards_and_plumbing(self, monkeypatch):
        """Verify all 11 C12a disable guards plus StepContext / BaseModelAgent
        return_logits plumbing."""
        import asyncio
        from types import SimpleNamespace

        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
        from lmdeploy.pytorch.config import CacheConfig
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
        from lmdeploy.pytorch.model_inputs import ModelInputs, StepContext
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod

        device = torch.device('cuda:0')
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[])
        model, ctx_mgr = self._init_deterministic_tiny_model(cfg, device, enable_return_routed_experts=False)
        st, bc = self._allocate_caches(model, cfg, device, num_blocks=8, num_slots=2)

        def _make_meta(q_len: int = 200, *, is_decoding: bool = False):
            toks = [i % 250 + 3 for i in range(q_len)]
            ctx, kw = _make_batch_step(
                toks, [q_len], [q_len], [0], [[1, 2, 3, 4]], st, bc, device, is_decoding=is_decoding, num_gpu_blocks=8
            )
            meta = V41AttentionMetadata.from_step_context(
                kw['attn_metadata'], ctx, window_size=128, slot=kw['state_ids']
            )
            return ctx, kw['state_ids'], meta

        ctx, sids, meta = _make_meta(200)
        # Stub build_replay so guard checks stay decoupled from kernel layout details.
        sentinel_meta = object()
        monkeypatch.setattr(V41AttentionMetadata, 'build_replay', classmethod(lambda cls, *a, **k: sentinel_meta))
        monkeypatch.setattr(envs, 'v41_decoder_replay', False)
        monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)

        # 1. Default env flag off.
        assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None
        monkeypatch.setattr(envs, 'v41_decoder_replay', True)
        # Baseline enabled succeeds.
        plan = model._build_decoder_replay_plan(ctx, meta, sids, 1)
        assert plan is not None and plan[0] == 2 and plan[1].numel() == 128 and plan[2] is sentinel_meta

        # 2. Decoding and stream capture.
        ctx_d, sids_d, meta_d = _make_meta(1, is_decoding=True)
        assert model._build_decoder_replay_plan(ctx_d, meta_d, sids_d, 1) is None
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
            assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None

        # 3 & 4. Routed experts / deterministic.
        for attr in ('enable_return_routed_experts', 'enable_deterministic'):
            setattr(model, attr, True)
            assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None
            setattr(model, attr, False)

        # 5, 6, 7. require_all_logits, has_logits_indices, dp_meta (global decode vs DP prefill), microbatch.
        for attr, val in (
            ('require_all_logits', True),
            ('has_logits_indices', True),
            ('dp_meta', SimpleNamespace(dp_is_decoding=True)),
            ('enable_microbatch', True),
        ):
            prev = getattr(ctx, attr)
            setattr(ctx, attr, val)
            assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None
            setattr(ctx, attr, prev)

        # Phase 2: non-decoding dp_meta enables DP-aware replay and populates dp_updates.
        prev_dp = ctx.dp_meta
        ctx.dp_meta = SimpleNamespace(
            dp_is_decoding=False,
            tp_sizes=[200],
            moe_tp_sizes=[200],
            dp_token_counts=(200,),
        )
        dp_plan = model._build_decoder_replay_plan(ctx, meta, sids, 1)
        assert dp_plan is not None and dp_plan.cut == 2 and dp_plan.rows is not None and dp_plan.rows.numel() == 128
        assert dp_plan.dp_updates is not None and dp_plan.dp_updates.dp_token_counts == (128,)
        assert dp_plan.dp_updates.replay_max_tokens == 128
        ctx.dp_meta = prev_dp

        # 8. DCP > 1.
        with monkeypatch.context() as mp:
            mp.setattr(v41_model_mod, 'get_dcp_world_rank', lambda: (2, 0))
            assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None

        # 9. Static arch: n_layers <= cut + 1, non-r=1 >= cut, Engram >= cut.
        model._decoder_replay_cut = 3
        assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None
        model._decoder_replay_cut = 2
        model.layers[3].attn.compress_ratio = 2
        assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None
        model.layers[3].attn.compress_ratio = 1
        model.engram_layout = SimpleNamespace(layer_ids=(1, 3))
        assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None
        model.engram_layout = None

        # 10. max_q_seqlen <= window_size (zero-sync: must not call .tolist()) and total_dropped < min_dropped.
        ctx_s, sids_s, meta_s = _make_meta(128)
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, 'tolist', lambda _self: (_ for _ in ()).throw(AssertionError('host sync!')))
            assert model._build_decoder_replay_plan(ctx_s, meta_s, sids_s, 1) is None
        ctx_191, sids_191, meta_191 = _make_meta(191)  # dropped = 63 < 64
        assert model._build_decoder_replay_plan(ctx_191, meta_191, sids_191, 1) is None
        ctx_192, sids_192, meta_192 = _make_meta(192)  # dropped = 64 == 64
        assert model._build_decoder_replay_plan(ctx_192, meta_192, sids_192, 1) is not None

        # 11. target_aux_hidden_state_layers: early layers (< cut) or unknown aux disable replay,
        # while late layers (all >= cut, e.g. [37, 38, 39] >= 20) allow replay!
        model.target_aux_hidden_state_layers = ()
        model._has_target_aux_hidden_states = True
        assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None
        model._has_target_aux_hidden_states = False
        model.target_aux_hidden_state_layers = (1, 3)  # layer 1 < cut=2 -> disabled
        assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is None
        model.target_aux_hidden_state_layers = (2, 3)  # all >= cut=2 -> allowed!
        assert model._build_decoder_replay_plan(ctx, meta, sids, 1) is not None
        model.target_aux_hidden_state_layers = ()

        # StepContext.new / build_context plumbing for require_all_logits and has_logits_indices.
        from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder
        from lmdeploy.pytorch.model_inputs import step_ctx_manager

        mcfg = DeepseekV41ModelConfigBuilder.build(cfg, tp=1)
        ccfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=2, num_gpu_blocks=8, window_size=-1)
        ccfg.kernel_block_size = 64
        mi = ModelInputs(
            input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long, device=device),
            seq_length=torch.tensor([3], dtype=torch.long, device=device),
            history_lengths=torch.tensor([0], dtype=torch.long, device=device),
            block_offsets=torch.tensor([[1]], dtype=torch.long, device=device),
            is_decoding=False,
            num_ignored_history=torch.tensor([0], dtype=torch.long, device=device),
            max_q_seqlen=3,
            max_kv_seqlen=3,
            sum_kv_seqlen=3,
            logits_indices=None,
        )
        with step_ctx_manager(ctx_mgr):
            sc0 = StepContext.new(mi, mcfg, ccfg, kv_caches=[])
            assert sc0.require_all_logits is False and sc0.has_logits_indices is False
            mi_lp = mi.clone(logits_indices=torch.tensor([0, 1], dtype=torch.long, device=device))
            sc1 = ctx_mgr.build_context(mi_lp, mcfg, ccfg, kv_caches=[], require_all_logits=True)
            assert sc1.require_all_logits is True and sc1.has_logits_indices is True

        # BaseModelAgent._async_model_forward plumbing (return_logits and memdecode_agent).
        seen_flags: list[bool] = []
        fake_agent = object.__new__(BaseModelAgent)
        fake_agent.memdecode_agent = None
        fake_agent._postprocess_forward_output = lambda ret, _inp: ret
        fake_agent.spec_agent = SimpleNamespace(update_main_model_outputs=lambda ret, _inp: (ret['hidden_states'], ret))
        fake_agent.get_logits = lambda h: h

        async def _fake_async_forward(_inputs, cache_inputs=None, *, require_all_logits=False):
            seen_flags.append(require_all_logits)
            return {'hidden_states': torch.zeros(1, 3, 4, device=device)}

        async def _fake_fuse(**kwargs):
            return kwargs['base_output']

        fake_agent.async_forward = _fake_async_forward
        asyncio.run(fake_agent._async_model_forward(mi, return_logits=False))
        asyncio.run(fake_agent._async_model_forward(mi, return_logits=True))
        fake_agent.memdecode_agent = SimpleNamespace(fuse_with_base=_fake_fuse)
        asyncio.run(fake_agent._async_model_forward(mi, return_logits=False))
        assert seen_flags == [False, True, True]

    @pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
    def test_decoder_replay_ragged_kv_parity_and_poisoned_window(self, tmp_path, monkeypatch):
        """Verify ragged batch (q=200 trimmed + q=50 untrimmed), poisoned
        window skip, and exact KV/index writes."""
        from lmdeploy.pytorch import envs

        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        device = torch.device('cuda:0')
        ckpt_dir = tmp_path / 'ckpt_rep'
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)

        model, ctx_mgr = self._init_deterministic_tiny_model(
            cfg, device, enable_return_routed_experts=False, weight_std=0.02, expert_scale_exp=118
        )
        try:
            _load_model_engram_tables(model, ckpt_dir, tmp_path / 'shm_rep', device)
            st_ref, bc_ref = self._allocate_caches(model, cfg, device, num_blocks=16, num_slots=4)

            # Seed history for both sequences (seq 0: 40 tokens, seq 1: 20 tokens).
            monkeypatch.setattr(envs, 'v41_decoder_replay', False)
            seed_toks = [i % 200 + 5 for i in range(60)]
            ctx_seed, kw_seed = _make_batch_step(
                seed_toks, [40, 20], [40, 20], [1, 2], [[1, 2, 3, 4], [5, 6, 0, 0]],
                st_ref, bc_ref, device, is_decoding=False, num_gpu_blocks=16
            )
            with ctx_mgr.context(ctx_seed), torch.inference_mode():
                _ = model(**kw_seed)

            st_rep, bc_rep = _clone_state_and_block_caches(st_ref, bc_ref)
            # Poison seq 0's (slot 1) window_state_fp8 on L2 & L3 (at/after cut=2) with NaN.
            nan_fp8 = torch.full_like(st_rep._data['v41_window_kv_fp8'][2, 1], float('nan'))
            st_rep._data['v41_window_kv_fp8'][2, 1].copy_(nan_fp8)
            st_rep._data['v41_window_kv_fp8'][3, 1].copy_(nan_fp8)

            # Ragged chunk: seq 0 q=200 (start=40, kv=240 -> keep 128), seq 1 q=50 (start=20, kv=70 -> keep 50).
            toks = [(i * 7) % 240 + 3 for i in range(250)]
            ctx_r, kw_r = _make_batch_step(
                toks, [200, 50], [240, 70], [1, 2], [[1, 2, 3, 4], [5, 6, 0, 0]],
                st_ref, bc_ref, device, is_decoding=False, num_gpu_blocks=16
            )
            with ctx_mgr.context(ctx_r), torch.inference_mode():
                h_ref = model(**kw_r)

            recorded: dict[str, list] = {'fwd_kv': [], 'l2_fwd': [], 'l3_fwd': []}
            orig_fwd_kv = model.layers[2].attn.forward_kv
            orig_l2_fwd = model.layers[2].attn.forward
            orig_l3_fwd = model.layers[3].attn.forward

            def _spy_fwd_kv(x, *a, **k):
                recorded['fwd_kv'].append(x.shape[1])
                return orig_fwd_kv(x, *a, **k)

            def _spy_l2_fwd(x, *a, **k):
                recorded['l2_fwd'].append((x.shape[1], k.get('skip_kv_write', False)))
                return orig_l2_fwd(x, *a, **k)

            def _spy_l3_fwd(x, *a, **k):
                recorded['l3_fwd'].append(x.shape[1])
                return orig_l3_fwd(x, *a, **k)

            monkeypatch.setattr(model.layers[2].attn, 'forward_kv', _spy_fwd_kv)
            monkeypatch.setattr(model.layers[2].attn, 'forward', _spy_l2_fwd)
            monkeypatch.setattr(model.layers[3].attn, 'forward', _spy_l3_fwd)
            monkeypatch.setattr(envs, 'v41_decoder_replay', True)
            monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)

            ctx_p, kw_p = _make_batch_step(
                toks, [200, 50], [240, 70], [1, 2], [[1, 2, 3, 4], [5, 6, 0, 0]],
                st_rep, bc_rep, device, is_decoding=False, num_gpu_blocks=16
            )
            with ctx_mgr.context(ctx_p), torch.inference_mode():
                h_rep = model(**kw_p)

            assert recorded['fwd_kv'] == [250]
            assert recorded['l2_fwd'] == [(178, True)]
            assert recorded['l3_fwd'] == [178]
            assert h_rep.shape == (1, 250, 256)
            assert (h_rep[:, :72] == 0).all()
            assert torch.isfinite(h_rep[:, 72:]).all()

            # L1 (r=2) and L2 (r=1) compressed KV + index K caches (including dropped rows) match bitwise!
            for cache_name in ('v41_compressed_kv_r2_fp8', 'v41_index_kv_r2',
                               'v41_compressed_kv_r1_fp8', 'v41_index_kv_r1'):
                assert torch.equal(bc_rep[cache_name].view(torch.uint8), bc_ref[cache_name].view(torch.uint8)), (
                    f'Cache mismatch in {cache_name}'
                )

            # Untrimmed seq 1 in the same ragged batch matches full prefill tightly.
            cos_s1 = F.cosine_similarity(h_rep[0, 200:].float(), h_ref[0, 200:].float(), dim=-1)
            assert float(cos_s1.min()) > 0.9999, f'Untrimmed seq1 cos={float(cos_s1.min())}'
            torch.testing.assert_close(h_rep[0, 200:], h_ref[0, 200:], atol=1e-2, rtol=1e-2)
            assert torch.equal(
                st_rep._data['v41_window_kv_fp8'][2:, 2].view(torch.uint8),
                st_ref._data['v41_window_kv_fp8'][2:, 2].view(torch.uint8),
            )

            # Subsequent 1-token decode step skips replay and produces finite outputs (seq 1 matches ref).
            monkeypatch.setattr(model.layers[2].attn, 'forward_kv', orig_fwd_kv)
            monkeypatch.setattr(model.layers[2].attn, 'forward', orig_l2_fwd)
            monkeypatch.setattr(model.layers[3].attn, 'forward', orig_l3_fwd)
            ctx_dr, kw_dr = _make_batch_step(
                [99, 101], [1, 1], [241, 71], [1, 2], [[1, 2, 3, 4], [5, 6, 0, 0]],
                st_ref, bc_ref, device, is_decoding=True, num_gpu_blocks=16
            )
            ctx_dp, kw_dp = _make_batch_step(
                [99, 101], [1, 1], [241, 71], [1, 2], [[1, 2, 3, 4], [5, 6, 0, 0]],
                st_rep, bc_rep, device, is_decoding=True, num_gpu_blocks=16
            )
            with torch.inference_mode():
                with ctx_mgr.context(ctx_dr):
                    hd_ref = model(**kw_dr)
                with ctx_mgr.context(ctx_dp):
                    hd_rep = model(**kw_dp)
            assert torch.isfinite(hd_rep).all()
            torch.testing.assert_close(hd_rep[0, 1], hd_ref[0, 1], atol=1e-2, rtol=1e-2)
        finally:
            _close_model_engram_tables(model)

    @pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
    def test_decoder_replay_multi_chunk_and_dim5120_mhc(self, monkeypatch):
        """Verify multi-chunk prefill (200+200+16) KV parity and dim=5120 fused
        mHC activation on trimmed L2..L3."""
        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_shifted_5120 as mhc

        device = torch.device('cuda:0')
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[])
        model, ctx_mgr = self._init_deterministic_tiny_model(
            cfg, device, enable_return_routed_experts=False, weight_std=0.02, expert_scale_exp=118
        )
        st_ref, bc_ref = self._allocate_caches(model, cfg, device, num_blocks=12, num_slots=2)
        st_rep, bc_rep = self._allocate_caches(model, cfg, device, num_blocks=12, num_slots=2)
        all_toks = [(i * 13) % 240 + 3 for i in range(416)]
        blocks = list(range(1, 9))
        for flag, (st, bc) in ((False, (st_ref, bc_ref)), (True, (st_rep, bc_rep))):
            monkeypatch.setattr(envs, 'v41_decoder_replay', flag)
            pos = 0
            for q_len in (200, 200, 16):
                h, _ = self._run_step(
                    model, ctx_mgr, st, bc, all_toks[pos:pos + q_len], pos, 0, blocks, is_decoding=False
                )
                assert torch.isfinite(h).all()
                pos += q_len
        for cache_name in ('v41_compressed_kv_r2_fp8', 'v41_index_kv_r2',
                           'v41_compressed_kv_r1_fp8', 'v41_index_kv_r1'):
            assert torch.equal(bc_rep[cache_name].view(torch.uint8), bc_ref[cache_name].view(torch.uint8))

        if torch.cuda.get_device_capability()[0] < 9:
            return
        cfg_5120 = _make_engram_v41_config(hidden_size=5120, hc_sinkhorn_iters=20, engram_layer_ids=[])
        m5120, cm5120 = self._init_deterministic_tiny_model(
            cfg_5120, device, enable_return_routed_experts=False, weight_std=0.01, expert_scale_exp=116
        )
        st5, bc5 = self._allocate_caches(m5120, cfg_5120, device, num_blocks=8, num_slots=2)
        orig_fused = mhc.hc_post_expand_rms_norm
        fused_tokens: list[int] = []

        def _spy_fused(out, *a, **k):
            if k.get('return_inv_rms'):
                fused_tokens.append(out.shape[1])
            return orig_fused(out, *a, **k)

        monkeypatch.setattr(mhc, 'hc_post_expand_rms_norm', _spy_fused)
        monkeypatch.setattr(envs, 'v41_decoder_replay', True)
        h5, _ = self._run_step(m5120, cm5120, st5, bc5, all_toks[:200], 0, 0, [1, 2, 3, 4], is_decoding=False)
        assert (h5[:, :72] == 0).all()
        assert torch.isfinite(h5[:, 72:]).all()
        # Three shifted boundaries run at the trimmed replay size with cached inverse RMS.
        assert [n for n in fused_tokens if n == 128] == [128, 128, 128]


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
class TestDeepseekV41C8dPerf:
    _init_deterministic_tiny_model = TestDeepseekV41TinyForward._init_deterministic_tiny_model
    _allocate_caches = TestDeepseekV41TinyForward._allocate_caches
    _run_step = TestDeepseekV41TinyForward._run_step

    @staticmethod
    def _make_fake_dist_ctx(*, dp: int, ep: int, attn_tp: int, moe_tp: int, rank: int = 0):
        from types import SimpleNamespace

        from lmdeploy.pytorch.config import TPMode
        from lmdeploy.pytorch.distributed import DistContext, DistGroup

        attn_ar_calls: list[torch.Tensor] = []

        class _SpyDistGroup(DistGroup):

            def all_reduce_(self, tensor, op=None):
                attn_ar_calls.append(tensor.detach().clone())
                return tensor

        class _FakeDistConfig:
            enable_eplb = False

            def __init__(self):
                self.dp = dp
                self.ep = ep
                self.tp = attn_tp * dp
                self.attn_tp = attn_tp
                self.mlp_tp = 1
                self.moe_tp = moe_tp
                self.dcp = 1

            def get_tp_by_layer(self, layer_type: str | None = None):
                if layer_type == 'moe':
                    return self.moe_tp, TPMode.DEFAULT
                if layer_type == 'mlp':
                    return self.mlp_tp, TPMode.DEFAULT
                return self.attn_tp, TPMode.DEFAULT

        dist_cfg = _FakeDistConfig()
        shared_pg = object() if (attn_tp > 1 and moe_tp == attn_tp) else None
        attn_grp = _SpyDistGroup(rank=rank % attn_tp, gpu_group=(shared_pg or (object() if attn_tp > 1 else None)))
        if moe_tp == attn_tp:
            moe_grp = attn_grp
        else:
            moe_grp = DistGroup(rank=rank % moe_tp, gpu_group=(object() if moe_tp > 1 else None))
        ctx = DistContext(
            rank=rank,
            dp_rank=rank // max(1, attn_tp),
            ep_rank=rank % ep,
            tp_group=attn_grp,
            attn_tp_group=attn_grp,
            mlp_tp_group=DistGroup(rank=0),
            moe_tp_group=moe_grp,
            dcp_group=DistGroup(rank=0),
            ep_gpu_group=(object() if ep > 1 else None),
            dist_config=dist_cfg,
        )
        return SimpleNamespace(ctx=ctx, attn_ar_calls=attn_ar_calls, attn_grp=attn_grp)

    @pytest.mark.parametrize('quantized', [False, True])
    def test_v41_shared_expert_tp_sharding_bf16_and_fp8(self, quantized: bool):
        """Verify V41SharedExpert shards along attn_tp (not moe_tp) for TP=1,
        4, 8 and matches unsharded sum."""
        if quantized and not HAS_CUDA_FP8:
            pytest.skip('CUDA SM89+ required for FP8 block-32 kernels')
        from lmdeploy.pytorch.distributed import get_dist_manager
        from lmdeploy.pytorch.models.deepseek_v41.model import V41SharedExpert
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

        torch.manual_seed(17)
        device = torch.device('cuda:0')
        dim, inter_dim = 128, 256
        cfg = _make_tiny_v41_config(num_layers=1, quantized=quantized)
        bm_ctx = _build_ctx_for_config(cfg)

        if quantized:
            w1 = (torch.randn(inter_dim, dim) * 0.5).to(torch.float8_e4m3fn)
            w3 = (torch.randn(inter_dim, dim) * 0.5).to(torch.float8_e4m3fn)
            w2 = (torch.randn(dim, inter_dim) * 0.5).to(torch.float8_e4m3fn)
            s1 = torch.randint(118, 126, (inter_dim // 32, dim // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
            s3 = torch.randint(118, 126, (inter_dim // 32, dim // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
            s2 = torch.randint(118, 126, (dim // 32, inter_dim // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
        else:
            w1 = (torch.randn(inter_dim, dim) * 0.05).bfloat16()
            w3 = (torch.randn(inter_dim, dim) * 0.05).bfloat16()
            w2 = (torch.randn(dim, inter_dim) * 0.05).bfloat16()
            s1 = s2 = s3 = None

        def _load(mod: V41SharedExpert):
            load_weight(mod.w13.weight, w1, shard_id=0)
            load_weight(mod.w13.weight, w3, shard_id=1)
            load_weight(mod.w2.weight, w2)
            if quantized:
                load_weight(mod.w13.weight_scale_inv, s1, shard_id=0)
                load_weight(mod.w13.weight_scale_inv, s3, shard_id=1)
                load_weight(mod.w2.weight_scale_inv, s2)
                mod.w13.update_weights()
                mod.w2.update_weights()

        x = torch.randn(16, dim, device=device, dtype=torch.bfloat16)
        with build_model_context(bm_ctx):
            ref_dist = self._make_fake_dist_ctx(dp=1, ep=1, attn_tp=1, moe_tp=1, rank=0)
            with get_dist_manager().context(ref_dist.ctx):
                ref_mod = V41SharedExpert(cfg, 0, dim, inter_dim, swiglu_limit=10.0, all_reduce=False,
                                          dtype=torch.bfloat16, device=device)
                assert not ref_mod.is_tp
                _load(ref_mod)
                with torch.inference_mode():
                    ref_out = ref_mod(x).float()

            for tp in (4, 8):
                acc = torch.zeros_like(ref_out)
                for rank in range(tp):
                    # moe_tp=1, mlp_tp=1 (TP=EP mode): confirms sharding follows attn_tp.
                    fake = self._make_fake_dist_ctx(dp=1, ep=tp, attn_tp=tp, moe_tp=1, rank=rank)
                    with get_dist_manager().context(fake.ctx):
                        mod = V41SharedExpert(cfg, 0, dim, inter_dim, swiglu_limit=10.0, all_reduce=False,
                                              dtype=torch.bfloat16, device=device)
                        assert mod.is_tp
                        assert not mod.w2.all_reduce
                        assert tuple(mod.w13.weight.shape) == (2 * inter_dim // tp, dim)
                        assert tuple(mod.w2.weight.shape) == (dim, inter_dim // tp)
                        _load(mod)
                        with torch.inference_mode():
                            acc = acc + mod(x).float()
                torch.testing.assert_close(acc, ref_out, atol=2e-2, rtol=2e-2)

            if quantized:
                bad_dist = self._make_fake_dist_ctx(dp=1, ep=4, attn_tp=4, moe_tp=1, rank=0)
                with get_dist_manager().context(bad_dist.ctx):
                    with pytest.raises(ValueError, match='block_size'):
                        V41SharedExpert(cfg, 0, dim, 96, swiglu_limit=10.0, all_reduce=False,
                                        dtype=torch.bfloat16, device=device)

    def test_v41_moe_fused_shared_all_reduce_matrix(self, monkeypatch):
        """Verify exact shared_experts TP/all_reduce and single fused AR across
        all parallel layouts."""
        from lmdeploy.pytorch.backends import get_backend
        from lmdeploy.pytorch.distributed import get_dist_manager
        from lmdeploy.pytorch.models.deepseek_v41.model import V41Args, V41MoE
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4

        device = torch.device('cuda:0')
        cfg = _make_tiny_v41_config(num_layers=1, quantized=False)
        cfg.text_config.moe_intermediate_size = 256
        cfg.moe_intermediate_size = 256
        args = V41Args.from_config(cfg)
        bm_ctx = _build_ctx_for_config(cfg)
        backend = get_backend()
        orig_build_op = backend.build_op
        # Route FusedMoEV4FP4 through backend.build_op so _fake_build_op injects _FakeMoEImpl.
        monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'flashinfer')

        cases = (
            # (dp, ep, attn_tp, moe_tp, req_ep_ar, exp_is_tp, exp_fuse, exp_shared_ar, exp_attn_ar, exp_moe_red)
            (1, 4, 4, 1, True, True, True, False, 1, 0),   # TP4+EP4 FlashInfer
            (1, 8, 8, 1, True, True, True, False, 1, 0),   # TP8+EP8 FlashInfer
            (1, 4, 4, 1, False, True, False, True, 0, 0),  # TP4+EP4 Triton/DeepEP
            (1, 1, 4, 4, False, True, True, False, 1, 0),  # TP4+EP1 (P3-3: uses attn_tp_group.all_reduce_)
            (4, 4, 1, 1, False, False, False, False, 0, 0),  # DP4+EP4
            (4, 8, 2, 1, False, True, False, True, 0, 0),  # TP2+DP4+EP8
            (1, 1, 1, 1, False, False, False, False, 0, 0),  # TP1
        )
        for dp, ep, attn_tp, moe_tp, req_ep_ar, exp_is_tp, exp_fuse, exp_shared_ar, exp_attn_ar, exp_moe_red in cases:
            fake = self._make_fake_dist_ctx(dp=dp, ep=ep, attn_tp=attn_tp, moe_tp=moe_tp, rank=0)
            moe_red_calls: list[torch.Tensor] = []
            shared_ar_calls: list[int] = []

            class _FakeMoEImpl:
                requires_ep_all_reduce = req_ep_ar

                def forward(self, h, tw, ti, guw, gus, dw, ds):
                    return torch.full_like(h, 2.0)

            def _fake_build_op(spec, *a, _impl=_FakeMoEImpl(), **k):
                if type(spec).__name__ == 'FusedMoEV4FP4BuildSpec':
                    return _impl
                return orig_build_op(spec, *a, **k)

            monkeypatch.setattr(backend, 'build_op', _fake_build_op)
            monkeypatch.setattr(
                nn_v4,
                'moe_reduce',
                lambda ret, rank, tp_mode, group, _c=moe_red_calls, _mtp=moe_tp: (
                    _c.append(ret.detach().clone()) if _mtp > 1 else None,
                    ret,
                )[1],
            )
            with build_model_context(bm_ctx), get_dist_manager().context(fake.ctx):
                moe = V41MoE(cfg, 0, args, dtype=torch.bfloat16, device=device)
                assert moe.shared_experts.is_tp is exp_is_tp
                assert moe._fuse_shared_ar is exp_fuse
                assert moe.shared_experts.w2.all_reduce is exp_shared_ar
                if exp_is_tp:
                    assert moe.shared_experts.w2.weight.shape == (args.dim, 256 // attn_tp)
                else:
                    assert moe.shared_experts.w2.weight.shape == (args.dim, 256)

                orig_w2_fwd = moe.shared_experts.w2.impl.forward

                def _spy_w2(x_in, w, b, all_reduce, group=None, _orig=orig_w2_fwd, _c=shared_ar_calls):
                    if all_reduce:
                        _c.append(1)
                    return torch.full((x_in.size(0), args.dim), 3.0, device=x_in.device, dtype=x_in.dtype)

                monkeypatch.setattr(moe.shared_experts.w2.impl, 'forward', _spy_w2)
                x = torch.randn(1, 4, args.dim, device=device, dtype=torch.bfloat16)
                with torch.inference_mode():
                    moe.gate.weight.zero_()
                    moe.gate.bias.zero_()
                    out = moe(x)
                assert (out == 5.0).all()
                assert len(shared_ar_calls) == (1 if exp_shared_ar else 0)
                assert len(fake.attn_ar_calls) == exp_attn_ar
                assert len(moe_red_calls) == exp_moe_red
                if exp_attn_ar:
                    assert (fake.attn_ar_calls[0] == 5.0).all()
                if exp_moe_red:
                    assert (moe_red_calls[0] == 5.0).all()

    def test_v41_gate_router_gemm_and_fused_router_parity(self, monkeypatch):
        """Verify V41Gate RouterGemm + v41_fused_router parity, VL bias,
        ids_dtype, and direct R3 write."""
        from lmdeploy.pytorch.kernels.cuda import v41_router
        from lmdeploy.pytorch.models.deepseek_v41.model import V41Args, V41Gate
        from lmdeploy.pytorch.models.patch import build_model_context

        torch.manual_seed(23)
        device = torch.device('cuda:0')
        fused_calls = {'n': 0}
        fused_gate_calls = {'n': 0}
        orig_fused = v41_router.v41_fused_router
        orig_try_gate = getattr(v41_router, 'try_v41_fused_gate_router', None)

        def _spy_fused(*a, **k):
            fused_calls['n'] += 1
            return orig_fused(*a, **k)

        def _spy_try_gate(*a, **k):
            res = orig_try_gate(*a, **k)
            if res is not None:
                fused_gate_calls['n'] += 1
            return res

        monkeypatch.setattr(v41_router, 'v41_fused_router', _spy_fused)
        if orig_try_gate is not None:
            monkeypatch.setattr(v41_router, 'try_v41_fused_gate_router', _spy_try_gate)

        for num_experts, topk, dim in ((384, 6, 5120), (128, 3, 256)):
            cfg = _make_tiny_v41_config(num_layers=1)
            cfg.text_config.n_routed_experts = num_experts
            cfg.n_routed_experts = num_experts
            cfg.text_config.num_experts_per_tok = topk
            cfg.num_experts_per_tok = topk
            cfg.text_config.hidden_size = dim
            cfg.hidden_size = dim
            args = V41Args.from_config(cfg)
            with build_model_context(_build_ctx_for_config(cfg, enable_deterministic=False)):
                gate = V41Gate(args, dtype=torch.bfloat16, device=device)
            with torch.no_grad():
                gate.weight.copy_((torch.randn(num_experts, dim, device=device) * (dim**-0.5)).bfloat16())
                gate.bias.copy_(torch.randn(num_experts, device=device) * 0.2)
                gate.bias_vl.copy_(torch.randn(num_experts, device=device) * 0.2)
            assert gate._weight_hi is None and gate._weight_lo is None

            for t in (0, 1, 32, 256):
                x = torch.randn(t, dim, device=device, dtype=torch.bfloat16)
                img_mask = (torch.arange(t, device=device) % 3 == 1) if t > 0 else torch.empty(0, dtype=torch.bool,
                                                                                              device=device)
                re_buf = torch.full((t, 12, topk), torch.iinfo(torch.uint16).max, dtype=torch.uint16, device=device)
                fused_calls['n'] = 0
                fused_gate_calls['n'] = 0
                ids_dt = torch.int32 if t == 32 else torch.int64
                gate.enable_deterministic = False
                w, idx = gate(x, image_mask=img_mask, out_routed_experts=re_buf, layer_id=7, ids_dtype=ids_dt)
                assert fused_calls['n'] + fused_gate_calls['n'] == 1
                assert w.dtype == torch.float32 and idx.dtype == ids_dt
                assert w.shape == (t, topk) and idx.shape == (t, topk)

                gate.enable_deterministic = True
                ref_w, ref_idx = gate(x, image_mask=img_mask)
                assert fused_calls['n'] + fused_gate_calls['n'] == 1
                assert ref_idx.dtype == torch.int64
                if t > 0:
                    assert torch.equal(idx.to(torch.int64), ref_idx)
                    assert torch.equal(re_buf[:, 7, :], ref_idx.to(torch.uint16))
                    assert (re_buf[:, 6, :] == torch.iinfo(torch.uint16).max).all()
                    torch.testing.assert_close(w, ref_w, atol=2e-5, rtol=2e-5)

        # FP32 gate.weight path populates BF16x2 split on update_weights().
        cfg_f32 = _make_tiny_v41_config(num_layers=1)
        args_f32 = V41Args.from_config(cfg_f32)
        with build_model_context(_build_ctx_for_config(cfg_f32, enable_deterministic=False)):
            gate_f32 = V41Gate(args_f32, dtype=torch.float32, device=device)
        with torch.no_grad():
            gate_f32.weight.copy_(torch.randn_like(gate_f32.weight) * 0.1)
            gate_f32.bias.copy_(torch.randn_like(gate_f32.bias) * 0.1)
            gate_f32.bias_vl.zero_()
        gate_f32.update_weights()
        if gate_f32._can_use_router_gemm:
            assert gate_f32._weight_hi is not None and gate_f32._weight_lo is not None
        x_f32 = torch.randn(16, args_f32.dim, device=device, dtype=torch.bfloat16)
        w_fast, i_fast = gate_f32(x_f32)
        gate_f32.enable_deterministic = True
        w_det, i_det = gate_f32(x_f32)
        assert torch.equal(i_fast, i_det)
        torch.testing.assert_close(w_fast, w_det, atol=1e-4, rtol=1e-4)

    def test_v41_compressor_r2_router_gemm_bf16x2_parity(self):
        """Verify ratio-2 V41Compressor BF16x2 RouterGemm matches exact FP32
        for exact-BF16 and general FP32."""
        from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
        from lmdeploy.pytorch.consts import V41_COMPRESS_STATE_R2_CACHE_NAME
        from lmdeploy.pytorch.models.deepseek_v4 import V4Caches
        from lmdeploy.pytorch.models.deepseek_v41.model import V41Args, V41Compressor
        from lmdeploy.pytorch.models.patch import build_model_context

        torch.manual_seed(31)
        device = torch.device('cuda:0')
        cfg = _make_tiny_v41_config(num_layers=2)
        args = V41Args.from_config(cfg)
        with build_model_context(_build_ctx_for_config(cfg, enable_deterministic=False)):
            comp = V41Compressor(args, layer_id=1, compress_ratio=2, dtype=torch.bfloat16, device=device)
        assert comp.wkv.weight.dtype == torch.float32
        assert comp.wgate is not None and comp.wgate.weight.dtype == torch.float32

        x = torch.randn(1, 16, args.dim, device=device, dtype=torch.bfloat16)
        slot = torch.tensor([0], dtype=torch.long, device=device)
        meta = V41AttentionMetadata(
            cu_q_seqlens=torch.tensor([0, 16], dtype=torch.int32, device=device),
            q_seqlens=torch.tensor([16], dtype=torch.int32, device=device),
            kv_seqlens=torch.tensor([16], dtype=torch.int32, device=device),
            start_pos=torch.tensor([0], dtype=torch.int32, device=device),
            block_offsets=torch.tensor([[1]], dtype=torch.int32, device=device),
            block_size=64,
            max_q_seqlen=16,
            is_decoding=False,
        )
        for exact_bf16 in (True, False):
            with torch.no_grad():
                wkv = torch.randn_like(comp.wkv.weight) * 0.05
                wg = torch.randn_like(comp.wgate.weight) * 0.05
                if exact_bf16:
                    wkv = wkv.bfloat16().float()
                    wg = wg.bfloat16().float()
                comp.wkv.weight.copy_(wkv)
                comp.wgate.weight.copy_(wg)
                comp.norm.weight.fill_(1.0)
            comp.enable_deterministic = False
            comp.update_weights()
            if comp._can_use_router_gemm:
                assert comp._wkv_hi is not None and comp._wgate_hi is not None
                assert (comp._wkv_lo is None) is exact_bf16
                assert (comp._wgate_lo is None) is exact_bf16

            st_f = {V41_COMPRESS_STATE_R2_CACHE_NAME: {1: torch.zeros(2, 2, 2, args.head_dim, device=device)}}
            st_r = {V41_COMPRESS_STATE_R2_CACHE_NAME: {1: torch.zeros(2, 2, 2, args.head_dim, device=device)}}
            with torch.inference_mode():
                out_f = comp(x, slot, V4Caches(named_state_caches=st_f, block_caches={}), meta)
                comp.enable_deterministic = True
                out_r = comp(x, slot, V4Caches(named_state_caches=st_r, block_caches={}), meta)
            torch.testing.assert_close(out_f.float(), out_r.float(), atol=2e-2, rtol=2e-2)

    def test_hc_mixes_prefill_parity_and_refresh(self, tmp_path, monkeypatch):
        """Verify hc_mixes_prefill runs on all 7 M=256 boundaries (incl.

        L1 post-Engram) and refreshes on update.
        """
        if torch.cuda.get_device_capability()[0] < 9:
            pytest.skip('SM90+ required for dim=5120 shifted mHC prefill test')

        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_shifted_5120 as mhc

        # Explicitly disable decoder replay so all 4 layers execute full-length hc_mixes_prefill at M=256.
        monkeypatch.setattr(envs, 'v41_decoder_replay', False)
        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        monkeypatch.setenv('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', '1')
        device = torch.device('cuda:0')
        ckpt_dir = tmp_path / 'ckpt'
        cfg = _make_engram_v41_config(hidden_size=5120, hc_sinkhorn_iters=20, engram_layer_ids=[1])
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)

        model, ctx_mgr = self._init_deterministic_tiny_model(
            cfg, device, enable_return_routed_experts=False, enable_deterministic=False,
            weight_std=0.01, expert_scale_exp=116,
        )
        try:
            model.load_external_weights(str(ckpt_dir), device=device)
            assert model.layers[0]._hc_attn_fn_hi is not None
            assert model.layers[1]._hc_ffn_fn_lo is not None
            for layer in model.layers:
                for kind in ('attn', 'ffn'):
                    packed = getattr(layer, f'_hc_{kind}_fn_hilo')
                    hi, lo = packed.chunk(2)
                    assert packed.shape == (48, 20480) and packed.is_contiguous()
                    assert hi.data_ptr() == getattr(layer, f'_hc_{kind}_fn_hi').data_ptr()
                    assert lo.data_ptr() == getattr(layer, f'_hc_{kind}_fn_lo').data_ptr()
            counts = {'prefill': 0, 'decode_fused': 0}
            orig_prefill = mhc.hc_mixes_prefill
            orig_fused = mhc.shifted_mhc_post_proj_norm

            def _spy_prefill(*a, **k):
                counts['prefill'] += 1
                return orig_prefill(*a, **k)

            def _spy_fused(*a, **k):
                counts['decode_fused'] += 1
                return orig_fused(*a, **k)

            monkeypatch.setattr(mhc, 'hc_mixes_prefill', _spy_prefill)
            monkeypatch.setattr(mhc, 'shifted_mhc_post_proj_norm', _spy_fused)

            toks = [i % 200 + 3 for i in range(256)]
            st_f, bc_f = self._allocate_caches(model, cfg, device, num_blocks=8, num_slots=2)
            st_r, bc_r = self._allocate_caches(model, cfg, device, num_blocks=8, num_slots=2)
            model.enable_deterministic = False
            h_f, _ = self._run_step(model, ctx_mgr, st_f, bc_f, toks, 0, 0, [1, 2, 3, 4], is_decoding=False)
            # 4 layers: L0 attn uses l0_hc_mixes; L0 ffn + L1..L3 (attn, ffn) = 7 hc_mixes_prefill calls.
            assert counts['prefill'] == 7
            assert counts['decode_fused'] == 0

            counts['prefill'] = 0
            model.enable_deterministic = True
            h_r, _ = self._run_step(model, ctx_mgr, st_r, bc_r, toks, 0, 0, [1, 2, 3, 4], is_decoding=False)
            assert counts['prefill'] == 0
            model.enable_deterministic = False

            cos = F.cosine_similarity(h_f.reshape(-1, 5120).float(), h_r.reshape(-1, 5120).float(), dim=-1)
            # Full 4-layer BF16 model: match C8c T=129 tolerance for rare single-token 1-ULP top-k tie flips.
            assert float(cos.mean()) > 0.9995, f'M=256 hc_mixes_prefill mean cos={float(cos.mean())}'
            assert float(cos.min()) > 0.995, f'M=256 hc_mixes_prefill min cos={float(cos.min())}'

            # Isolated boundary parity on M=256, hc=4, D=5120 against exact FP32 hc_mixes.
            x_iso = torch.randn(1, 256, 4, 5120, device=device, dtype=torch.bfloat16)
            ly1 = model.layers[1]
            with torch.inference_mode():
                pre_f, post_f, comb_f = ly1.compute_hc_mixes(
                    x_iso, ly1.hc_attn_fn, ly1._hc_attn_fn_hi, ly1._hc_attn_fn_lo,
                    ly1.hc_attn_scale, ly1.hc_attn_base,
                )
                pre_r, post_r, comb_r = ly1.hc_prepost.hc_mixes(
                    x_iso, ly1.hc_attn_fn, ly1.hc_attn_scale, ly1.hc_attn_base, ly1.norm_eps,
                )
            for name, a, b in (('pre', pre_f, pre_r), ('post', post_f, post_r), ('comb', comb_f, comb_r)):
                torch.testing.assert_close(a, b, atol=5e-6, rtol=5e-6, msg=lambda m, _n=name: f'{_n}: {m}')
                c_iso = F.cosine_similarity(a.reshape(256, -1), b.reshape(256, -1), dim=-1)
                assert float(c_iso.min()) > 0.99999

            # Refresh splits after in-place weight mutation + process_weights_after_loading().
            old_hi = model.layers[1]._hc_attn_fn_hi.clone()
            with torch.no_grad():
                model.layers[1].hc_attn_fn.mul_(-0.5).add_(0.01)
            model.process_weights_after_loading()
            assert not torch.equal(model.layers[1]._hc_attn_fn_hi, old_hi)
        finally:
            _close_model_engram_tables(model)

    def test_inplace_rotary_zero_copy_parity(self):
        """Verify zero-copy in-place complex RoPE matches forward_single /
        inplace=False bitwise."""
        from lmdeploy.pytorch.models.deepseek_v41.model import _apply_rotary_single_inplace
        from lmdeploy.pytorch.nn import ApplyRotaryEmb

        torch.manual_seed(41)
        device = torch.device('cuda:0')
        apply_rotary = ApplyRotaryEmb(enable_fp32_compute=True)
        rd, head_dim = 64, 512
        for t in (0, 1, 17, 129):
            cos = torch.randn(t, rd // 2, device=device, dtype=torch.float32)
            sin = torch.randn(t, rd // 2, device=device, dtype=torch.float32)

            q = torch.randn(1, t, 8, head_dim, device=device, dtype=torch.bfloat16)
            kv = torch.randn(1, t, head_dim, device=device, dtype=torch.bfloat16)
            q_ref, kv_ref = q.clone(), kv.clone()
            q_ptr, kv_ptr = q.data_ptr(), kv.data_ptr()
            if t > 0:
                apply_rotary(q[0, :, :, -rd:], kv[0, :, None, -rd:], cos, sin, inplace=True, complex_mode=True)
                qr, kvr = apply_rotary(
                    q_ref[..., -rd:].reshape(t, 8, rd),
                    kv_ref[..., -rd:].reshape(t, 1, rd),
                    cos,
                    sin,
                    inplace=False,
                    complex_mode=True,
                )
                q_ref[..., -rd:] = qr.reshape_as(q_ref[..., -rd:])
                kv_ref[..., -rd:] = kvr.reshape_as(kv_ref[..., -rd:])
            assert q.data_ptr() == q_ptr and kv.data_ptr() == kv_ptr
            assert torch.equal(q, q_ref)
            assert torch.equal(kv, kv_ref)

            for shape in ((1, t, 8, head_dim), (t, 1, head_dim)):
                x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
                x_ref = x.clone()
                x_ptr = x.data_ptr()
                _apply_rotary_single_inplace(apply_rotary, x[..., -rd:], cos, sin)
                if t > 0:
                    apply_rotary.forward_single(x_ref[..., -rd:], cos, sin, inplace=True, complex_mode=True)
                assert x.data_ptr() == x_ptr
                assert torch.equal(x, x_ref)


class TestDeepseekV41C9SleepAndOnlineUpdate:

    @pytest.mark.parametrize('model_pageable', [True, False])
    def test_prefer_pageable_cpu_offload_and_sleep_wakeup_release_hooks(self, monkeypatch, model_pageable: bool):
        """Verify sleep/wakeup/release honor model.prefer_pageable_cpu_offload
        and call on_sleep/on_wakeup in order."""
        import asyncio
        from types import SimpleNamespace

        from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState
        from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM

        assert DeepseekV41ForCausalLM.prefer_pageable_cpu_offload is True

        events: list[tuple] = []

        class _HookModel(torch.nn.Module):

            def __init__(self, name: str, pageable: bool):
                super().__init__()
                self._name = name
                self.prefer_pageable_cpu_offload = pageable
                self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)

            def to(self, *args, **kwargs):
                events.append((self._name, 'to', kwargs.get('device', args[0] if args else None),
                               kwargs.get('non_blocking')))
                return self

            def on_sleep(self, level: int):
                events.append((self._name, 'on_sleep', level))

            def on_wakeup(self):
                events.append((self._name, 'on_wakeup'))

        model = _HookModel('model', model_pageable)
        spec_model = _HookModel('spec', False)
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.memdecode_agent = None
        agent.state = SleepWakeupState(is_sleeping=False)
        agent.dist_config = SimpleNamespace(dp=1)
        agent.cache_config = SimpleNamespace(compact_state_capacity=None)
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(get_model=lambda: spec_model, cache_engine='ce')
        agent._checkpoint_engine_zmq_ctx = None
        agent.shutdown_kv_connector = lambda: None
        agent._shutdown_kv_connector = lambda: None
        agent._close_pd_runtime = lambda: None
        agent._advance_rl_store_weight_version = lambda reason=None: None
        agent.reset_graph_runner = lambda: None
        agent.reset_runtime_state = lambda: None

        monkeypatch.setattr(agent_mod.torch.cuda, 'synchronize', lambda: events.append(('cuda', 'sync')))
        monkeypatch.setattr(agent_mod.torch.cuda, 'empty_cache', lambda: events.append(('cuda', 'empty_cache')))
        monkeypatch.setattr(agent_mod.torch.cuda, 'current_device', lambda: 'cuda:0')
        monkeypatch.setattr(agent_mod.torch.cuda, 'is_available', lambda: True)

        # Level-1 sleep: pageable offload whenever model opts in; sync -> on_sleep(1) -> empty_cache.
        asyncio.run(agent.sleep(level=1))
        assert ('model', 'to', 'cpu', not model_pageable) in events
        assert ('spec', 'to', 'cpu', not model_pageable) in events
        assert events.index(('cuda', 'sync')) < events.index(('model', 'on_sleep', 1))
        assert events.index(('model', 'on_sleep', 1)) < events.index(('spec', 'on_sleep', 1))
        assert events.index(('spec', 'on_sleep', 1)) < events.index(('cuda', 'empty_cache'))

        # Wakeup from CPU: to(cuda) -> on_wakeup().
        events.clear()
        agent.wakeup(['weights'])
        assert events == [
            ('model', 'to', 'cuda:0', None),
            ('spec', 'to', 'cuda:0', None),
            ('model', 'on_wakeup'),
            ('spec', 'on_wakeup'),
        ]

        # Level-2 sleep: always non_blocking=True for meta move; sync -> on_sleep(2) -> empty_cache.
        events.clear()
        asyncio.run(agent.sleep(level=2))
        assert ('model', 'to', 'meta', True) in events
        assert events.index(('cuda', 'sync')) < events.index(('model', 'on_sleep', 2))
        assert events.index(('spec', 'on_sleep', 2)) < events.index(('cuda', 'empty_cache'))

        # release(): calls on_sleep(2) on both before clearing patched_model.
        events.clear()
        agent.release()
        assert agent.patched_model is None
        assert ('model', 'on_sleep', 2) in events
        assert ('spec', 'on_sleep', 2) in events

    @pytest.mark.parametrize(
        'initial_empty,env_val,use_saved_ctx,expect_reload',
        [
            (False, None, True, True),
            (False, '1', False, True),
            (False, '0', True, False),
            (True, '1', True, True),
        ],
    )
    def test_level2_wakeup_reloads_external_weights_and_partial_bucket_flag(
        self, monkeypatch, initial_empty: bool, env_val: str | None, use_saved_ctx: bool, expect_reload: bool
    ):
        """Verify level-2 wakeup reloads external weights with saved context
        and respects gating flags."""
        from contextlib import contextmanager
        from types import SimpleNamespace

        from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

        if env_val is None:
            monkeypatch.delenv('LMDEPLOY_ENGRAM_RELOAD_ON_WAKEUP', raising=False)
        else:
            monkeypatch.setenv('LMDEPLOY_ENGRAM_RELOAD_ON_WAKEUP', env_val)
        monkeypatch.setattr(agent_mod, 'get_runai_model_uri', lambda p: 's3://bucket/fallback')

        events: list = []
        in_ctx = {'active': False}

        class _RebuiltModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(0, device='meta'))
                self._has_completed_initial_load = False
                self._in_online_weight_update = False
                self.loaded_names: list[str] = []

            def begin_weight_update(self):
                self._in_online_weight_update = True

            def load_external_weights(self, model_path, runai_uri=None, device=None, runai_config=None):
                events.append(('load_ext', in_ctx['active'], model_path, runai_uri, device, runai_config))

            def load_weights(self, weights):
                for name, _ in weights:
                    self.loaded_names.append(name)

        @contextmanager
        def _fake_all_ctx():
            in_ctx['active'] = True
            try:
                yield
            finally:
                in_ctx['active'] = False

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.memdecode_agent = None
        agent.patched_model = SimpleNamespace(get_model=lambda: _RebuiltModel())
        agent.spec_agent = SimpleNamespace(get_model=lambda: None, cache_config=object())
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.misc_config = SimpleNamespace(empty_init=initial_empty)
        agent._cache_plan_block_nbytes = (64, 0)
        agent.model_path = '/fallback/ckpt'
        agent.backend_config = SimpleNamespace(model_loader_extra_config={'concurrency': 4})
        agent.device = 'cuda:0'
        agent._external_weights_ctx = (
            dict(model_path='/saved/ckpt', runai_uri='s3://bucket/saved', runai_config={'concurrency': 8})
            if use_saved_ctx
            else None
        )
        agent.all_context = _fake_all_ctx

        rebuilt = _RebuiltModel()

        def _build_model():
            assert agent.misc_config.empty_init is True
            events.append('build_model')
            agent.patched_model = SimpleNamespace(get_model=lambda: rebuilt)

        def _build_cache_plans(*_a):
            events.append('build_cache_plans')
            return (64, 0, 0)

        agent.build_model = _build_model
        agent.build_cache_plans = _build_cache_plans
        agent.build_graph_runner = lambda: events.append('build_graph_runner')

        agent.wakeup(['weights'])
        assert agent.misc_config.empty_init is initial_empty

        if expect_reload:
            expected_call = (
                ('load_ext', True, '/saved/ckpt', 's3://bucket/saved', 'cuda:0', {'concurrency': 8})
                if use_saved_ctx
                else ('load_ext', True, '/fallback/ckpt', 's3://bucket/fallback', 'cuda:0', {'concurrency': 4})
            )
            assert events == ['build_model', 'build_cache_plans', expected_call, 'build_graph_runner']
        else:
            assert events == ['build_model', 'build_cache_plans', 'build_graph_runner']

        # _load_updated_weight_bucket calls begin_weight_update() WITHOUT bypassing initial-load completeness!
        assert rebuilt._has_completed_initial_load is False
        assert rebuilt._in_online_weight_update is False
        agent._check_rl_store_weights_update = lambda: None
        agent._split_updated_weights = lambda w: (w, [])
        agent._load_updated_weight_bucket([('layers.0.ffn.gate.weight', torch.empty(1))], 'update_weights_from_ipc')
        assert rebuilt._has_completed_initial_load is False
        assert rebuilt._in_online_weight_update is True
        assert rebuilt.loaded_names == ['layers.0.ffn.gate.weight']

    @pytest.mark.skipif(not HAS_CUDA_FP8, reason='CUDA SM89+ required for FP8 block-32 kernels')
    def test_partial_online_update_wo_a_clone_and_on_sleep_clear(self):
        """Verify strict initial load, partial RL updates, cloned cross-bucket
        wo_a buffer, and on_sleep(2) clear."""
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

        torch.manual_seed(53)
        device = torch.device('cuda:0')
        cfg = _make_tiny_v41_config(num_layers=2, quantized=True)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=False)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device=device)

        assert model._has_completed_initial_load is False
        # Incomplete initial load must still raise and keep _has_completed_initial_load False.
        model.load_weights([('layers.0.ffn.gate.weight', torch.randn_like(model.layers[0].ffn.gate.weight) * 0.05)])
        with pytest.raises(RuntimeError, match='Missing'):
            model.process_weights_after_loading()
        assert model._has_completed_initial_load is False

        params = dict(model.named_parameters())
        expected = model.expected_checkpoint_weight_names(include_external=False)
        tensors: dict[str, torch.Tensor] = {}

        def _make_fp8_pair(out_f: int, in_f: int, seed_val: float = 0.5):
            w = (torch.randn(out_f, in_f, device=device) * seed_val).to(torch.float8_e4m3fn)
            s = torch.full((out_f // 32, in_f // 32), 122, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
            return w, s

        wo_out = cfg.o_groups * cfg.o_lora_rank
        wo_in = cfg.num_attention_heads * cfg.head_dim // cfg.o_groups
        for name in sorted(expected):
            if name.endswith('.wo_a.weight'):
                w, s = _make_fp8_pair(wo_out, wo_in)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif name.endswith('.wo_a.scale'):
                continue
            elif name.endswith('.attn.wq_a.weight'):
                w, s = _make_fp8_pair(cfg.q_lora_rank, cfg.hidden_size)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif name.endswith('.attn.wkv.weight'):
                w, s = _make_fp8_pair(cfg.head_dim, cfg.hidden_size)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif name.endswith(('.attn.wq_a.scale', '.attn.wkv.scale')):
                continue
            elif '.shared_experts.' in name and name.endswith('.weight'):
                w, s = _make_fp8_pair(
                    cfg.hidden_size if '.w2.' in name else cfg.moe_intermediate_size,
                    cfg.moe_intermediate_size if '.w2.' in name else cfg.hidden_size,
                )
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif '.shared_experts.' in name and name.endswith('.scale'):
                continue
            elif '.ffn.experts.' in name and name.endswith('.weight'):
                in_f, out_f = (
                    (cfg.moe_intermediate_size, cfg.hidden_size)
                    if '.w2.' in name
                    else (cfg.hidden_size, cfg.moe_intermediate_size)
                )
                tensors[name] = torch.full((out_f, in_f // 2), 0x11, dtype=torch.int8, device=device)
            elif '.ffn.experts.' in name and name.endswith('.scale'):
                in_f, out_f = (
                    (cfg.moe_intermediate_size, cfg.hidden_size)
                    if '.w2.' in name
                    else (cfg.hidden_size, cfg.moe_intermediate_size)
                )
                tensors[name] = torch.full((out_f, in_f // 32), 122, dtype=torch.uint8, device=device).view(
                    torch.float8_e8m0fnu
                )
            elif name.endswith('.scale'):
                wp = params[name[:-6] + '.weight']
                tensors[name] = torch.full(
                    (wp.size(0) // 32, wp.size(1) // 32), 122, dtype=torch.uint8, device=device
                ).view(torch.float8_e8m0fnu)
            else:
                p = params[name]
                if p.dtype == torch.float8_e4m3fn:
                    tensors[name] = (torch.randn(p.shape, device=device) * 0.5).to(torch.float8_e4m3fn)
                elif name.endswith('norm.weight'):
                    tensors[name] = torch.ones(p.shape, dtype=torch.bfloat16, device=device)
                elif 'compressor.' in name and name.endswith(('.wkv.weight', '.wgate.weight')):
                    tensors[name] = torch.randn(p.shape, dtype=torch.bfloat16, device=device) * 0.05
                else:
                    tensors[name] = torch.randn(p.shape, dtype=p.dtype, device=device) * 0.05

        model.load_weights(tensors.items())
        process_weights_after_loading(model)
        assert model._has_completed_initial_load is True

        old_l0_sum = model._l0_hc_attn_fn_sum.clone()
        old_hc_hi = model.layers[0]._hc_attn_fn_hi.clone()
        old_wo_a = model.layers[0].attn.wo_a.weight.clone()
        old_gate = model.layers[0].ffn.gate.weight.clone()
        old_shared_bf16 = model.layers[0].ffn.shared_experts.w13.impl._bf16_weight.clone()
        old_wq_a_wkv_bf16 = model.layers[0].attn.wq_a_wkv.impl._bf16_weight.clone()
        old_comp_hi = (
            model.layers[1].attn.compressor._wkv_hi.clone()
            if model.layers[1].attn.compressor._wkv_hi is not None
            else None
        )

        # Simulate cross-bucket wo_a slice from a larger FlattenedTensorBucket backing allocation.
        bucket = torch.zeros(wo_out * wo_in * 4, dtype=torch.uint8, device=device)
        new_wo_w, new_wo_s = _make_fp8_pair(wo_out, wo_in, seed_val=0.8)
        wo_slice = bucket[1024:1024 + wo_out * wo_in].view(torch.float8_e4m3fn).view(wo_out, wo_in)
        wo_slice.copy_(new_wo_w)
        assert wo_slice.untyped_storage().data_ptr() == bucket.untyped_storage().data_ptr()

        model.load_weights([
            ('layers.0.attn.wo_a.weight', wo_slice),
            ('layers.0.ffn.gate.weight', old_gate.neg() + 0.01),
            ('layers.0.hc_attn_fn', model.layers[0].hc_attn_fn.neg() + 0.02),
            ('layers.0.attn.wq_a.weight', _make_fp8_pair(cfg.q_lora_rank, cfg.hidden_size, seed_val=0.7)[0]),
            ('layers.0.ffn.shared_experts.w1.weight', _make_fp8_pair(cfg.moe_intermediate_size, cfg.hidden_size)[0]),
            ('layers.1.attn.compressor.wkv.weight',
             torch.randn_like(model.layers[1].attn.compressor.wkv.weight, dtype=torch.bfloat16) * 0.1),
        ])
        buf = model._load_buffers['layers.0.attn.wo_a.weight']
        assert buf.untyped_storage().data_ptr() != bucket.untyped_storage().data_ptr()
        assert buf.untyped_storage().nbytes() < bucket.untyped_storage().nbytes()

        # Unpaired wo_a check remains strict even after initial load completed.
        with pytest.raises(RuntimeError, match='Unpaired wo_a'):
            model.process_weights_after_loading()

        # Deliver matching scale in bucket 2; partial online update succeeds and refreshes all derived buffers.
        model.load_weights([('layers.0.attn.wo_a.scale', new_wo_s)])
        assert not model._load_buffers
        model.process_weights_after_loading()
        assert not torch.equal(model._l0_hc_attn_fn_sum, old_l0_sum)
        assert not torch.equal(model.layers[0]._hc_attn_fn_hi, old_hc_hi)
        assert not torch.equal(model.layers[0].attn.wo_a.weight, old_wo_a)
        assert not torch.equal(model.layers[0].ffn.gate.weight, old_gate)
        assert not torch.equal(model.layers[0].ffn.shared_experts.w13.impl._bf16_weight, old_shared_bf16)
        new_wq_a_wkv_bf16 = model.layers[0].attn.wq_a_wkv.impl._bf16_weight
        assert not torch.equal(new_wq_a_wkv_bf16[:cfg.q_lora_rank], old_wq_a_wkv_bf16[:cfg.q_lora_rank])
        assert torch.equal(new_wq_a_wkv_bf16[cfg.q_lora_rank:], old_wq_a_wkv_bf16[cfg.q_lora_rank:])
        if old_comp_hi is not None:
            assert not torch.equal(model.layers[1].attn.compressor._wkv_hi, old_comp_hi)

        # on_sleep(1) drops transient pre-write _load_buffers without invalidating materialized weights,
        # and forwards sleep/wakeup lifecycle events to engram.
        engram_events: list = []

        class _FakeEngram:

            def on_sleep(self, level: int):
                engram_events.append(('sleep', level))

            def on_wakeup(self):
                engram_events.append(('wakeup',))

        model.layers[1].engram = _FakeEngram()
        model.load_weights([('layers.0.attn.wo_a.weight', wo_slice)])
        assert 'layers.0.attn.wo_a.weight' in model._load_buffers
        model.on_sleep(1)
        assert not model._load_buffers
        assert model._weights_materialized and model._has_completed_initial_load
        model.on_wakeup()
        model.on_sleep(2)
        assert not model._load_buffers
        assert engram_events == [('sleep', 1), ('wakeup',), ('sleep', 2)]

    @pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
    @pytest.mark.parametrize('quantized', [False, True])
    def test_fused_wq_a_wkv_parity_and_partial_update(self, quantized: bool):
        """Verify fused wq_a_wkv matches separate wq_a/wkv (BF16 & block-32
        FP8) and supports partial update."""
        if quantized and not HAS_CUDA_FP8:
            pytest.skip('CUDA SM89+ required for FP8 block-32 kernels')
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.nn.linear import build_colwise_linear
        from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight, process_weights_after_loading

        device = torch.device('cuda:0')
        cfg = _make_tiny_v41_config(num_layers=2, quantized=quantized)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False)
        qcfg = getattr(cfg, 'quantization_config', None)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device=device)
            sep_qa = build_colwise_linear(
                cfg.hidden_size, cfg.q_lora_rank, False, dtype=torch.bfloat16, device=device, is_tp=False,
                quant_config=qcfg, prefix='layers.0.attn.wq_a',
            )
            sep_kv = build_colwise_linear(
                cfg.hidden_size, cfg.head_dim, False, dtype=torch.bfloat16, device=device, is_tp=False,
                quant_config=qcfg, prefix='layers.0.attn.wkv',
            )

        torch.manual_seed(123)
        if quantized:
            w_qa = (torch.randn(cfg.q_lora_rank, cfg.hidden_size, device=device) * 0.5).to(torch.float8_e4m3fn)
            s_qa = torch.full((cfg.q_lora_rank // 32, cfg.hidden_size // 32), 123, dtype=torch.uint8,
                              device=device).view(torch.float8_e8m0fnu)
            w_kv = (torch.randn(cfg.head_dim, cfg.hidden_size, device=device) * 0.5).to(torch.float8_e4m3fn)
            s_kv = torch.full((cfg.head_dim // 32, cfg.hidden_size // 32), 125, dtype=torch.uint8,
                              device=device).view(torch.float8_e8m0fnu)
            # Load scale-before-weight for wkv and weight-before-scale for wq_a.
            model.load_weights([
                ('layers.0.attn.wkv.scale', s_kv),
                ('layers.0.attn.wq_a.weight', w_qa),
                ('layers.0.attn.wq_a.scale', s_qa),
                ('layers.0.attn.wkv.weight', w_kv),
            ])
            load_weight(sep_qa.weight, w_qa)
            load_weight(sep_qa.weight_scale_inv, s_qa)
            load_weight(sep_kv.weight, w_kv)
            load_weight(sep_kv.weight_scale_inv, s_kv)
        else:
            w_qa = torch.randn(cfg.q_lora_rank, cfg.hidden_size, dtype=torch.bfloat16, device=device) * 0.1
            w_kv = torch.randn(cfg.head_dim, cfg.hidden_size, dtype=torch.bfloat16, device=device) * 0.1
            model.load_weights([('layers.0.attn.wq_a.weight', w_qa), ('layers.0.attn.wkv.weight', w_kv)])
            load_weight(sep_qa.weight, w_qa)
            load_weight(sep_kv.weight, w_kv)

        # Mark initial load done so process_weights_after_loading skips missing-key check for unrelated params.
        model._has_completed_initial_load = True
        process_weights_after_loading(model)
        process_weights_after_loading(sep_qa)
        process_weights_after_loading(sep_kv)

        attn = model.layers[0].attn
        with torch.no_grad():
            attn.q_norm.weight.fill_(1.0)
            attn.kv_norm.weight.fill_(1.0)

        with torch.inference_mode():
            for n_tok in (0, 1, 2, 4, 17):
                x = torch.randn(1, n_tok, cfg.hidden_size, dtype=torch.bfloat16, device=device)
                q_a, kv_in = attn.wq_a_wkv(x).split((attn.q_lora_rank, attn.head_dim), dim=-1)
                qr_fused = attn.q_norm(q_a)
                kv_fused = attn.kv_norm(kv_in)
                assert qr_fused.is_contiguous() and kv_fused.is_contiguous()
                qr_ref = attn.q_norm(sep_qa(x))
                kv_ref = attn.kv_norm(sep_kv(x))
                torch.testing.assert_close(qr_fused.float(), qr_ref.float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(kv_fused.float(), kv_ref.float(), atol=2e-2, rtol=2e-2)

            # Partial update of wq_a updates q_a and leaves wkv shard and output unchanged.
            x_chk = torch.randn(1, 3, cfg.hidden_size, dtype=torch.bfloat16, device=device)
            qa_before, kv_before = (
                t.clone() for t in attn.wq_a_wkv(x_chk).split((attn.q_lora_rank, attn.head_dim), dim=-1)
            )
            old_wkv_param = attn.wq_a_wkv.weight[cfg.q_lora_rank:].clone()
            new_w_qa = (
                (torch.randn_like(w_qa, dtype=torch.float32) * 0.6).to(torch.float8_e4m3fn)
                if quantized
                else -w_qa
            )
            model.load_weights([('layers.0.attn.wq_a.weight', new_w_qa)])
            model.process_weights_after_loading()
            qa_after, kv_after = attn.wq_a_wkv(x_chk).split((attn.q_lora_rank, attn.head_dim), dim=-1)
            assert torch.equal(attn.wq_a_wkv.weight[cfg.q_lora_rank:], old_wkv_param)
            assert not torch.equal(qa_after, qa_before)
            torch.testing.assert_close(kv_after.float(), kv_before.float(), atol=1e-2, rtol=1e-2)

    def test_lazy_init_hf_config_envs_and_cpu_meta_safe_init(self, monkeypatch):
        """A01, A04, A06, A10: lazy __init__, tie_word_embeddings roundtrip,
        envs registration, CPU/meta RouterGemm."""
        import subprocess
        import sys

        from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config
        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder, update_cache_config
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        # A01: importing image_processor must not pull deepseek_v41.model or flash_mla/tilelang.
        code = (
            'import sys; '
            'from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor; '
            "assert 'lmdeploy.pytorch.models.deepseek_v41.model' not in sys.modules; "
            "assert 'flash_mla' not in sys.modules and 'tilelang' not in sys.modules"
        )
        res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr

        # A10: tie_word_embeddings kwarg & to_dict() roundtrip must not raise TypeError.
        cfg_t = DeepseekV41Config(tie_word_embeddings=True)
        assert cfg_t.tie_word_embeddings is True
        assert cfg_t.text_config.tie_word_embeddings is True
        cfg_rt = DeepseekV41Config(**cfg_t.to_dict())
        assert cfg_rt.tie_word_embeddings is True

        # A06: centralized V4.1/Engram env attributes exist in envs.py.
        for attr in (
            'v41_fp8_b32_gemv',
            'v41_engram_frozen',
            'v41_cudagraph_warmup_max_len',
            'engram_placement',
            'engram_cpu_uva',
            'engram_chunk_mb',
            'engram_reload_on_wakeup',
            'engram_load_on_empty_init',
        ):
            assert hasattr(envs, attr), f'Missing envs.{attr}'
        assert not hasattr(envs, 'v41_fp32_lm_head')

        # Configurations: prefix_cache_block_aligned, dynamic engram history width (skipped when no Engram), fp32 head.
        cfg_no_eng = _make_tiny_v41_config(num_layers=4, quantized=False)
        cfg_no_eng.engram_layer_ids = []
        cfg_no_eng.text_config.engram_layer_ids = []
        mcfg_no_eng = DeepseekV41ModelConfigBuilder.build(cfg_no_eng)
        spec_names = {s.name for s in mcfg_no_eng.state_cache_specs}
        assert 'v41_engram_history' not in spec_names
        assert mcfg_no_eng.fp32_lm_head is False

        cfg_eng5 = _make_engram_v41_config(engram_layer_ids=[1])
        cfg_eng5.text_config.engram_max_ngram_size = 5
        mcfg_eng5 = DeepseekV41ModelConfigBuilder.build(cfg_eng5)
        specs5 = {s.name: s for s in mcfg_eng5.state_cache_specs}
        assert specs5['v41_engram_history'].shape == (4,)
        assert mcfg_eng5.fp32_lm_head is False

        from types import SimpleNamespace

        cc = SimpleNamespace(block_size=16, kernel_block_size=16, window_size=128, prefix_cache_block_aligned=False)
        update_cache_config(cc)
        assert cc.block_size == 64 and cc.kernel_block_size == 64 and cc.window_size == -1
        assert cc.prefix_cache_block_aligned is True

        # A04: CPU/meta init never calls torch.cuda.current_device() even when CUDA is unavailable.
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        bm_ctx = _build_ctx_for_config(cfg_no_eng, enable_return_routed_experts=False)
        with build_model_context(bm_ctx):
            m_meta = DeepseekV41ForCausalLM(cfg_no_eng, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='meta')
        assert m_meta.head.weight.dtype == torch.bfloat16
        assert m_meta.layers[0].ffn.gate.router_gemm is None
        assert m_meta.layers[1].attn.compressor.router_gemm is None

        # Existing hf_overrides={'fp32_lm_head': ...} path drives model.head.weight.dtype without env override.
        from lmdeploy.pytorch.config import ModelConfig

        monkeypatch.setenv('LMDEPLOY_V41_FP32_LM_HEAD', '1')
        monkeypatch.setattr('lmdeploy.pytorch.config.is_bf16_supported', lambda *a, **kw: True)
        monkeypatch.setattr(
            'lmdeploy.pytorch.transformers.config_from_pretrained',
            lambda *a, **kw: _make_tiny_v41_config(num_layers=4, quantized=False),
        )
        mcfg_fp32 = ModelConfig.from_pretrained(
            'dummy-v41',
            dtype='bfloat16',
            hf_overrides={'fp32_lm_head': True},
            device_type='cuda',
        )
        assert mcfg_fp32.fp32_lm_head is True
        bm_fp32 = _build_ctx_for_config(mcfg_fp32.hf_config, enable_return_routed_experts=False)
        bm_fp32.fp32_lm_head = mcfg_fp32.fp32_lm_head
        with build_model_context(bm_fp32):
            m_fp32 = DeepseekV41ForCausalLM(
                mcfg_fp32.hf_config, StepContextManager(bm_fp32), dtype=torch.bfloat16, device='meta'
            )
        assert m_fp32.head.weight.dtype == torch.float32

        mcfg_bf16 = ModelConfig.from_pretrained(
            'dummy-v41',
            dtype='bfloat16',
            hf_overrides={'fp32_lm_head': False},
            device_type='cuda',
        )
        assert mcfg_bf16.fp32_lm_head is False
        bm_bf16 = _build_ctx_for_config(mcfg_bf16.hf_config, enable_return_routed_experts=False)
        bm_bf16.fp32_lm_head = mcfg_bf16.fp32_lm_head
        with build_model_context(bm_bf16):
            m_bf16 = DeepseekV41ForCausalLM(
                mcfg_bf16.hf_config, StepContextManager(bm_bf16), dtype=torch.bfloat16, device='meta'
            )
        assert m_bf16.head.weight.dtype == torch.bfloat16

    def test_replay_guards_r12_chunk_prefix_mooncake_and_cudagraph_warmup_variants(self, monkeypatch):
        """R12, C03, C05: replay guards for global R3, non-final chunks, prefix
        cache, Mooncake; warmup variants."""
        from types import SimpleNamespace

        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=6, quantized=False)
        cfg.compress_ratios = [0, 2, 1, 1, 1, 1]
        cfg.text_config.compress_ratios = [0, 2, 1, 1, 1, 1]
        cfg.kv_source_layer_ids = [1, 2]
        cfg.text_config.kv_source_layer_ids = [1, 2]
        cfg.index_source_layer_ids = [1, 2, 3, 4, 5]
        cfg.text_config.index_source_layer_ids = [1, 2, 3, 4, 5]
        cfg.sliding_window = 128
        cfg.text_config.sliding_window = 128

        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device='cpu')

        monkeypatch.setattr(envs, 'v41_decoder_replay', True)
        monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)

        q = torch.tensor([256], dtype=torch.int32)
        kv = torch.tensor([256], dtype=torch.int32)
        bo = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
        slot = torch.tensor([0], dtype=torch.long)
        attn_m = SimpleNamespace(
            q_seqlens=q,
            kv_seqlens=kv,
            cu_seqlens_q=torch.tensor([0, 256], dtype=torch.int32),
            block_offsets=bo,
        )
        step_m = SimpleNamespace(
            is_decoding=False,
            cache_config=SimpleNamespace(block_size=64),
            max_q_seqlen=256,
            max_kv_seqlen=256,
            sum_kv_seqlen=256,
            q_start_loc=torch.tensor([0], dtype=torch.int32),
        )
        meta = V41AttentionMetadata.from_step_context(attn_m, step_m, window_size=128, slot=slot)

        def _ctx(**kw):
            cc = SimpleNamespace(
                enable_prefix_caching=kw.pop('enable_prefix_caching', False),
                kv_transfer_config=kw.pop('kv_transfer_config', None),
                block_size=64,
                num_gpu_blocks=2048,
                session_len=kw.pop('session_len', None),
            )
            return SimpleNamespace(
                require_all_logits=False,
                has_logits_indices=False,
                dp_meta=kw.pop('dp_meta', None),
                enable_microbatch=False,
                is_chunk=kw.pop('is_chunk', False),
                is_last_chunk=kw.pop('is_last_chunk', False),
                cache_config=cc,
                block_offsets=bo,
            )

        # Baseline normal prefill enables replay.
        assert model._build_decoder_replay_plan(_ctx(), meta, slot, 1) is not None
        # Non-final chunks may suppress decoder SWA only with a safe final tail.
        assert model._build_decoder_replay_plan(_ctx(is_chunk=True, is_last_chunk=True), meta, slot, 1) is not None
        ctx = _ctx(is_chunk=True, is_last_chunk=False)
        monkeypatch.setenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', '1')
        for remaining, safe, keep in ((None, None, 128), (128, None, 1), ([64], None, 128),
                                      (129, False, 1), (None, True, 1)):
            ctx.remaining_prompt_tokens = remaining
            ctx.is_nonfinal_with_safe_tail = safe
            plan = model._build_decoder_replay_plan(ctx, meta, slot, 1)
            assert plan.rows.tolist() == list(range(256 - keep, 256))
            assert plan.replay_meta.q_seqlens.tolist() == [keep]
            assert plan.replay_meta.prefill_window.slot.tolist() == ([-1] if keep == 1 else [0] * keep)
        save_plan = model._build_decoder_replay_plan(ctx, meta, slot, 1, save_offsets=torch.tensor([256]))
        assert save_plan.rows.numel() == 128
        ctx.is_nonfinal_with_safe_tail = None
        ctx.remaining_prompt_tokens = [128, 64]
        assert not model._nonfinal_placeholder(ctx, None, 256, 128, 2)
        ctx.remaining_prompt_tokens = None
        assert not model._nonfinal_placeholder(ctx, None, 2048, 128, 1)
        assert not model._nonfinal_placeholder(ctx, None, 2047, 128, 1)
        assert not model._nonfinal_placeholder(ctx, None, 20480, 128, 2)
        ctx.cache_config.enable_prefix_caching = True
        assert not model._nonfinal_placeholder(ctx, None, 20480, 128, 1)
        ctx.cache_config.prefill_save_last_only = True
        assert not model._nonfinal_placeholder(ctx, None, 20480, 128, 1)
        ctx.cache_config.prefill_save_last_only = False
        for policy in ('hot_swa_plus_bounded_replay', 'always_bounded_replay'):
            ctx.cache_config.swa_recovery_policy = policy
            assert not model._nonfinal_placeholder(ctx, None, 20480, 128, 1)
        monkeypatch.setenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', '0')
        assert not model._nonfinal_placeholder(ctx, None, 20480, 128, 1)
        assert model._build_decoder_replay_plan(ctx, meta, slot, 1).rows.numel() == 128
        # KV-only Mooncake permits replay. Full state checkpoint transfers do not.
        assert model._build_decoder_replay_plan(_ctx(enable_prefix_caching=True), meta, slot, 1) is not None
        mc = SimpleNamespace(kv_connector='MooncakeStoreConnector')
        assert model._build_decoder_replay_plan(_ctx(kv_transfer_config=mc), meta, slot, 1) is not None
        hybrid = _ctx(kv_transfer_config=mc)
        hybrid.cache_config.has_store_checkpoints = True
        assert model._build_decoder_replay_plan(hybrid, meta, slot, 1) is None
        # R12: non-output rank (enable_return_routed_experts=False) still disables replay when global R3 is active.
        assert model.enable_return_routed_experts is False
        model.set_global_return_routed_experts(True)
        assert model._build_decoder_replay_plan(_ctx(), meta, slot, 1) is None
        model.set_global_return_routed_experts(False)

        # C05: DP warmup with dp_meta.max_kv_seqlen=None uses base bucket (256), not full cap (2048).
        dp_ctx = _ctx(dp_meta=SimpleNamespace(max_kv_seqlen=None, dp_is_decoding=True))
        assert model._cudagraph_block_bucket(dp_ctx) == 256
        # session_len caps bucket width.
        sess_ctx = _ctx(session_len=8192)
        assert model._cudagraph_block_bucket(sess_ctx, cudagraph_block_bucket=512) == 128
        # get_decode_warmup_variants respects LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN.
        monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '32768')
        assert model.get_decode_warmup_variants() == (
            {'cudagraph_block_bucket': 256},
            {'cudagraph_block_bucket': 512},
        )
        monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '65536')
        assert model.get_decode_warmup_variants() == (
            {'cudagraph_block_bucket': 256},
            {'cudagraph_block_bucket': 512},
            {'cudagraph_block_bucket': 1024},
        )

    @pytest.mark.skipif(not HAS_CUDA_FP8, reason='CUDA SM89+ required for FP8 block-32 kernels')
    def test_wo_a_bf16_online_tp_shard_and_single_child_refresh_and_fp32_head(self, monkeypatch):
        """R18, P3-1, C07, R14: BF16 wo_a direct load, TP-sliced FP8 wo_a, 1x
        child update_weights, fp32_lm_head."""
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

        device = torch.device('cuda:0')
        cfg = _make_tiny_v41_config(num_layers=2, quantized=True)
        cfg.fp32_lm_head = True
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device=device)

        assert model.head.weight.dtype == torch.float32
        h = torch.randn(1, 2, cfg.hidden_size, dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            model.norm.weight.fill_(1.0)
            model.head.weight.normal_(0.0, 0.05)
        assert model.get_logits(h).dtype == torch.float32

        # R18: BF16 wo_a.weight loads directly on a quantized model without waiting for .scale.
        wo_out = cfg.o_groups * cfg.o_lora_rank
        wo_in = cfg.num_attention_heads * cfg.head_dim // cfg.o_groups
        bf16_wo = torch.randn(wo_out, wo_in, dtype=torch.bfloat16, device=device)
        model._has_completed_initial_load = True
        model.begin_weight_update()
        model.load_weights([('layers.0.attn.wo_a.weight', bf16_wo)])
        assert not model._load_buffers
        expected_grouped = bf16_wo.view(cfg.o_groups, cfg.o_lora_rank, wo_in).transpose(-1, -2)
        assert torch.equal(model.layers[0].attn.wo_a.weight, expected_grouped)

        model.process_weights_after_loading()
        model.commit_weight_update()
        model.begin_weight_update()
        # P3-1: FP8 wo_a under attn_tp=2 slices before dequantizing and loads local shard directly.
        w_fp8 = (torch.randn(wo_out, wo_in, device=device) * 0.5).to(torch.float8_e4m3fn)
        s_e8m0 = torch.full((wo_out // 32, wo_in // 32), 124, dtype=torch.uint8, device=device).view(
            torch.float8_e8m0fnu
        )
        local_param = torch.nn.Parameter(
            torch.empty((cfg.o_groups // 2, wo_in, cfg.o_lora_rank), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda _kind: (2, 1))
        model._load_wo_a('layers.0.attn.wo_a.weight', w_fp8, {'layers.0.attn.wo_a.weight': local_param})
        model._load_wo_a('layers.0.attn.wo_a.scale', s_e8m0, {'layers.0.attn.wo_a.weight': local_param})
        ref_shard = v41_model_mod._dequantize_wo_a_shard(w_fp8, s_e8m0, world_size=2, rank=1)
        ref_grouped = ref_shard.view(cfg.o_groups // 2, cfg.o_lora_rank, wo_in).transpose(-1, -2)
        assert torch.equal(local_param.data, ref_grouped)

        # C07: model_weight_loader.process_weights_after_loading invokes child update_weights() exactly once (not 3x).
        calls = {'block0': 0, 'wq_a_wkv': 0, 'wq_b': 0}
        orig_blk_upd = model.layers[0].update_weights
        orig_qa_upd = model.layers[0].attn.wq_a_wkv.update_weights
        orig_qb_upd = model.layers[0].attn.wq_b.update_weights

        def _count_blk():
            calls['block0'] += 1
            return orig_blk_upd()

        def _count_qa():
            calls['wq_a_wkv'] += 1
            return orig_qa_upd()

        def _count_qb():
            calls['wq_b'] += 1
            return orig_qb_upd()

        monkeypatch.setattr(model.layers[0], 'update_weights', _count_blk)
        monkeypatch.setattr(model.layers[0].attn.wq_a_wkv, 'update_weights', _count_qa)
        monkeypatch.setattr(model.layers[0].attn.wq_b, 'update_weights', _count_qb)
        process_weights_after_loading(model)
        assert calls == {'block0': 1, 'wq_a_wkv': 1, 'wq_b': 1}

        # Standalone model.process_weights_after_loading() also refreshes wq_b (P1-6).
        calls['block0'] = calls['wq_a_wkv'] = calls['wq_b'] = 0
        model.process_weights_after_loading()
        assert calls == {'block0': 1, 'wq_a_wkv': 1, 'wq_b': 1}

    @pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
    def test_empty_init_online_load_autoload_engram_sleep2_wakeup_and_frozen_guard(self, tmp_path, monkeypatch):
        """R01, R02, R03: empty_init completeness check, frozen Engram guard,
        auto-load on finalize, sleep(2)/wakeup."""
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '1')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', '1')

        device = torch.device('cuda:0')
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])
        ckpt_dir = tmp_path / 'ckpt_rl'
        _write_tiny_engram_ckpt(ckpt_dir, cfg)

        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=True)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device=device)
        model.set_external_weights_context({'model_path': str(ckpt_dir), 'runai_uri': None, 'runai_config': None})
        assert not model.layers[1].engram.store.is_loaded

        try:
            # R02: trainer-pushed engram.embed.weight raises loudly when frozen during online weight update.
            model.begin_weight_update()
            with pytest.raises(RuntimeError, match='frozen'):
                model.load_weights([('layers.1.engram.embed.weight', torch.zeros((16, 32), dtype=torch.uint8))])

            # R03: incomplete online push after empty_init fails completeness validation at finalize.
            model.load_weights([('embed.weight', torch.zeros_like(model.embed.weight))])
            with pytest.raises(RuntimeError, match='Missing .* DeepSeek-V4.1 checkpoint weights'):
                process_weights_after_loading(model)
            assert model._has_completed_initial_load is False
            assert not model.layers[1].engram.store.is_loaded

            # Complete non-external online push auto-loads frozen Engram on finalize and runs forward cleanly.
            params = dict(model.named_parameters())
            expected = model.expected_checkpoint_weight_names(include_external=False)
            tensors: dict[str, torch.Tensor] = {}
            torch.manual_seed(77)
            for name in sorted(expected):
                if name.endswith('.wo_a.weight'):
                    wo_in = cfg.num_attention_heads * cfg.head_dim // cfg.o_groups
                    tensors[name] = torch.randn(cfg.o_groups * cfg.o_lora_rank, wo_in, dtype=torch.bfloat16,
                                                device=device) * 0.05
                elif name.endswith('.attn.wq_a.weight'):
                    tensors[name] = torch.randn(cfg.q_lora_rank, cfg.hidden_size, dtype=torch.bfloat16,
                                                device=device) * 0.05
                elif name.endswith('.attn.wkv.weight'):
                    tensors[name] = torch.randn(cfg.head_dim, cfg.hidden_size, dtype=torch.bfloat16,
                                                device=device) * 0.05
                elif '.shared_experts.' in name:
                    out_f, in_f = (
                        (cfg.hidden_size, cfg.moe_intermediate_size)
                        if '.w2.' in name
                        else (cfg.moe_intermediate_size, cfg.hidden_size)
                    )
                    tensors[name] = torch.randn(out_f, in_f, dtype=torch.bfloat16, device=device) * 0.05
                elif '.ffn.experts.' in name and name.endswith('.weight'):
                    in_f, out_f = (
                        (cfg.moe_intermediate_size, cfg.hidden_size)
                        if '.w2.' in name
                        else (cfg.hidden_size, cfg.moe_intermediate_size)
                    )
                    tensors[name] = torch.full((out_f, in_f // 2), 0x11, dtype=torch.int8, device=device)
                elif '.ffn.experts.' in name and name.endswith('.scale'):
                    in_f, out_f = (
                        (cfg.moe_intermediate_size, cfg.hidden_size)
                        if '.w2.' in name
                        else (cfg.hidden_size, cfg.moe_intermediate_size)
                    )
                    tensors[name] = torch.full((out_f, in_f // 32), 122, dtype=torch.uint8, device=device).view(
                        torch.float8_e8m0fnu
                    )
                else:
                    p = params[name]
                    if name.endswith('norm.weight'):
                        tensors[name] = torch.ones(p.shape, dtype=torch.bfloat16, device=device)
                    else:
                        tensors[name] = torch.randn(p.shape, dtype=p.dtype, device=device) * 0.05

            model.begin_weight_update()
            model.load_weights(tensors.items())
            process_weights_after_loading(model)
            assert model._has_completed_initial_load is True
            assert model.layers[1].engram.store.is_loaded is True

            st1, bc1 = TestDeepseekV41TinyForward._allocate_caches(None, model, cfg, device, num_blocks=4, num_slots=2)
            ctx1, kw1 = _make_batch_step([5, 6, 7], [3], [3], [0], [[1]], st1, bc1, device, is_decoding=False)
            with ctx_mgr.context(ctx1), torch.inference_mode():
                out1 = model(**kw1)
            assert torch.isfinite(out1).all()

            # sleep(2) -> reload via load_external_weights -> forward matches bitwise.
            model.on_sleep(2)
            model.load_external_weights(str(ckpt_dir), device=device)
            st2, bc2 = TestDeepseekV41TinyForward._allocate_caches(None, model, cfg, device, num_blocks=4, num_slots=2)
            ctx2, kw2 = _make_batch_step([5, 6, 7], [3], [3], [0], [[1]], st2, bc2, device, is_decoding=False)
            with ctx_mgr.context(ctx2), torch.inference_mode():
                out2 = model(**kw2)
            assert torch.equal(out1, out2)
        finally:
            model.on_release()

    @pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
    @pytest.mark.parametrize('prefix_len,tail_len', [(64, 5), (64, 6), (128, 7), (128, 8)])
    def test_prefix_cache_state_and_kv_restore_parity(self, tmp_path, monkeypatch, prefix_len: int, tail_len: int):
        """Verify block-aligned (64/128) prefix-cache state+KV checkpoint
        restore matches full prefill + decode."""
        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        device = torch.device('cuda:0')
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])
        ckpt_dir = tmp_path / f'ckpt_pc_{prefix_len}_{tail_len}'
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)

        helper = TestDeepseekV41TinyForward()
        model, ctx_mgr = helper._init_deterministic_tiny_model(
            cfg, device, enable_return_routed_experts=False, enable_deterministic=True
        )
        try:
            model.load_external_weights(str(ckpt_dir), device=device)
            # Separate gate biases so 1-ULP Triton MoE M-tiling diffs across prefix/full lengths
            # (e.g. M=64 vs M=70) cannot flip top-1 routing ties and cascade into L2 candidate blocks.
            with torch.no_grad():
                for lid, blk in enumerate(model.layers):
                    blk.ffn.gate.bias.zero_()
                    blk.ffn.gate.bias[lid % cfg.n_routed_experts] = 2.0
            tokens = [(i * 17 + 5) % 240 + 3 for i in range(prefix_len + tail_len + 1)]
            n_blocks = (len(tokens) + 63) // 64 + 1
            pfx_blocks = prefix_len // 64

            # Reference: full uncached prefill [0..prefix+tail) + 1 decode step.
            st_ref, bc_ref = helper._allocate_caches(model, cfg, device, num_blocks=n_blocks + 2, num_slots=4)
            bo_ref = [list(range(1, 1 + n_blocks))]
            ctx_ref_p, kw_ref_p = _make_batch_step(
                tokens[:-1], [prefix_len + tail_len], [prefix_len + tail_len], [0], bo_ref, st_ref, bc_ref, device,
                is_decoding=False, num_gpu_blocks=n_blocks + 2,
            )
            ctx_ref_d, kw_ref_d = _make_batch_step(
                tokens[-1:], [1], [len(tokens)], [0], bo_ref, st_ref, bc_ref, device,
                is_decoding=True, num_gpu_blocks=n_blocks + 2,
            )
            with torch.inference_mode():
                with ctx_mgr.context(ctx_ref_p):
                    h_ref_p = model(**kw_ref_p)
                with ctx_mgr.context(ctx_ref_d):
                    h_ref_d = model(**kw_ref_d)

            # Prefix-cached run: prefill prefix [0..prefix_len) into slot 0 / blocks [1..pfx_blocks],
            # copy checkpoint state (slot 0 -> slot 2) and share prefix KV blocks into a fresh request,
            # then prefill tail [prefix_len..prefix_len+tail_len) + 1 decode step.
            st_pc, bc_pc = helper._allocate_caches(model, cfg, device, num_blocks=n_blocks + 4, num_slots=4)
            bo_pfx = [list(range(1, 1 + pfx_blocks))]
            ctx_pfx, kw_pfx = _make_batch_step(
                tokens[:prefix_len], [prefix_len], [prefix_len], [0], bo_pfx, st_pc, bc_pc, device,
                is_decoding=False, num_gpu_blocks=n_blocks + 4,
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_pfx):
                _ = model(**kw_pfx)

            # Restore saved state checkpoint from slot 0 into fresh request slot 2.
            st_pc._data['v41_window_kv_fp8'][:, 2].copy_(st_pc._data['v41_window_kv_fp8'][:, 0])
            for buf in st_pc._data['v41_compress_state_r2'].values():
                buf[2].copy_(buf[0])
            st_pc._data['v41_engram_history'][0][2].copy_(st_pc._data['v41_engram_history'][0][0])

            # Fresh request reuses prefix blocks [1..pfx_blocks] + allocates new tail block(s).
            bo_tail = [list(range(1, 1 + pfx_blocks)) + list(range(1 + pfx_blocks + 1, 1 + n_blocks + 1))]
            ctx_tail, kw_tail = _make_batch_step(
                tokens[prefix_len:-1], [tail_len], [prefix_len + tail_len], [2], bo_tail, st_pc, bc_pc, device,
                is_decoding=False, num_gpu_blocks=n_blocks + 4,
            )
            ctx_dec, kw_dec = _make_batch_step(
                tokens[-1:], [1], [len(tokens)], [2], bo_tail, st_pc, bc_pc, device,
                is_decoding=True, num_gpu_blocks=n_blocks + 4,
            )
            with torch.inference_mode():
                with ctx_mgr.context(ctx_tail):
                    h_pc_tail = model(**kw_tail)
                with ctx_mgr.context(ctx_dec):
                    h_pc_dec = model(**kw_dec)

            cos_tail = F.cosine_similarity(
                h_pc_tail[0].float(), h_ref_p[0, prefix_len:].float(), dim=-1
            )
            cos_dec = F.cosine_similarity(h_pc_dec[0].float(), h_ref_d[0].float(), dim=-1)
            assert float(cos_tail.min()) > 0.999, f'prefix={prefix_len} tail={tail_len} tail cos={cos_tail.min()}'
            assert float(cos_dec.min()) > 0.999, f'prefix={prefix_len} tail={tail_len} dec cos={cos_dec.min()}'
        finally:
            model.on_release()

    def test_r01_r03_n01_n12_transactional_load_external_validation_and_release(self, tmp_path, monkeypatch):
        """R01, R03, N01, N12: transactional first load, empty finalize
        rejection, multi-rank no-autoload, release."""
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as loader_mod
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod
        from lmdeploy.pytorch.models.patch import build_model_context

        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '0')
        monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '1')

        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])
        ckpt_dir = tmp_path / 'ckpt_cpu'
        _write_tiny_engram_ckpt(ckpt_dir, cfg)

        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=True)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')
        model.set_external_weights_context({'model_path': str(ckpt_dir), 'runai_uri': None, 'runai_config': None})
        from tests.pytorch.v41_checkpoint import checkpoint_tensors
        tensors = dict(checkpoint_tensors(model))
        dummy = tensors['embed.weight']
        expected = sorted(model.expected_checkpoint_weight_names(include_external=False))
        _val_for = tensors.__getitem__

        try:
            # R03: empty online update (0 weights, begin_weight_update -> finalize) must fail on uninitialized model.
            model.begin_weight_update()
            with pytest.raises(RuntimeError, match=f'Missing {len(expected)} DeepSeek-V4.1'):
                model.process_weights_after_loading()
            assert model._has_completed_initial_load is False

            # R03: mid-bucket failure + abort_weight_update clears _in_online_weight_update & partial keys immediately.
            model.begin_weight_update()
            model.load_weights([('embed.weight', dummy)])
            assert model._in_online_weight_update is True and 'embed.weight' in model._loaded_checkpoint_keys
            model.abort_weight_update()
            assert model._in_online_weight_update is False
            assert model._loaded_checkpoint_keys == set()
            assert not model._load_buffers

            # R03: failed partial generation keys must not carry over across generations.
            model.begin_weight_update()
            model.load_weights([('embed.weight', dummy)])
            with pytest.raises(RuntimeError, match='Missing'):
                model.process_weights_after_loading()
            assert model._has_completed_initial_load is False

            model.begin_weight_update()
            assert model._loaded_checkpoint_keys == set()
            model.load_weights((k, _val_for(k)) for k in expected if k != 'embed.weight')
            with pytest.raises(RuntimeError, match='Missing 1 DeepSeek-V4.1'):
                model.process_weights_after_loading()
            assert model._has_completed_initial_load is False

            # R01: LOAD_ON_EMPTY_INIT=0 with unloaded Engram fails validation & keeps _has_completed_initial_load False.
            monkeypatch.setenv('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', '0')
            model.begin_weight_update()
            model.load_weights((k, _val_for(k)) for k in expected)
            with pytest.raises(RuntimeError, match='external Engram weights are not loaded'):
                model.process_weights_after_loading()
            assert model._has_completed_initial_load is False

            # N01: multi-rank finalize must not invoke load_external_weights inside process_weights_after_loading.
            monkeypatch.setenv('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', '1')
            autoload_calls = []
            orig_load_ext = model.load_external_weights
            monkeypatch.setattr(model, 'load_external_weights', lambda *a, **k: autoload_calls.append((a, k)))
            monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
            monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 2)
            model.begin_weight_update()
            model.load_weights((k, _val_for(k)) for k in expected)
            with pytest.raises(RuntimeError, match='external Engram weights are not loaded'):
                model.process_weights_after_loading()
            assert autoload_calls == []
            assert model._has_completed_initial_load is False

            # Restore real load_external_weights & single-rank: pre-load Engram then finalize succeeds cleanly.
            monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: False)
            monkeypatch.setattr(model, 'load_external_weights', orig_load_ext)
            model.load_external_weights(str(ckpt_dir), device='cpu')
            model.begin_weight_update()
            model.load_weights((k, _val_for(k)) for k in expected)
            model.process_weights_after_loading()
            assert model._has_completed_initial_load is True

            # R03: if global vote fails after local initial finalize, abort_weight_update rolls back initial-load flag.
            model.abort_weight_update()
            assert model._has_completed_initial_load is False
            assert model._loaded_checkpoint_keys == set()

            # Re-finalize cleanly; a subsequent partial-update abort keeps _has_completed_initial_load True.
            model.begin_weight_update()
            model.load_weights((k, _val_for(k)) for k in expected)
            model.process_weights_after_loading()
            assert model._has_completed_initial_load is True
            model.begin_weight_update()
            model.abort_weight_update()
            assert model._has_completed_initial_load is True

            # N12: on_release() clears persistent shm cache even for parked/unowned handles.
            clear_calls = []
            orig_clear = loader_mod.clear_persistent_engram_shm_cache
            monkeypatch.setattr(
                v41_model_mod,
                'clear_persistent_engram_shm_cache',
                lambda: (clear_calls.append(1), orig_clear()),
            )
            model.on_release()
            assert clear_calls == [1]
            assert len(loader_mod._PERSISTENT_CPU_SHM_CACHE) == 0
        finally:
            model.on_release()

    def test_n05_n06_wo_a_strict_dense_whitelist_and_bf16_autoquant_manifest(self, monkeypatch):
        """N05, R3-N05 & N06: strict wo_a dense dtype/shape/conflict checks &
        BF16 auto-quant invalidation."""
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=2, quantized=True)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=True)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')

        wo_out = cfg.o_groups * cfg.o_lora_rank
        wo_in = cfg.num_attention_heads * cfg.head_dim // cfg.o_groups

        # N06: uint8 wo_a.weight must NOT take the direct-dense path; reject immediately.
        with pytest.raises(ValueError, match='Unsupported quantized wo_a weight dtype'):
            model.load_weights([('layers.0.attn.wo_a.weight', torch.zeros((wo_out, wo_in), dtype=torch.uint8))])
        assert not model._load_buffers

        # N06: wrong 2D dense shape (e.g. [G, K] that would broadcast [G, K, 1] -> [G, K, R]) must fail loudly.
        with pytest.raises(ValueError, match='Invalid dense wo_a weight shape'):
            bad_wo_a = torch.zeros((cfg.o_groups, wo_in), dtype=torch.bfloat16)
            model.load_weights([('layers.0.attn.wo_a.weight', bad_wo_a)])
        assert not model._load_buffers

        # N06: dense BF16 wo_a.weight after a buffered .scale must raise instead of silently popping.
        wo_scale = torch.full((wo_out // 32, wo_in // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        model.load_weights([('layers.0.attn.wo_a.scale', wo_scale)])
        assert 'layers.0.attn.wo_a.scale' in model._load_buffers
        with pytest.raises(ValueError, match='Conflicting dense wo_a weight'):
            model.load_weights([('layers.0.attn.wo_a.weight', torch.zeros((wo_out, wo_in), dtype=torch.bfloat16))])
        model._load_buffers.clear()

        # N05: every dense projection synthesizes its own scale. A second
        # write in the same transaction must not replace that scale implicitly.
        from tests.pytorch.v41_checkpoint import checkpoint_tensors

        dense = dict(checkpoint_tensors(model, dense=True))
        native = dict(checkpoint_tensors(model))
        key = 'layers.0.attn.wq_b.weight'
        scale = 'layers.0.attn.wq_b.scale'
        model.begin_weight_update()
        model.load_weights(dense.items())
        assert not model.get_missing_checkpoint_weights(include_external=False)
        with pytest.raises(ValueError, match='Duplicate'):
            model.load_weights([(key, native[key])])

        model.begin_weight_update()
        model.load_weights({**dense, key: native[key]}.items())
        assert model.get_missing_checkpoint_weights(include_external=False) == {scale}
        with pytest.raises(RuntimeError, match='Unpaired'):
            model.process_weights_after_loading()

        model.begin_weight_update()
        model.load_weights({**dense, key: native[key], scale: native[scale]}.items())
        assert not model.get_missing_checkpoint_weights(include_external=False)
        model.process_weights_after_loading()
        assert model._has_completed_initial_load

    def test_c05_decode_warmup_variants_respects_propagated_cache_config_without_context(self, monkeypatch):
        """Opus P1-4 / Neon P2-5 / C05: get_decode_warmup_variants caps cleanly
        when current_context() is None."""
        from types import SimpleNamespace

        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=2, quantized=False)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device='cpu')

        assert ctx_mgr.current_context() is None

        # Respects num_gpu_blocks even when no StepContext is active.
        monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '32768')
        model.set_cache_config(SimpleNamespace(num_gpu_blocks=400, block_size=64))
        assert model.get_decode_warmup_variants() == (
            {'cudagraph_block_bucket': 256},
            {'cudagraph_block_bucket': 400},
        )

        # 32K+1 promotes to canonical power-of-two bucket 1024 matching _cudagraph_block_bucket().
        model.set_cache_config(SimpleNamespace(num_gpu_blocks=2048, block_size=64))
        monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '32769')
        assert model.get_decode_warmup_variants() == (
            {'cudagraph_block_bucket': 256},
            {'cudagraph_block_bucket': 512},
            {'cudagraph_block_bucket': 1024},
        )
        assert model._cudagraph_block_bucket(None, cudagraph_block_bucket=513) == 1024

        # Optional max_session_len caps below minimum bucket cleanly.
        model.set_cache_config(SimpleNamespace(num_gpu_blocks=2048, block_size=64, max_session_len=8192))
        assert model.get_decode_warmup_variants() == ({'cudagraph_block_bucket': 128},)

    def test_phase2_prefix_cache_state_budget_checkpoints_and_r2_even_start_pos(self, monkeypatch):
        """Exact policy reserves full state checkpoints and keeps even r2
        boundaries."""
        monkeypatch.setenv('LMDEPLOY_V41_SWA_RECOVERY_POLICY', 'exact')
        from types import SimpleNamespace

        from lmdeploy.pytorch.config import CacheConfig
        from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder
        from lmdeploy.pytorch.consts import V41_DEFAULT_PREFILL_SAVE_ALIGNMENT, V41_DEFAULT_PREFIX_CACHE_STATE_BUDGET
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])
        mcfg = DeepseekV41ModelConfigBuilder.build(cfg, tp=1)
        assert len(mcfg.state_cache_specs) == 3
        assert all(spec.prefix_checkpoint is True for spec in mcfg.state_cache_specs)

        # Exact caching retains the optional full-state budget, with 128-token boundaries.
        monkeypatch.delenv('LMDEPLOY_V41_PREFIX_CACHE_STATE_BUDGET', raising=False)
        monkeypatch.delenv('LMDEPLOY_V41_PREFILL_SAVE_LAST_ONLY', raising=False)
        monkeypatch.delenv('LMDEPLOY_V41_PREFILL_SAVE_ALIGNMENT', raising=False)
        ccfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1)
        ccfg.enable_prefix_caching = True
        mcfg.update_cache_config_func(ccfg)
        assert ccfg.prefix_cache_state_budget == V41_DEFAULT_PREFIX_CACHE_STATE_BUDGET == 1024
        assert ccfg.prefill_save_last_only is True
        assert ccfg.prefill_save_alignment == V41_DEFAULT_PREFILL_SAVE_ALIGNMENT == 128

        # Explicit checkpoint settings (0 / 1024 / False) are preserved across direct, engine, and CLI construction.
        import argparse

        from lmdeploy.cli.utils import ArgumentHelper
        from lmdeploy.messages import PytorchEngineConfig
        from lmdeploy.pytorch.engine.config_builder import ConfigBuilder

        ccfg_explicit = CacheConfig(
            max_batches=4,
            block_size=64,
            num_cpu_blocks=4,
            num_gpu_blocks=16,
            window_size=-1,
            enable_prefix_caching=True,
            prefix_cache_state_budget=0,
            prefill_save_alignment=1024,
            prefill_save_last_only=False,
        )
        mcfg.update_cache_config_func(ccfg_explicit)
        assert ccfg_explicit.prefix_cache_state_budget == 0
        assert ccfg_explicit.prefill_save_alignment == 1024
        assert ccfg_explicit.prefill_save_last_only is False

        eng_explicit = PytorchEngineConfig(
            max_batch_size=4,
            enable_prefix_caching=True,
            prefix_cache_state_budget=0,
            prefill_save_alignment=1024,
            prefill_save_last_only=False,
        )
        ccfg_from_eng = ConfigBuilder.build_cache_config(eng_explicit)
        mcfg.update_cache_config_func(ccfg_from_eng)
        assert ccfg_from_eng.prefix_cache_state_budget == 0
        assert ccfg_from_eng.prefill_save_alignment == 1024
        assert ccfg_from_eng.prefill_save_last_only is False

        parser = argparse.ArgumentParser()
        ArgumentHelper.prefix_cache_state_budget(parser)
        ArgumentHelper.prefill_save_alignment(parser)
        ArgumentHelper.prefill_save_last_only(parser)
        cli_default_cc = ConfigBuilder.build_cache_config(
            PytorchEngineConfig(max_batch_size=4, enable_prefix_caching=True, **vars(parser.parse_args([])))
        )
        mcfg.update_cache_config_func(cli_default_cc)
        assert cli_default_cc.prefix_cache_state_budget == 1024
        assert cli_default_cc.prefill_save_alignment == 128
        assert cli_default_cc.prefill_save_last_only is True

        cli_explicit_args = parser.parse_args([
            '--prefix-cache-state-budget', '0',
            '--prefill-save-alignment', '1024',
            '--no-prefill-save-last-only',
        ])
        cli_explicit_cc = ConfigBuilder.build_cache_config(
            PytorchEngineConfig(max_batch_size=4, enable_prefix_caching=True, **vars(cli_explicit_args))
        )
        mcfg.update_cache_config_func(cli_explicit_cc)
        assert cli_explicit_cc.prefix_cache_state_budget == 0
        assert cli_explicit_cc.prefill_save_alignment == 1024
        assert cli_explicit_cc.prefill_save_last_only is False

        # Explicit non-zero budget & custom alignment are preserved; odd block_size or alignment rejected.
        ccfg2 = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1)
        ccfg2.enable_prefix_caching = True
        ccfg2.prefix_cache_state_budget = 128
        ccfg2.prefill_save_alignment = 256
        mcfg.update_cache_config_func(ccfg2)
        assert ccfg2.prefix_cache_state_budget == 128
        assert ccfg2.prefill_save_alignment == 256

        ccfg_odd = CacheConfig(max_batches=4, block_size=63, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1)
        mcfg.update_cache_config_func(ccfg_odd)
        assert ccfg_odd.block_size == 64 and ccfg_odd.kernel_block_size == 64

        ccfg_odd_align = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1)
        ccfg_odd_align.prefill_save_alignment = 3
        with pytest.raises(ValueError, match='even prefill_save_alignment'):
            mcfg.update_cache_config_func(ccfg_odd_align)

        # First-chunk prefix hit with odd start_pos must raise ValueError on r2 models.
        cfg_r2 = _make_tiny_v41_config(num_layers=6, quantized=False)
        bm_ctx = _build_ctx_for_config(cfg_r2, enable_return_routed_experts=False, enable_deterministic=True)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg_r2, ctx_mgr, dtype=torch.bfloat16, device='cpu')
        assert model._has_r2_layers
        r2_lid = model._r2_source_layer_ids()[0]
        st = {
            'v41_window_kv_fp8': torch.zeros((6, 2, 128, 584), dtype=torch.float8_e4m3fn),
            'v41_compress_state_r2': {r2_lid: torch.zeros((2, 2, 2, cfg_r2.head_dim), dtype=torch.float32)},
            'v41_engram_history': {0: torch.full((2, 3), -1, dtype=torch.int32)},
        }
        bc = {}
        odd_meta = SimpleNamespace(
            is_decoding=False,
            block_offsets=torch.tensor([[1, 2]], dtype=torch.int32),
            q_seqlens=torch.tensor([4], dtype=torch.int32),
            kv_seqlens=torch.tensor([69], dtype=torch.int32),  # start_pos = 65 (odd!)
            cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
            cu_seqlens_k=None,
        )
        odd_ctx = SimpleNamespace(
            swa_write_floor=torch.tensor([65]),
            is_decoding=False,
            is_first_chunk=True,
            is_dummy=False,
            cache_config=SimpleNamespace(block_size=64, enable_prefix_caching=True),
            max_kv_seqlen=69,
            max_q_seqlen=4,
            sum_kv_seqlen=69,
            q_seqlens=odd_meta.q_seqlens,
            named_state_caches=st,
            block_caches=bc,
        )
        with ctx_mgr.context(odd_ctx):
            with pytest.raises(ValueError, match='even start_pos'):
                model(
                    input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                    position_ids=torch.tensor([[65, 66, 67, 68]], dtype=torch.long),
                    attn_metadata=odd_meta,
                    state_ids=torch.tensor([0], dtype=torch.long),
                )

    def test_phase2_cudagraph_256k_buckets_and_set_session_len(self, monkeypatch):
        """Phase 2: {16K..256K} CUDA graph buckets (256..4096) capped by set_session_len & num_gpu_blocks."""
        from types import SimpleNamespace

        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=2, quantized=False)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device='cpu')

        monkeypatch.setenv('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', '262144')
        model.set_cache_config(SimpleNamespace(num_gpu_blocks=8192, block_size=64))
        assert model.get_decode_warmup_variants() == (
            {'cudagraph_block_bucket': 256},
            {'cudagraph_block_bucket': 512},
            {'cudagraph_block_bucket': 1024},
            {'cudagraph_block_bucket': 2048},
            {'cudagraph_block_bucket': 4096},
        )
        # set_session_len(131072) caps to 2048 blocks (16K..128K).
        model.set_session_len(131072)
        assert model.get_decode_warmup_variants() == (
            {'cudagraph_block_bucket': 256},
            {'cudagraph_block_bucket': 512},
            {'cudagraph_block_bucket': 1024},
            {'cudagraph_block_bucket': 2048},
        )
        assert model._cudagraph_block_bucket(None, cudagraph_block_bucket=4096) == 2048
        model.set_session_len(None)

    def test_phase2_canonical_fp8_wo_a_and_pointer_stability(self, monkeypatch):
        """Phase 2: V41GroupedWoA canonical FP8 retention, pointer-stable update_weights, mock dispatch & sleep."""
        import sys
        import types

        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41.model import V41GroupedWoA
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=2, quantized=True)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=False)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')

        wo_a = model.layers[0].attn.wo_a
        assert isinstance(wo_a, V41GroupedWoA)
        wo_out = cfg.o_groups * cfg.o_lora_rank
        wo_in = cfg.num_attention_heads * cfg.head_dim // cfg.o_groups

        torch.manual_seed(7)
        w_fp8 = torch.randn((wo_out, wo_in), dtype=torch.float32).clamp(-4, 4).to(torch.float8_e4m3fn)
        s_e8m0 = torch.full((wo_out // 32, wo_in // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        model.load_weights([
            ('layers.0.attn.wo_a.scale', s_e8m0),
            ('layers.0.attn.wo_a.weight', w_fp8),
        ])
        assert wo_a.has_canonical_fp8
        assert wo_a._fp8_weight.shape == (cfg.o_groups, cfg.o_lora_rank, wo_in)
        assert wo_a._fp8_scale.shape == (cfg.o_groups, cfg.o_lora_rank // 32, wo_in // 32)
        assert wo_a.weight.dtype == torch.bfloat16

        # Register mock v41_mxfp8_gemv kernel module and verify pointer-stable pack + small-T dispatch.
        kernel_calls: list[int] = []

        def _mock_pack(w, s):
            return w.clone(), s.clone()

        def _mock_bmm(x, pw, ps, out):
            kernel_calls.append(int(x.size(0)))
            w_bf16 = (
                pw.float().unflatten(1, (-1, 32)).unflatten(3, (-1, 32))
                * ps.float().unsqueeze(2).unsqueeze(4)
            ).flatten(3, 4).flatten(1, 2).transpose(-1, -2).bfloat16()
            torch.bmm(x.transpose(0, 1), w_bf16, out=out.transpose(0, 1))
            return out

        _mock_bmm._allow_cpu = True
        fake_mod = types.ModuleType('lmdeploy.pytorch.kernels.cuda.v41_mxfp8_gemv')
        fake_mod.pack_wo_a_mxfp8 = _mock_pack
        fake_mod.v41_wo_a_fp8_bmm = _mock_bmm
        fake_mod.V41_WO_A_FP8_MAX_TOKENS = 4
        monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.kernels.cuda.v41_mxfp8_gemv', fake_mod)

        wo_a.update_weights()
        assert wo_a._packed_fp8_weight is not None and wo_a._packed_fp8_scale is not None
        pw_ptr = wo_a._packed_fp8_weight.data_ptr()
        ps_ptr = wo_a._packed_fp8_scale.data_ptr()

        # Online reload + update_weights must reuse packed storage addresses (CUDA graph pointer stability!).
        w_fp8_2 = torch.randn((wo_out, wo_in), dtype=torch.float32).clamp(-4, 4).to(torch.float8_e4m3fn)
        model.load_weights([
            ('layers.0.attn.wo_a.weight', w_fp8_2),
            ('layers.0.attn.wo_a.scale', s_e8m0),
        ])
        wo_a.update_weights()
        assert wo_a._packed_fp8_weight.data_ptr() == pw_ptr
        assert wo_a._packed_fp8_scale.data_ptr() == ps_ptr

        # T=3 <= 4 dispatches to FP8 kernel and matches BF16 reference; T=5 > 4 falls back to BF16 BMM.
        x_small = torch.randn((3, cfg.o_groups, wo_in), dtype=torch.bfloat16)
        out_fp8 = torch.empty((3, cfg.o_groups, cfg.o_lora_rank), dtype=torch.bfloat16)
        wo_a(x_small, out_fp8)
        assert kernel_calls == [3]
        out_ref = torch.empty_like(out_fp8)
        torch.bmm(x_small.transpose(0, 1), wo_a.weight, out=out_ref.transpose(0, 1))
        assert torch.allclose(out_fp8.float(), out_ref.float(), atol=1e-2, rtol=1e-2)

        x_big = torch.randn((5, cfg.o_groups, wo_in), dtype=torch.bfloat16)
        out_big = torch.empty((5, cfg.o_groups, cfg.o_lora_rank), dtype=torch.bfloat16)
        wo_a(x_big, out_big)
        assert kernel_calls == [3]  # did not call FP8 small-T kernel for T=5

        # Sleep(2) clears FP8 state; dense BF16 load also clears FP8 state.
        wo_a.on_sleep(2)
        assert not wo_a.has_canonical_fp8 and wo_a._packed_fp8_weight is None
        model.load_weights([
            ('layers.0.attn.wo_a.weight', w_fp8_2),
            ('layers.0.attn.wo_a.scale', s_e8m0),
        ])
        assert wo_a.has_canonical_fp8
        model.load_weights([('layers.0.attn.wo_a.weight', torch.zeros((wo_out, wo_in), dtype=torch.bfloat16))])
        assert not wo_a.has_canonical_fp8

    def test_phase2_commit_spec_state_rollback_and_wraparound(self, monkeypatch):
        """Phase 2: snapshot_spec_state & commit_spec_state rollback (ring wrap-around, r2 parity, engram, slot<0)."""
        from lmdeploy.pytorch.consts import (
            V4_PACKED_TOKEN_DIM,
            V41_COMPRESS_STATE_R2_CACHE_NAME,
            V41_ENGRAM_HISTORY_CACHE_NAME,
            V41_WINDOW_KV_CACHE_NAME,
        )
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=6, quantized=False)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=True)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')

        win_size = cfg.sliding_window  # 128
        num_slots = 4
        head_dim = cfg.head_dim
        r2_lid = model._r2_source_layer_ids()[0]

        def _make_caches():
            win = torch.randint(1, 200, (6, num_slots, win_size, V4_PACKED_TOKEN_DIM), dtype=torch.uint8).view(
                torch.float8_e4m3fn
            )
            r2 = torch.randn((1, num_slots, 2, 2, head_dim), dtype=torch.float32)
            eng = torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32], [-1, -1, -1]], dtype=torch.int32)
            return {
                V41_WINDOW_KV_CACHE_NAME: win,
                V41_COMPRESS_STATE_R2_CACHE_NAME: {r2_lid: r2[0]},
                V41_ENGRAM_HISTORY_CACHE_NAME: {0: eng},
            }

        def _split_win_u8(w_layer: torch.Tensor):
            u8 = w_layer.view(torch.uint8).reshape(num_slots, win_size * V4_PACKED_TOKEN_DIM)
            return u8[:, : win_size * 576].view(num_slots, win_size, 576), u8[:, win_size * 576 :].view(
                num_slots, win_size, 8
            )

        # Batch of 2 real slots (0 and 2) + 1 padded slot (-1).
        # Slot 0: h=126 (ring wrap-around across 128 -> ring positions 126, 127, 0, 1!), q=4.
        # Slot 2: h=10 (even), q=4 (tests r2 even/odd rollback when a=1!).
        state_offsets = torch.tensor([0, 2, -1], dtype=torch.long)
        history_lengths = torch.tensor([126, 10, 0], dtype=torch.long)
        seq_length = torch.tensor([4, 4, 4], dtype=torch.long)
        verify_comp = torch.tensor([100, 101, 102, 103, 200, 201, 202, 203, 0, 0, 0, 0], dtype=torch.int32)
        verify_r2_kv = torch.arange(12 * head_dim, dtype=torch.float32).view(12, head_dim)
        verify_r2_sc = verify_r2_kv + 0.5

        for acc0, acc2 in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4)):
            caches = _make_caches()
            pre_win_full = caches[V41_WINDOW_KV_CACHE_NAME].clone()
            pre_r2_full = caches[V41_COMPRESS_STATE_R2_CACHE_NAME][r2_lid].clone()
            pre_eng_full = caches[V41_ENGRAM_HISTORY_CACHE_NAME][0].clone()
            snap = model.snapshot_spec_state(caches, state_offsets)

            # Simulate verify forward mutating all 4 verify positions in window, r2, and engram.
            for lid in range(6):
                vals, scales = _split_win_u8(caches[V41_WINDOW_KV_CACHE_NAME][lid])
                for b_idx, (slot, h) in enumerate(((0, 126), (2, 10))):
                    for j in range(4):
                        rp = (h + j) % win_size
                        vals[slot, rp].fill_(210 + b_idx * 10 + j)
                        scales[slot, rp].fill_(240 + b_idx * 4 + j)
            # r2 after verify [126,127,128,129] -> even=128 (tok 2), odd=129 (tok 3); [10,11,12,13] -> even=12, odd=13
            r2_c = caches[V41_COMPRESS_STATE_R2_CACHE_NAME][r2_lid]
            r2_c[0, 0, 0].copy_(verify_r2_kv[2])
            r2_c[0, 1, 0].copy_(verify_r2_sc[2])
            r2_c[0, 0, 1].copy_(verify_r2_kv[3])
            r2_c[0, 1, 1].copy_(verify_r2_sc[3])
            r2_c[2, 0, 0].copy_(verify_r2_kv[6])
            r2_c[2, 1, 0].copy_(verify_r2_sc[6])
            r2_c[2, 0, 1].copy_(verify_r2_kv[7])
            r2_c[2, 1, 1].copy_(verify_r2_sc[7])
            eng_c = caches[V41_ENGRAM_HISTORY_CACHE_NAME][0]
            eng_c[0].copy_(verify_comp[1:4])
            eng_c[2].copy_(verify_comp[5:8])

            post_win_full = caches[V41_WINDOW_KV_CACHE_NAME].clone()
            model.commit_spec_state(
                caches,
                state_offsets,
                history_lengths,
                seq_length,
                torch.tensor([acc0, acc2, 0], dtype=torch.long),
                snapshot=snap,
                verify_compressed_ids=verify_comp,
                verify_r2_states={r2_lid: (verify_r2_kv, verify_r2_sc)},
            )

            # Check padded/untouched slots 1 & 3 are completely untouched (bitwise via uint8)!
            assert torch.equal(
                caches[V41_WINDOW_KV_CACHE_NAME][:, 1].view(torch.uint8),
                pre_win_full[:, 1].view(torch.uint8),
            )
            assert torch.equal(
                caches[V41_WINDOW_KV_CACHE_NAME][:, 3].view(torch.uint8),
                pre_win_full[:, 3].view(torch.uint8),
            )
            assert torch.equal(eng_c[1], pre_eng_full[1]) and torch.equal(eng_c[3], pre_eng_full[3])

            # Check split [W*576 | W*8] ring wrap-around for slot 0 (h=126 -> 126,127,0,1) & slot 2 (h=10).
            for lid in range(6):
                cur_v, cur_s = _split_win_u8(caches[V41_WINDOW_KV_CACHE_NAME][lid])
                pre_v, pre_s = _split_win_u8(pre_win_full[lid])
                post_v, post_s = _split_win_u8(post_win_full[lid])
                for slot, h, acc in ((0, 126, acc0), (2, 10, acc2)):
                    for j in range(4):
                        rp = (h + j) % win_size
                        if j < acc:
                            assert torch.equal(cur_v[slot, rp], post_v[slot, rp])
                            assert torch.equal(cur_s[slot, rp], post_s[slot, rp])
                        else:
                            assert torch.equal(cur_v[slot, rp], pre_v[slot, rp])
                            assert torch.equal(cur_s[slot, rp], pre_s[slot, rp])

            # Check r2 parity rollback for slot 2 (h=10, q=4).
            if acc2 == 0:
                assert torch.equal(r2_c[2], pre_r2_full[2])
            elif acc2 == 1:
                assert torch.equal(r2_c[2, 0, 0], verify_r2_kv[4])  # pos 10 (even)
                assert torch.equal(r2_c[2, 1, 0], verify_r2_sc[4])
                assert torch.equal(r2_c[2, :, 1], pre_r2_full[2, :, 1])  # last odd=9 < h=10 -> pre snap
            elif acc2 == 2:
                assert torch.equal(r2_c[2, 0, 0], verify_r2_kv[4])  # pos 10
                assert torch.equal(r2_c[2, 0, 1], verify_r2_kv[5])  # pos 11
            elif acc2 == 3:
                assert torch.equal(r2_c[2, 0, 0], verify_r2_kv[6])  # pos 12
                assert torch.equal(r2_c[2, 0, 1], verify_r2_kv[5])  # pos 11
            elif acc2 == 4:
                assert torch.equal(r2_c[2, 0, 0], verify_r2_kv[6])  # pos 12
                assert torch.equal(r2_c[2, 0, 1], verify_r2_kv[7])  # pos 13

            # Check engram history rollback.
            exp_eng0 = torch.cat([pre_eng_full[0], verify_comp[:acc0]])[-3:]
            exp_eng2 = torch.cat([pre_eng_full[2], verify_comp[4 : 4 + acc2]])[-3:]
            assert torch.equal(eng_c[0], exp_eng0)
            assert torch.equal(eng_c[2], exp_eng2)

        # The cached attention backend owns both transaction hooks.
        delegated: list[tuple[tuple, dict]] = []
        sentinel_tx = object()

        def _fake_begin(*a, **kw):
            delegated.append((a, kw))
            return sentinel_tx

        def _fake_commit(acc_lens, tx, **kw):
            delegated.append(((acc_lens, tx), kw))

        monkeypatch.setattr(model._attn_impl, 'supports_spec_transaction', lambda slots: True)
        monkeypatch.setattr(model._attn_impl, 'begin_spec_transaction', _fake_begin)
        monkeypatch.setattr(model._attn_impl, 'commit_spec_state', _fake_commit)
        stacked_caches = {
            V41_WINDOW_KV_CACHE_NAME: torch.zeros(
                (6, num_slots, win_size, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn
            ),
            V41_COMPRESS_STATE_R2_CACHE_NAME: torch.zeros((1, num_slots, 2, 2, head_dim), dtype=torch.float32),
            V41_ENGRAM_HISTORY_CACHE_NAME: torch.full((num_slots, 3), -1, dtype=torch.int32),
        }
        tx = model.snapshot_spec_state(
            stacked_caches, state_offsets, history_lengths=history_lengths, seq_length=seq_length, max_q_seqlen=4
        )
        assert tx is sentinel_tx and len(delegated) == 1
        acc_t = torch.tensor([1, 2, 0], dtype=torch.long)
        model.commit_spec_state(stacked_caches, state_offsets, history_lengths, seq_length, acc_t, snapshot=tx)
        assert len(delegated) == 2 and delegated[1][0][1] is sentinel_tx
        assert delegated[1][1]['window_state_fp8'] is stacked_caches[V41_WINDOW_KV_CACHE_NAME]
        assert delegated[1][1]['r2_state'] is stacked_caches[V41_COMPRESS_STATE_R2_CACHE_NAME]
        assert delegated[1][1]['engram_history'] is stacked_caches[V41_ENGRAM_HISTORY_CACHE_NAME]

    def test_phase2_get_outputs_cudagraph_slices_aux_hidden_states(self):
        """Phase 2: get_outputs_cudagraph slices hidden_states, all_routed_experts, and aux_hidden_states."""
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=2, quantized=False)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=True)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')
        bufs = {
            'hidden_states': torch.arange(8 * 16, dtype=torch.bfloat16).view(1, 8, 16),
            'aux_hidden_states': torch.arange(8 * 48, dtype=torch.bfloat16).view(1, 8, 48),
            'all_routed_experts': torch.arange(8 * 2 * 2, dtype=torch.int32).to(torch.uint16).view(8, 2, 2),
        }
        out = model.get_outputs_cudagraph(bufs, torch.zeros((1, 3), dtype=torch.long))
        assert out['hidden_states'].shape == (1, 3, 16)
        assert out['aux_hidden_states'].shape == (1, 3, 48)
        assert out['all_routed_experts'].shape == (3, 2, 2)
        assert torch.equal(out['aux_hidden_states'], bufs['aux_hidden_states'][:, :3])

    @pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
    def test_phase2_late_aux_hidden_states_parity_replay_and_tail_cudagraph(self, monkeypatch):
        """Phase 2: late aux_hidden_states [2, 3] parity vs manual pre-layer h.mean(dim=2), replay, & tail CG."""
        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.model_inputs import SpecModelBuildContext

        device = torch.device('cuda')
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[])
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=False)
        bm_ctx.spec_model_ctx = SpecModelBuildContext(target_aux_hidden_state_layers=(2, 3))
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device=device)
        torch.manual_seed(99)
        for name, param in model.named_parameters():
            if 'norm' in name:
                param.data.fill_(1.0)
            elif 'hc_' in name and 'base' in name:
                param.data.zero_()
            elif 'hc_' in name and 'scale' in name:
                param.data.fill_(0.05)
            elif name.endswith('.scale'):
                param.data.view(torch.uint8).fill_(124)
            elif param.dtype in (torch.bfloat16, torch.float16, torch.float32):
                param.data.normal_(0, 0.02)
            else:
                param.data.view(torch.uint8).fill_(0x21)
        model.process_weights_after_loading()

        # Verify pre-layer h.mean(dim=2) hook matches aux_hidden_states exactly on non-replay forward.
        q_len = 200
        toks = [i % 240 + 5 for i in range(q_len)]
        captured_pre: dict[int, torch.Tensor] = {}

        orig_l2_fwd = model.layers[2].forward
        orig_l3_fwd = model.layers[3].forward

        def _wrap_fwd(lid, fn):
            def _inner(x, *a, **k):
                captured_pre[lid] = x.mean(dim=2).clone()
                return fn(x, *a, **k)
            return _inner

        alloc_caches = TestDeepseekV41TinyForward()._allocate_caches
        st_ref, bc_ref = alloc_caches(model, cfg, device, num_blocks=8, num_slots=2)
        ctx_ref, kw_ref = _make_batch_step(toks, [q_len], [q_len], [0], [[1, 2, 3, 4]], st_ref, bc_ref, device,
                                           is_decoding=False, num_gpu_blocks=8)
        monkeypatch.setattr(envs, 'v41_decoder_replay', False)
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
        with monkeypatch.context() as mp:
            mp.setattr(model.layers[2], 'forward', _wrap_fwd(2, orig_l2_fwd))
            mp.setattr(model.layers[3], 'forward', _wrap_fwd(3, orig_l3_fwd))
            with torch.inference_mode(), ctx_mgr.context(ctx_ref):
                out_ref = model(**kw_ref)
        assert isinstance(out_ref, dict) and 'aux_hidden_states' in out_ref
        exp_aux = torch.cat([captured_pre[2], captured_pre[3]], dim=-1)
        assert torch.equal(out_ref['aux_hidden_states'], exp_aux)

        # Replay (cut=2) with late aux layers (2, 3) matches tail [-128:] of hidden_states & aux_hidden_states!
        st_rep, bc_rep = alloc_caches(model, cfg, device, num_blocks=8, num_slots=2)
        ctx_rep, kw_rep = _make_batch_step(toks, [q_len], [q_len], [0], [[1, 2, 3, 4]], st_rep, bc_rep, device,
                                           is_decoding=False, num_gpu_blocks=8)
        monkeypatch.setattr(envs, 'v41_decoder_replay', True)
        monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)
        with torch.inference_mode(), ctx_mgr.context(ctx_rep):
            out_rep = model(**kw_rep)
        assert out_rep['aux_hidden_states'].shape == out_ref['aux_hidden_states'].shape
        assert (out_rep['aux_hidden_states'][0, : q_len - 128] == 0).all()
        cos_h = F.cosine_similarity(
            out_rep['hidden_states'][0, -128:].float(), out_ref['hidden_states'][0, -128:].float(), dim=-1
        )
        cos_aux = F.cosine_similarity(
            out_rep['aux_hidden_states'][0, -128:].float(), out_ref['aux_hidden_states'][0, -128:].float(), dim=-1
        )
        assert float(cos_h.min()) > 0.999, f'replay hidden cos={cos_h.min()}'
        assert float(cos_aux.min()) > 0.999, f'replay aux cos={cos_aux.min()}'

        monkeypatch.setenv('LMDEPLOY_V41_REPLAY_CG_LIVE_CAPTURE', '1')
        # Opt-in replay tail CUDA graph: warmup(1) -> capture(2) -> replay(3) + clear on sleep(1).
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', True)
        st_cg, bc_cg = alloc_caches(model, cfg, device, num_blocks=8, num_slots=2)
        for step_idx in range(3):
            step_toks = [(i + step_idx * 7) % 240 + 5 for i in range(q_len)]
            ctx_cg, kw_cg = _make_batch_step(step_toks, [q_len], [q_len], [0], [[1, 2, 3, 4]], st_cg, bc_cg, device,
                                             is_decoding=False, num_gpu_blocks=8)
            with torch.inference_mode(), ctx_mgr.context(ctx_cg):
                out_cg = model(**kw_cg)
            if step_idx == 0:
                assert len(model._replay_tail_graphs) == 0
            else:
                assert len(model._replay_tail_graphs) == 1
                # Compare step 2 graph replay against fresh eager replay on identical tokens.
                if step_idx == 2:
                    st_e, bc_e = alloc_caches(model, cfg, device, num_blocks=8, num_slots=2)
                    ctx_e, kw_e = _make_batch_step(step_toks, [q_len], [q_len], [0], [[1, 2, 3, 4]], st_e, bc_e,
                                                   device, is_decoding=False, num_gpu_blocks=8)
                    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
                    with torch.inference_mode(), ctx_mgr.context(ctx_e):
                        out_e = model(**kw_e)
                    cos_cg_h = F.cosine_similarity(
                        out_cg['hidden_states'][0, -128:].float(), out_e['hidden_states'][0, -128:].float(), dim=-1
                    )
                    cos_cg_a = F.cosine_similarity(
                        out_cg['aux_hidden_states'][0, -128:].float(),
                        out_e['aux_hidden_states'][0, -128:].float(),
                        dim=-1,
                    )
                    assert float(cos_cg_h.min()) > 0.999
                    assert float(cos_cg_a.min()) > 0.999
        model.on_sleep(1)
        assert len(model._replay_tail_graphs) == 0

    def test_phase2_dp_aware_decoder_replay_two_rank_gloo(self, tmp_path):
        """Phase 2: 2-rank Gloo DP-aware decoder replay agreement (heterogeneous, dummy, decode, require_all_logits)."""
        import multiprocessing as mp

        if not torch.distributed.is_gloo_available():
            pytest.skip('Requires torch.distributed gloo')
        rendezvous = (tmp_path / 'replay-init').as_uri()
        ctx = mp.get_context('spawn')
        q = ctx.Queue()
        procs = [ctx.Process(target=_two_rank_dp_replay_worker, args=(r, rendezvous, q)) for r in range(2)]
        for p in procs:
            p.start()
        res = sorted((q.get(timeout=60) for _ in range(2)), key=lambda d: d['rank'])
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0
        assert all(r['ok'] for r in res), res


def _two_rank_dp_replay_worker(rank: int, rendezvous: str, out_q):
    from types import SimpleNamespace

    import torch.distributed as dist

    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
    from lmdeploy.pytorch.model_inputs import DPMeta, StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
    from lmdeploy.pytorch.models.patch import build_model_context

    try:
        dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[])
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=False)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')
        envs.v41_decoder_replay = True
        envs.v41_decoder_replay_min_dropped = 64

        sentinel_meta = object()
        orig_build_replay = V41AttentionMetadata.build_replay
        V41AttentionMetadata.build_replay = classmethod(lambda cls, *a, **k: sentinel_meta)
        try:
            def _mk_ctx(q_len: int, *, is_decoding: bool = False, is_dummy: bool = False,
                        require_all_logits: bool = False, dp_is_decoding: bool = False, orig_counts=(200, 1)):
                dp_meta = DPMeta(
                    tp_sizes=[q_len],
                    moe_tp_sizes=[q_len],
                    dp_is_decoding=dp_is_decoding,
                    dp_token_counts=orig_counts,
                )
                meta = SimpleNamespace(
                    is_decoding=is_decoding,
                    q_seqlens=torch.tensor([q_len], dtype=torch.int32),
                    kv_seqlens=torch.tensor([q_len], dtype=torch.int32),
                    max_q_seqlen=q_len,
                    sum_q_seqlen=q_len,
                )
                ctx = SimpleNamespace(
                    dp_meta=dp_meta,
                    is_decoding=is_decoding,
                    is_dummy=is_dummy,
                    require_all_logits=require_all_logits,
                    has_logits_indices=False,
                    is_chunk=False,
                    is_last_chunk=True,
                    enable_microbatch=False,
                    cache_config=SimpleNamespace(enable_prefix_caching=False, kv_transfer_config=None),
                    global_is_decoding=lambda: dp_is_decoding,
                )
                return ctx, meta, torch.tensor([0], dtype=torch.long)

            # Case 1: Rank 0 trims 200->128, Rank 1 is dummy (1 token).
            c1, m1, s1 = _mk_ctx(200 if rank == 0 else 1, is_dummy=(rank == 1), orig_counts=(200, 1))
            p1 = model._build_decoder_replay_plan(c1, m1, s1, 1, num_tokens=(200 if rank == 0 else 1))
            assert p1 is not None and p1.cut == 2 and p1.dp_updates is not None
            assert p1.dp_updates.dp_token_counts == (128, 1) and p1.dp_updates.replay_max_tokens == 128
            assert (p1.rows is not None and p1.rows.numel() == 128) if rank == 0 else (p1.rows is None)
            saved = model._apply_dp_replay_updates(p1.dp_updates)
            assert c1.dp_meta.dp_token_counts == (128, 1) and c1.dp_meta.replay_max_tokens == 128
            model._restore_dp_replay_updates(p1.dp_updates, saved)
            assert c1.dp_meta.dp_token_counts == (200, 1) and not hasattr(c1.dp_meta, 'replay_max_tokens')

            # Case 2: Rank 0 trims 200->128, Rank 1 has require_all_logits=True (stays 200 untrimmed).
            c2, m2, s2 = _mk_ctx(200, require_all_logits=(rank == 1), orig_counts=(200, 200))
            p2 = model._build_decoder_replay_plan(c2, m2, s2, 1, num_tokens=200)
            assert p2 is not None and p2.dp_updates is not None
            assert p2.dp_updates.dp_token_counts == (128, 200) and p2.dp_updates.replay_max_tokens == 200
            assert (p2.rows is not None) if rank == 0 else (p2.rows is None)

            # Case 3: Mixed prefill (rank 0) + decode (rank 1) with dp_is_decoding=False.
            c3, m3, s3 = _mk_ctx(200 if rank == 0 else 4, is_decoding=(rank == 1), orig_counts=(200, 4))
            p3 = model._build_decoder_replay_plan(c3, m3, s3, 1, num_tokens=(200 if rank == 0 else 4))
            assert p3 is not None and p3.dp_updates is not None
            assert p3.dp_updates.dp_token_counts == (128, 4)
            assert (p3.rows is not None) if rank == 0 else (p3.rows is None)

            # Case 4: Global decode (dp_is_decoding=True) returns None immediately with zero collectives.
            c4, m4, s4 = _mk_ctx(1, is_decoding=True, dp_is_decoding=True, orig_counts=(1, 1))
            assert model._build_decoder_replay_plan(c4, m4, s4, 1, num_tokens=1) is None

            dist.barrier()
            out_q.put({'rank': rank, 'ok': True})
        finally:
            V41AttentionMetadata.build_replay = orig_build_replay
    except Exception as exc:
        import traceback
        out_q.put({'rank': rank, 'ok': False, 'err': f'{exc}\n{traceback.format_exc()}'})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestDeepseekV41TurboHotfixes:
    """Unit & GPU parity tests for Stack-1 Turbo Hotfix Sprint (P0-1..P1 +
    #312/#313)."""

    def test_turbo_prefix_cache_env_overrides_and_auto_flashinfer_policy(self, monkeypatch):
        """P0-1 + P0-4: prefix-cache env overrides, auto FlashInfer AR policy,
        and replicated embed."""
        import importlib.util
        import pickle
        from types import SimpleNamespace

        from transformers import LlamaConfig

        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.backends.cuda.comm import policy as comm_policy
        from lmdeploy.pytorch.config import CacheConfig, DistConfig, ModelConfig
        from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])

        monkeypatch.setenv('LMDEPLOY_V41_SWA_RECOVERY_POLICY', 'exact')
        if not HAS_CUDA:
            monkeypatch.setattr('lmdeploy.pytorch.config.is_bf16_supported', lambda device: True)
        # P0-1 env overrides for prefill_save_last_only=0 and prefill_save_alignment=1024.
        monkeypatch.setenv('LMDEPLOY_V41_PREFILL_SAVE_LAST_ONLY', '0')
        monkeypatch.setenv('LMDEPLOY_V41_PREFILL_SAVE_ALIGNMENT', '1024')
        monkeypatch.setenv('LMDEPLOY_V41_PREFIX_CACHE_STATE_BUDGET', '2048')
        mcfg = DeepseekV41ModelConfigBuilder.build(cfg, tp=1)
        ccfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1)
        ccfg.enable_prefix_caching = True
        mcfg.update_cache_config_func(ccfg)
        assert ccfg.prefix_cache_state_budget == 2048
        assert ccfg.prefill_save_last_only is False
        assert ccfg.prefill_save_alignment == 1024

        # Prefix caching OFF leaves alignment/last_only untouched.
        ccfg_off = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1)
        ccfg_off.enable_prefix_caching = False
        mcfg.update_cache_config_func(ccfg_off)
        assert ccfg_off.prefix_cache_state_budget == 0
        assert ccfg_off.prefill_save_last_only is False
        assert ccfg_off.prefill_save_alignment == 1024

        # P0-4: Auto FlashInferAllReduce on TP8 (and replicated TP=EP=8), respecting explicit =0 and deterministic.
        monkeypatch.delenv('LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE', raising=False)
        monkeypatch.setattr(envs, 'enable_flashinfer_allreduce', False)
        monkeypatch.setattr(envs, 'enable_symm_mem_allreduce', False)
        monkeypatch.setattr(envs, 'enable_symm_mem_lmhead', False)
        monkeypatch.setattr(importlib.util, 'find_spec', lambda name: object() if name == 'flashinfer' else None)

        dc_tp8 = DistConfig(tp=8, dp=1, ep=1)
        DeepseekV41ModelConfigBuilder.build(cfg, tp=8, dist_config=dc_tp8, device_type='cuda')
        assert getattr(dc_tp8, '_v41_auto_flashinfer_allreduce', False) is True
        assert comm_policy.get_cuda_communication_policy(dc_tp8, 'tp') == (True, False, False)
        assert comm_policy.requires_cuda_peer_visibility(dc_tp8, 'default') is True

        # Explicit LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE=0 overrides auto-enable.
        monkeypatch.setenv('LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE', '0')
        assert comm_policy.get_cuda_communication_policy(dc_tp8, 'tp') == (False, False, False)
        dc_tp8_off = DistConfig(tp=8, dp=1, ep=1)
        DeepseekV41ModelConfigBuilder.build(cfg, tp=8, dist_config=dc_tp8_off, device_type='cuda')
        assert getattr(dc_tp8_off, '_v41_auto_flashinfer_allreduce', False) is False
        monkeypatch.delenv('LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE', raising=False)

        # Deterministic mode disables auto FlashInferAllReduce.
        dc_det = SimpleNamespace(
            attn_tp=8, moe_tp=8, dcp=1, dp=1, ep=1,
            enable_microbatch=False, communication_backend='nccl',
            enable_deterministic=True, _v41_auto_flashinfer_allreduce=True,
        )
        assert comm_policy.get_cuda_communication_policy(dc_det, 'tp') is None

        # Non-V4.1 DistConfig remains completely unchanged.
        dc_other = DistConfig(tp=8, dp=1, ep=1)
        assert comm_policy.get_cuda_communication_policy(dc_other, 'tp') == (False, False, False)

        # #335 end-to-end: ModelConfig.from_hf_config (default device_type='auto') forwards dist_config.
        cfg_tp8 = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])
        cfg_tp8.num_attention_heads = 64
        cfg_tp8.text_config.num_attention_heads = 64
        if not HAS_CUDA:
            # Exercise communication policy on CPU without probing the host GPU.
            monkeypatch.setattr('lmdeploy.pytorch.config.is_bf16_supported', lambda device: device == 'auto')
        dc_e2e = DistConfig(tp=8, dp=1, ep=1)
        ModelConfig.from_hf_config(cfg_tp8, dist_config=dc_e2e)
        assert getattr(dc_e2e, '_v41_auto_flashinfer_allreduce', False) is True
        assert getattr(pickle.loads(pickle.dumps(dc_e2e)), '_v41_auto_flashinfer_allreduce', False) is True
        assert comm_policy.get_cuda_communication_policy(dc_e2e, 'tp') == (True, False, False)
        assert comm_policy.requires_cuda_peer_visibility(dc_e2e, 'default') is True

        # Non-CUDA device_type stays disabled through ModelConfig.from_hf_config.
        dc_cpu = DistConfig(tp=8, dp=1, ep=1)
        ModelConfig.from_hf_config(cfg_tp8, dist_config=dc_cpu, device_type='cpu')
        assert getattr(dc_cpu, '_v41_auto_flashinfer_allreduce', False) is False
        assert comm_policy.get_cuda_communication_policy(dc_cpu, 'tp') == (False, False, False)

        # Explicit LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE=0 overrides through ModelConfig.from_hf_config.
        monkeypatch.setenv('LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE', '0')
        dc_e2e_off = DistConfig(tp=8, dp=1, ep=1)
        ModelConfig.from_hf_config(cfg_tp8, dist_config=dc_e2e_off)
        assert getattr(dc_e2e_off, '_v41_auto_flashinfer_allreduce', False) is False
        assert comm_policy.get_cuda_communication_policy(dc_e2e_off, 'tp') == (False, False, False)
        monkeypatch.delenv('LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE', raising=False)

        # Non-V4.1 HF config through ModelConfig.from_hf_config leaves auto FlashInfer AR disabled.
        llama_cfg = LlamaConfig(
            vocab_size=1024,
            hidden_size=512,
            intermediate_size=1024,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=8,
            architectures=['LlamaForCausalLM'],
        )
        dc_llama = DistConfig(tp=8, dp=1, ep=1)
        ModelConfig.from_hf_config(llama_cfg, dist_config=dc_llama)
        assert getattr(dc_llama, '_v41_auto_flashinfer_allreduce', False) is False
        assert comm_policy.get_cuda_communication_policy(dc_llama, 'tp') == (False, False, False)

        # P0-4: Replicated embed (is_tp=False) when tie_word_embeddings=False; is_tp=True when tied.
        cfg_untied = _make_tiny_v41_config(num_layers=4, quantized=False)
        cfg_untied.tie_word_embeddings = False
        bm_ctx = _build_ctx_for_config(cfg_untied, enable_return_routed_experts=False)
        with build_model_context(bm_ctx):
            m_untied = DeepseekV41ForCausalLM(
                cfg_untied, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu'
            )
        assert m_untied.embed.is_tp is False

        cfg_tied = _make_tiny_v41_config(num_layers=4, quantized=False)
        cfg_tied.tie_word_embeddings = True
        bm_ctx_t = _build_ctx_for_config(cfg_tied, enable_return_routed_experts=False)
        with build_model_context(bm_ctx_t):
            m_tied = DeepseekV41ForCausalLM(cfg_tied, StepContextManager(bm_ctx_t), dtype=torch.bfloat16, device='cpu')
        assert m_tied.embed.is_tp is True

    def test_turbo_warmup_hooks_do_not_specialize_and_pregraph_prep(self, monkeypatch):
        """P0-3 + P1 + #312: Engram do_not_specialize, warmup hooks, cached
        StepContext ops, CG zero-fill."""
        import os
        from types import SimpleNamespace

        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.backends.cuda.attention import v41 as v41_attention
        from lmdeploy.pytorch.kernels.cuda import v41_engram, v41_indexer, v41_router
        from lmdeploy.pytorch.model_inputs import ModelInputs, StepContext, StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.models.utils import cudagraph as cudagraph_mod
        from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta, CudaGraphMixin

        # P0-3 / Wave-3: default envs for replay (ON), replay CG (ON, guarded for NCCL TP>1), warmup_max_len=262144.
        assert envs.v41_decoder_replay is True or 'LMDEPLOY_V41_DECODER_REPLAY' in os.environ
        assert envs.v41_decoder_replay_cudagraph is True or 'LMDEPLOY_V41_DECODER_REPLAY_CUDAGRAPH' in os.environ
        assert v41_model_mod._V41_REPLAY_TAIL_GRAPH_MAX_ENTRIES == 48
        assert v41_model_mod._V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN == 262144
        assert envs.v41_cudagraph_warmup_max_len == 262144 or 'LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN' in os.environ
        for kname in (
            '_update_engram_history_kernel',
            '_engram_dequant_fp8_kernel',
            '_engram_gather_dequant_fp8_kernel',
            '_engram_gather_dequant_peer_fp8_kernel',
        ):
            kern = getattr(v41_engram, kname)
            assert len(getattr(kern, 'do_not_specialize', ())) > 0, f'{kname} missing do_not_specialize'

        # P0-3: warmup_kernels & get_extra_prefill_warmup_shapes.
        cfg = _make_tiny_v41_config(num_layers=4, quantized=False)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')
        assert model.get_extra_prefill_warmup_shapes(SimpleNamespace(max_prefill_token_num=8192)) == (
            (1, 8192),
            (1, 1536),
            (1, 32),
            (1, 24),
            (1, 16),
            (1, 8),
            (1, 4),
        )
        assert model.get_extra_prefill_warmup_shapes(SimpleNamespace(max_prefill_token_num=512)) == (
            (1, 512),
            (1, 32),
            (1, 24),
            (1, 16),
            (1, 8),
            (1, 4),
        )

        # #337: _clear_replay_tail_graphs synchronizes CUDA before releasing cached graphs.
        sync_calls: list[object] = []
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **kw: sync_calls.append((a, kw)))
        model._clear_replay_tail_graphs()
        assert sync_calls == []
        model._replay_tail_graphs[('dummy',)] = object()
        model._replay_tail_graph_seen.add(('dummy',))
        model._clear_replay_tail_graphs()
        assert len(sync_calls) == 1
        assert len(model._replay_tail_graphs) == 0 and len(model._replay_tail_graph_seen) == 0

        called: list[str] = []
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
        monkeypatch.setattr(
            v41_attention,
            'warmup_v41_attn_kernels',
            lambda dev, **kw: called.append(f'attn:{kw.get("heads")}'),
            raising=False,
        )
        monkeypatch.setattr(
            v41_router,
            'warmup_v41_router_cuda',
            lambda dev: called.append('router'),
            raising=False,
        )
        monkeypatch.setattr(
            v41_indexer, 'warmup_v41_indexer_prefill',
            lambda dev, heads: called.append(f'indexer:{heads}'))
        if not HAS_CUDA:
            monkeypatch.setattr(model, '_has_r2_layers', False)  # C2 warmup allocates real CUDA tensors.
        model.warmup_kernels(torch.device('cuda:0'))
        assert called == [f'attn:({model.layers[0].attn.n_local_heads},)', f'indexer:{model.args.index_n_heads}',
                          'router']

        # P1: StepContext cached ones & arange & non-cloning decode position_ids.
        inp = ModelInputs(
            input_ids=torch.tensor([[7, 8, 9, 10]], dtype=torch.long),
            seq_length=torch.ones(4, dtype=torch.long),
            history_lengths=torch.tensor([10, 20, 30, 40], dtype=torch.long),
            block_offsets=torch.zeros((4, 2), dtype=torch.long),
            is_decoding=True,
            num_ignored_history=torch.zeros(4, dtype=torch.long),
            max_q_seqlen=1,
            max_kv_seqlen=41,
            sum_kv_seqlen=104,
        )
        mask, pos = StepContext.get_mask_and_position_ids(inp)
        q_loc = StepContext._get_q_start_loc(inp)
        assert torch.equal(mask, torch.ones((4, 1), dtype=torch.long))
        assert torch.equal(pos, torch.tensor([[10, 20, 30, 40]], dtype=torch.long))
        assert pos.data_ptr() == inp.history_lengths.data_ptr()
        assert torch.equal(q_loc, torch.tensor([0, 1, 2, 3], dtype=torch.long))

        # P1: CudaGraphMixin exact-batch fill skips random_ and fill_(-1) while padded batch still fills tail.
        monkeypatch.setattr(cudagraph_mod, 'get_step_ctx_manager', lambda: StepContextManager())
        mixin = CudaGraphMixin()
        bufs = {
            'input_ids': torch.zeros((1, 4), dtype=torch.long),
            'position_ids': torch.zeros((1, 4), dtype=torch.long),
            'block_offsets': torch.zeros((4, 2), dtype=torch.int32),
            'qkv_lens': torch.zeros((3, 4), dtype=torch.long),
            'q_start_loc': torch.zeros(4, dtype=torch.long),
            'q_seqlens': torch.zeros(4, dtype=torch.long),
            'kv_seqlens': torch.zeros(4, dtype=torch.long),
            'cu_seqlens': torch.zeros((2, 5), dtype=torch.int32),
            'cu_seqlens_q': torch.zeros(5, dtype=torch.int32),
            'cu_seqlens_k': torch.zeros(5, dtype=torch.int32),
            'state_ids': torch.full((4,), 99, dtype=torch.int64),
        }
        bufs['q_start_loc'] = bufs['qkv_lens'][0]
        bufs['q_seqlens'] = bufs['qkv_lens'][1]
        bufs['kv_seqlens'] = bufs['qkv_lens'][2]
        bufs['cu_seqlens_q'] = bufs['cu_seqlens'][0]
        bufs['cu_seqlens_k'] = bufs['cu_seqlens'][1]
        gmeta = CudaGraphMeta(
            max_batchs=4,
            max_tokens=4,
            num_blocks=2,
            is_decoding=1,
            device=torch.device('cpu'),
            input_buffers=bufs,
            vocab_size=32,
            is_ssm=True,
        )
        attn_m = SimpleNamespace(
            block_offsets=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            q_start_loc=torch.tensor([0, 1], dtype=torch.long),
            q_seqlens=torch.tensor([1, 1], dtype=torch.long),
            kv_seqlens=torch.tensor([5, 6], dtype=torch.long),
        )
        mixin.fill_buffers_cudagraph(
            gmeta,
            torch.tensor([[11, 12]], dtype=torch.long),
            torch.tensor([[4, 5]], dtype=torch.long),
            [],
            attn_m,
            None,
            state_ids=torch.tensor([3, 7], dtype=torch.int64),
        )
        assert bufs['input_ids'][0, :2].tolist() == [11, 12]
        assert bufs['state_ids'].tolist() == [3, 7, -1, -1]

    @pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
    def test_turbo_decoder_replay_multichunk_prefix_checkpoint_and_cg_no_kv_clone(self, monkeypatch):
        """P0-2 + #312/#313: multi-chunk + prefix-cache checkpoint replay
        parity & replay-tail CG zero KV clone."""
        import torch.nn.functional as F

        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod

        device = torch.device('cuda:0')
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[])
        tiny_helper = TestDeepseekV41TinyForward()
        model, ctx_mgr = tiny_helper._init_deterministic_tiny_model(
            cfg, device, enable_return_routed_experts=False, weight_std=0.02, expert_scale_exp=118
        )
        alloc = tiny_helper._allocate_caches
        all_toks = [(i * 17) % 240 + 3 for i in range(300)]
        blocks = list(range(1, 7))

        def _run_chunk(st, bc, toks, start_pos, state_id, *, is_chunk, is_last_chunk, enable_pc, remaining=44):
            q_len = len(toks)
            kv_len = start_pos + q_len
            ctx, kw = _make_batch_step(
                toks, [q_len], [kv_len], [state_id], [blocks], st, bc, device,
                is_decoding=False, num_gpu_blocks=10,
            )
            ctx.is_chunk = is_chunk
            ctx.is_first_chunk = start_pos == 0
            ctx.is_last_chunk = is_last_chunk
            ctx.remaining_prompt_tokens = remaining
            ctx.has_state_save = False
            ctx.cache_config.enable_prefix_caching = enable_pc
            ctx.cache_config.prefill_save_alignment = 64
            with torch.inference_mode(), ctx_mgr.context(ctx):
                return model(**kw)

        # 1. Multi-chunk prefill (256 non-final + 44 final) with enable_prefix_caching=True: replay=OFF vs replay=ON.
        st_off, bc_off = alloc(model, cfg, device, num_blocks=10, num_slots=3)
        st_on, bc_on = alloc(model, cfg, device, num_blocks=10, num_slots=3)
        monkeypatch.setattr(envs, 'v41_decoder_replay', False)
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
        _run_chunk(st_off, bc_off, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)
        h_off = _run_chunk(st_off, bc_off, all_toks[256:300], 256, 1, is_chunk=True, is_last_chunk=True, enable_pc=True)

        monkeypatch.setattr(envs, 'v41_decoder_replay', True)
        monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)
        h_c1 = _run_chunk(st_on, bc_on, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)
        # Exact prefix caching (prefill_save_last_only=False) requires >= 2*window_size (256) remaining
        # so next-chunk internal checkpoints have a full 128-token SWA window; 128 and 64 keep the SWA tail.
        monkeypatch.setenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', '1')
        for remaining, keep in ((256, 1), (128, 128), (64, 128)):
            st_safe, bc_safe = alloc(model, cfg, device, num_blocks=10, num_slots=3)
            cut = model._decoder_replay_cut
            windows = st_safe._data['v41_window_kv_fp8'][cut:].view(torch.uint8)
            windows.fill_(0x5a)
            hs = _run_chunk(st_safe, bc_safe, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False,
                            enable_pc=True, remaining=remaining)
            assert not hs[0, :-keep].any() and hs[0, -keep:].isfinite().all()
            assert hs[0, -keep:].abs().sum(-1).gt(0).all()
            if keep == 1:
                assert (windows == 0x5a).all()
            else:
                assert (windows[:, 1] != 0x5a).flatten(1).any(1).all()
            for name in ('v41_compressed_kv_r1_fp8', 'v41_index_kv_r1'):
                assert torch.equal(bc_safe[name].view(torch.uint8), bc_on[name].view(torch.uint8))
        # Non-final chunk activated replay (first 128 tokens trimmed to 0).
        assert (h_c1[0, :128] == 0).all()

        # Simulate prefix-cache state checkpoint copy from slot 1 -> slot 2 at boundary 256.
        for val in st_on._data.values():
            if isinstance(val, dict):
                for t in val.values():
                    t[2].copy_(t[1])
            else:
                val[:, 2].copy_(val[:, 1])

        h_on = _run_chunk(st_on, bc_on, all_toks[256:300], 256, 1, is_chunk=True, is_last_chunk=True, enable_pc=True)
        # Cached follow-up turn restoring checkpoint slot 2 at pos 256 and running [256:300].
        h_cached = _run_chunk(
            st_on, bc_on, all_toks[256:300], 256, 2, is_chunk=False, is_last_chunk=True, enable_pc=True
        )

        # All 4 compressed KV & index-K caches + L0..L1 SWA + r2 states are bit-exact between replay=ON and replay=OFF.
        for cname in ('v41_compressed_kv_r2_fp8', 'v41_index_kv_r2',
                      'v41_compressed_kv_r1_fp8', 'v41_index_kv_r1'):
            assert torch.equal(bc_on[cname].view(torch.uint8), bc_off[cname].view(torch.uint8))
        for lid in (0, 1):
            assert torch.equal(
                st_on.layer('v41_window_kv_fp8', lid)[1].view(torch.uint8),
                st_off.layer('v41_window_kv_fp8', lid)[1].view(torch.uint8),
            )
        # Restored prefix-cache follow-up turn matches continued multi-chunk replay=ON bit-exactly.
        assert torch.equal(h_cached, h_on)
        # Final token hidden states match replay=OFF tightly (SWA bounded-replay parity).
        cos = F.cosine_similarity(h_on[0, -1:].float(), h_off[0, -1:].float(), dim=-1)
        assert float(cos.min()) > 0.995, f'multichunk replay vs off cos={cos.min()}'

        monkeypatch.setenv('LMDEPLOY_V41_REPLAY_CG_LIVE_CAPTURE', '1')
        # 2. Replay tail CUDA graph never clones main_kv / index_k into static_inputs.
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', True)
        st_cg, bc_cg = alloc(model, cfg, device, num_blocks=10, num_slots=2)
        for _ in range(2):
            _run_chunk(st_cg, bc_cg, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)
        assert len(model._replay_tail_graphs) == 1
        entry = next(iter(model._replay_tail_graphs.values()))
        assert 'main_kv' not in entry.inputs and 'index_k' not in entry.inputs

        # 3. #312 V41Gate fused hook calls try_v41_fused_gate_router when present for T<=8 BF16.
        gate = model.layers[0].ffn.gate
        x_small = torch.randn((2, cfg.hidden_size), dtype=torch.bfloat16, device=device)
        seen_gate: list[int] = []

        def _fake_fused_gate(x, w, b, **kw):
            seen_gate.append(x.size(0))
            return None  # fall back cleanly to default path

        monkeypatch.setattr(gate.router_impl, 'try_fused_gate_router', _fake_fused_gate)
        w_out, idx_out = gate(x_small)
        exp_shape = (2, cfg.num_experts_per_tok)
        assert seen_gate == [2] and w_out.shape == exp_shape and idx_out.shape == exp_shape

        # 4. #313 forward() temporarily binds padded input_ids onto context for from_step_context.
        seen_ctx_numel: list[int] = []
        orig_from_step = V41AttentionMetadata.from_step_context

        def _spy_from_step(attn_m, step_ctx, *a, **kw):
            seen_ctx_numel.append(int(step_ctx.input_ids.numel()))
            return orig_from_step(attn_m, step_ctx, *a, **kw)

        monkeypatch.setattr(
            V41AttentionMetadata,
            'from_step_context',
            classmethod(lambda cls, *a, **kw: _spy_from_step(*a, **kw)),
        )
        ctx_p, kw_p = _make_batch_step(
            all_toks[:4], [2, 2], [2, 2], [1, 1], [[1], [2]], st_cg, bc_cg, device,
            is_decoding=True, num_gpu_blocks=10,
        )
        unpadded_ids = ctx_p.input_ids[:, :2].clone()
        ctx_p.input_ids = unpadded_ids
        with torch.inference_mode(), ctx_mgr.context(ctx_p):
            model(**kw_p)
        assert seen_ctx_numel == [4]
        assert ctx_p.input_ids is unpadded_ids

        # 5. Replay-tail CG cache-rebind invalidation + no-eviction cap on shared pool.
        model._clear_replay_tail_graphs()
        monkeypatch.setattr(envs, 'v41_decoder_replay', True)
        monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', True)
        monkeypatch.setattr(v41_model_mod, '_V41_REPLAY_TAIL_GRAPH_MAX_ENTRIES', 1)
        evict_syncs: list[object] = []
        orig_sync = torch.cuda.synchronize

        def _spy_sync(dev=None):
            evict_syncs.append(dev)
            return orig_sync(dev)

        monkeypatch.setattr(torch.cuda, 'synchronize', _spy_sync)
        st_ev1, bc_ev1 = alloc(model, cfg, device, num_blocks=10, num_slots=2)
        st_ev2, bc_ev2 = alloc(model, cfg, device, num_blocks=10, num_slots=2)
        for _ in range(2):
            _run_chunk(st_ev1, bc_ev1, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)
        assert len(model._replay_tail_graphs) == 1
        first_key = next(iter(model._replay_tail_graphs))
        first_entry = model._replay_tail_graphs[first_key]
        assert first_key in model._replay_tail_graph_seen
        # Overflow shape on the SAME persistent caches stays eager without evicting first_key.
        for _ in range(2):
            _run_chunk(st_ev1, bc_ev1, all_toks[:320], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)
        assert list(model._replay_tail_graphs.keys()) == [first_key]
        assert model._replay_tail_graphs[first_key] is first_entry
        # Reallocating persistent caches without lifecycle wakeup retires the whole pool to eager
        # with ZERO live CUDA sync (even under LIVE_CAPTURE=1) so a single-rank rebind cannot diverge.
        evict_syncs.clear()
        _run_chunk(st_ev2, bc_ev2, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)
        assert len(model._replay_tail_graphs) == 0
        assert len(evict_syncs) == 0
        # After synchronized wakeup, recapture succeeds under the exact same TP-rank-invariant key.
        model.on_wakeup()
        for _ in range(2):
            _run_chunk(st_ev2, bc_ev2, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)
        assert len(model._replay_tail_graphs) == 1
        assert len(evict_syncs) >= 1
        second_key = next(iter(model._replay_tail_graphs))
        assert second_key == first_key
        assert model._replay_tail_graphs[second_key] is not first_entry
        monkeypatch.setattr(torch.cuda, 'synchronize', orig_sync)
        model._clear_replay_tail_graphs()

        # 6. #339 zero model.py CUDA stream syncs on bsz==1 cold/prefix-hit & uniform bsz==2 replay prefill.
        import warnings

        monkeypatch.setattr(envs, 'v41_decoder_replay', True)
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
        st_sync, bc_sync = alloc(model, cfg, device, num_blocks=16, num_slots=4)
        # Warm up first so JIT/lazy init doesn't distort sync count.
        _run_chunk(st_sync, bc_sync, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)

        model_sync_warnings: list[str] = []
        with warnings.catch_warnings():
            warnings.simplefilter('always')
            orig_showwarning = warnings.showwarning

            def _capture_sync(message, category, filename, lineno, file=None, line=None):
                if 'synchroniz' in str(message).lower() and filename.endswith(('deepseek_v41/model.py',
                                                                               'v41_indexer.py')):
                    model_sync_warnings.append(f'{filename}:{lineno}: {message}')
                return orig_showwarning(message, category, filename, lineno, file=file, line=line)

            warnings.showwarning = _capture_sync
            torch.cuda.set_sync_debug_mode('warn')
            try:
                # Cold bsz==1 prefill (start_pos==0, replay ON).
                _run_chunk(st_sync, bc_sync, all_toks[:256], 0, 1, is_chunk=True, is_last_chunk=False, enable_pc=True)
                # Even prefix-hit bsz==1 first-chunk prefill (start_pos==128, replay ON).
                ctx_hit, kw_hit = _make_batch_step(
                    all_toks[:256], [256], [384], [1], [[1, 2, 3, 4, 5, 6]], st_sync, bc_sync, device,
                    is_decoding=False, num_gpu_blocks=16,
                )
                ctx_hit.is_chunk = True
                ctx_hit.is_first_chunk = True
                ctx_hit.is_last_chunk = False
                ctx_hit.cache_config.enable_prefix_caching = True
                with torch.inference_mode(), ctx_mgr.context(ctx_hit):
                    model(**kw_hit)
                # Uniform bsz==2 prefill (both seqs q=256, replay ON).
                ctx_u2, kw_u2 = _make_batch_step(
                    all_toks[:256] + all_toks[:256],
                    [256, 256], [256, 256], [1, 2], [[1, 2, 3, 4], [5, 6, 7, 8]], st_sync, bc_sync, device,
                    is_decoding=False, num_gpu_blocks=16,
                )
                ctx_u2.is_chunk = True
                ctx_u2.is_first_chunk = True
                ctx_u2.is_last_chunk = False
                ctx_u2.cache_config.enable_prefix_caching = True
                with torch.inference_mode(), ctx_mgr.context(ctx_u2):
                    h_u2 = model(**kw_u2)
                assert (h_u2[0, :128] == 0).all() and (h_u2[0, 256:384] == 0).all()
            finally:
                torch.cuda.set_sync_debug_mode(0)
                warnings.showwarning = orig_showwarning
        assert model_sync_warnings == [], f'Unexpected model.py CUDA syncs: {model_sync_warnings}'

        # Verify odd bsz==1 prefix hit still raises ValueError on CPU fast path.
        ctx_odd, kw_odd = _make_batch_step(
            all_toks[:4], [4], [69], [1], [[1, 2]], st_sync, bc_sync, device,
            is_decoding=False, num_gpu_blocks=16,
        )
        ctx_odd.is_chunk = False
        ctx_odd.is_first_chunk = True
        ctx_odd.is_last_chunk = True
        ctx_odd.cache_config.enable_prefix_caching = True
        ctx_odd.swa_write_floor = torch.tensor([65], device=device)
        ctx_odd.swa_q_lengths = None
        with pytest.raises(ValueError, match='even start_pos'):
            with torch.inference_mode(), ctx_mgr.context(ctx_odd):
                model(**kw_odd)


class TestDeepseekV41Wave3InternalCheckpoint:
    """Wave-3 tests: single-forward internal checkpoint export, replay CG safety guard, bit-exact parity."""

    def test_wave3_internal_checkpoint_planning_agent_hooks_and_cg_guard(self, monkeypatch):
        """CPU tests for scheduler/chunker planning, CacheCheckpointInputs,
        agent hooks, and CG TP guard."""
        from types import SimpleNamespace

        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
        from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder
        from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
        from lmdeploy.pytorch.engine.inputs_maker import LongContextChunker
        from lmdeploy.pytorch.engine.model_agent.agent import (
            _restore_cache_checkpoint,
            _save_cache_checkpoint,
        )
        from lmdeploy.pytorch.long_context import get_long_context_chunk_limit, plan_long_context_chunk
        from lmdeploy.pytorch.messages import SequenceMeta
        from lmdeploy.pytorch.model_inputs import ModelInputs, StepContext, StepContextManager, step_ctx_manager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.paging.scheduler import Scheduler

        # 1. Config builder sets internal_prefill_checkpoint_stride=128 in exact mode (0 under bounded replay);
        #    Scheduler activates only for non-compact prefix-cached non-Store exact SSM configs.
        cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1])
        mcfg = DeepseekV41ModelConfigBuilder.build(cfg, tp=1)
        ccfg_bounded = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1,
                                   swa_recovery_policy='hot_swa_plus_bounded_replay')
        ccfg_bounded.enable_prefix_caching = True
        ccfg_bounded.states_shapes = mcfg.states_shapes
        mcfg.update_cache_config_func(ccfg_bounded)
        assert ccfg_bounded.internal_prefill_checkpoint_stride == 0

        ccfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1,
                           swa_recovery_policy='exact')
        ccfg.enable_prefix_caching = True
        ccfg.states_shapes = mcfg.states_shapes
        mcfg.update_cache_config_func(ccfg)
        assert ccfg.internal_prefill_checkpoint_stride == 128

        sched = Scheduler(SchedulerConfig(max_batches=4, max_session_len=8192), ccfg)
        assert sched.seq_meta.internal_prefill_checkpoint_stride == 128

        ccfg_off = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=4, num_gpu_blocks=16, window_size=-1)
        ccfg_off.enable_prefix_caching = False
        ccfg_off.states_shapes = mcfg.states_shapes
        mcfg.update_cache_config_func(ccfg_off)
        sched_off = Scheduler(SchedulerConfig(max_batches=4, max_session_len=8192), ccfg_off)
        assert sched_off.seq_meta.internal_prefill_checkpoint_stride == 0

        # 2. plan_long_context_chunk & LongContextChunker eliminate 2-forward tail cut for <= max_prefill.
        class _SeqStub:
            prefill_input_shift = 0

            def __init__(self, history: int, total_end: int, *, internal_stride: int = 64, align: int = 64,
                         last_only: bool = True):
                self.num_history_ids = history
                self.num_token_ids = total_end - history
                self.input_end_pos = total_end
                self._seq_meta = SequenceMeta(
                    block_size=64,
                    enable_prefix_caching=True,
                    prefill_save_alignment=align,
                    prefill_save_last_only=last_only,
                    internal_prefill_checkpoint_stride=internal_stride,
                )
                self.history_embeddings = SimpleNamespace(embeddings=())
                self.prefix_cache = SimpleNamespace(multimodal_spans=(), match_start_step=-1)
                self.history_multimodals = SimpleNamespace(multimodals={})

            def get_input_multimodals(self):
                return {}

            def get_chunk_limit_multimodals(self):
                return {}

            def is_prefix_cache_boundary_safe(self, step: int) -> bool:
                return True

        chunker = LongContextChunker(max_prefill_token_num=8192)
        for hist, total_end, exp_end, exp_ckpt, exp_last in [
            (0, 40, 40, 0, True),
            (0, 65, 65, 64, True),
            (0, 250, 250, 192, True),
            (0, 4096, 4096, 4032, True),
            (0, 8192, 8192, 8128, True),
            (2048, 2298, 2298, 2240, True),
            (2048, 2078, 2078, 0, True),
            (0, 12000, 8192, 0, False),
            (8192, 12000, 12000, 11968, True),
        ]:
            s = _SeqStub(hist, total_end, internal_stride=64)
            plan = plan_long_context_chunk(s, get_long_context_chunk_limit(s, 8192), include_multimodals=False)
            assert (plan.chunk_end, plan.checkpoint_step, plan.is_last_chunk) == (exp_end, exp_ckpt, exp_last), (
                f'case {(hist, total_end)}: got {(plan.chunk_end, plan.checkpoint_step, plan.is_last_chunk)}'
            )
            assert chunker.is_long_context(s) == (not exp_last)

        # Fallback cut when end - save_end >= 128 (e.g., align=1024, len=1500 -> save_end=1024, tail=476).
        s_wide = _SeqStub(0, 1500, internal_stride=64, align=1024)
        plan_wide = plan_long_context_chunk(s_wide, 8192, include_multimodals=False)
        assert (plan_wide.chunk_end, plan_wide.checkpoint_step, plan_wide.is_last_chunk) == (1024, 1024, False)

        # Non-internal models (internal_stride=0) keep legacy cut.
        s_legacy = _SeqStub(0, 250, internal_stride=0)
        plan_legacy = plan_long_context_chunk(s_legacy, 8192, include_multimodals=False)
        assert (plan_legacy.chunk_end, plan_legacy.is_last_chunk) == (192, False)

        # 3. CacheCheckpointInputs + agent pre-seed & post-save filtering.
        with pytest.raises(ValueError, match='must match state_save_plan length'):
            CacheCheckpointInputs(state_save_plan=((1,), (10,)), state_save_end_offsets=(4, 0))

        ci = CacheCheckpointInputs(
            state_restore_plan=((50,), (1,)),
            state_save_plan=((1, 2), (101, 102)),
            state_save_end_offsets=(44, 0),
        )
        assert ci.to_device('cpu').state_save_end_offsets == (44, 0)

        copy_log: list[tuple[tuple[int, ...], tuple[int, ...], bool]] = []
        fake_state_engine = SimpleNamespace(
            copy_slots=lambda src, dst, checkpoint_only=False: copy_log.append((src, dst, checkpoint_only))
        )
        fake_inputs = SimpleNamespace(is_dummy=False)
        _restore_cache_checkpoint(fake_inputs, ci, None, fake_state_engine)
        assert copy_log == [((50,), (1,), True), ((1,), (101,), True)]
        copy_log.clear()
        _save_cache_checkpoint(fake_inputs, ci, None, fake_state_engine)
        assert copy_log == [((2,), (102,), True)]

        # 4. ModelInputs.step clears internal save tensors; StepContext.new forwards them.
        mi = ModelInputs(
            input_ids=torch.tensor([[1, 2]], dtype=torch.long),
            seq_length=torch.tensor([1, 1], dtype=torch.long),
            history_lengths=torch.tensor([0, 0], dtype=torch.long),
            block_offsets=torch.zeros((2, 2), dtype=torch.int32),
            is_decoding=True,
            num_ignored_history=torch.zeros(2, dtype=torch.long),
            max_q_seqlen=1,
            max_kv_seqlen=1,
            sum_kv_seqlen=2,
            state_offsets=torch.tensor([1, 2], dtype=torch.long),
            state_save_dst_slots=torch.tensor([101, -1], dtype=torch.long),
            state_save_offsets=torch.tensor([64, 0], dtype=torch.long),
        )
        stepped = mi.step(torch.tensor([[3, 4]], dtype=torch.long))
        assert stepped.state_save_dst_slots is None and stepped.state_save_offsets is None
        with step_ctx_manager(StepContextManager()):
            sc = StepContext.new(mi, mcfg, ccfg)
        assert torch.equal(sc.state_save_dst_slots, mi.state_save_dst_slots)
        assert torch.equal(sc.state_save_offsets, mi.state_save_offsets)

        # 5. _can_capture_replay_tail_cudagraph safety matrix.
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', True)
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda *a, **kw: (1, 0))
        assert model._can_capture_replay_tail_cudagraph() is True

        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda *a, **kw: (8, 0))
        monkeypatch.setattr(v41_model_mod, 'get_ep_world_rank', lambda: (1, 0))
        fi_comm = SimpleNamespace(supports_fused_all_reduce_residual_rms_norm=lambda: True)
        nccl_comm = SimpleNamespace(supports_fused_all_reduce_residual_rms_norm=lambda: False)
        fi_grp = SimpleNamespace(world_size=8, communicator=fi_comm)
        nccl_grp = SimpleNamespace(world_size=8, communicator=nccl_comm)
        monkeypatch.setattr(
            v41_model_mod, 'get_dist_manager',
            lambda: SimpleNamespace(current_context=lambda: SimpleNamespace(
                attn_tp_group=fi_grp, mlp_tp_group=fi_grp, moe_tp_group=fi_grp,
            )),
        )
        assert model._can_capture_replay_tail_cudagraph() is True

        monkeypatch.setattr(
            v41_model_mod, 'get_dist_manager',
            lambda: SimpleNamespace(current_context=lambda: SimpleNamespace(
                attn_tp_group=nccl_grp, mlp_tp_group=nccl_grp, moe_tp_group=nccl_grp,
            )),
        )
        assert model._can_capture_replay_tail_cudagraph() is False

        monkeypatch.setattr(v41_model_mod, 'get_ep_world_rank', lambda: (8, 0))
        monkeypatch.setattr(
            v41_model_mod, 'get_dist_manager',
            lambda: SimpleNamespace(current_context=lambda: SimpleNamespace(
                attn_tp_group=fi_grp, mlp_tp_group=fi_grp, moe_tp_group=fi_grp,
            )),
        )
        assert model._can_capture_replay_tail_cudagraph() is False

        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda *a, **kw: (1, 0))
        assert model._can_capture_replay_tail_cudagraph() is False

        # 6. FlashInferAllReduce per-step token/byte cap (SM90 TP8: 4 MiB / 10240 B = 409 tokens).
        from lmdeploy.pytorch.backends.cuda.comm.flashinfer_allreduce import FlashInferAllReduce

        fi = FlashInferAllReduce.__new__(FlashInferAllReduce)
        fi._disabled = False
        fi._comm = object()
        fi._workspace = object()
        fi._hidden_dim = 5120
        fi._dtype = torch.bfloat16
        fi._max_size = 4 * 1024 * 1024
        fi_real_comm = SimpleNamespace(
            supports_fused_all_reduce_residual_rms_norm=lambda: True,
            _flashinfer=fi,
        )
        fi_real_grp = SimpleNamespace(world_size=8, communicator=fi_real_comm)
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', True)
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda *a, **kw: (8, 0))
        monkeypatch.setattr(v41_model_mod, 'get_ep_world_rank', lambda: (1, 0))
        monkeypatch.setattr(
            v41_model_mod, 'get_dist_manager',
            lambda: SimpleNamespace(current_context=lambda: SimpleNamespace(
                attn_tp_group=fi_real_grp, mlp_tp_group=fi_real_grp, moe_tp_group=fi_real_grp,
            )),
        )
        assert model._can_capture_replay_tail_cudagraph(num_tokens=192, hidden_dim=5120, dtype=torch.bfloat16) is True
        assert model._can_capture_replay_tail_cudagraph(num_tokens=409, hidden_dim=5120, dtype=torch.bfloat16) is True
        assert model._can_capture_replay_tail_cudagraph(num_tokens=410, hidden_dim=5120, dtype=torch.bfloat16) is False
        assert (
            model._maybe_run_replay_tail_cudagraph(
                cut=2,
                h=torch.empty((1, 410, 4, 5120), dtype=torch.bfloat16, device='meta'),
                pre_mix=torch.empty((1, 410, 4), dtype=torch.float32, device='meta'),
                pre_attn_in=torch.empty((1, 410, 5120), dtype=torch.bfloat16, device='meta'),
                v41_meta=None,  # type: ignore[arg-type]
                safe_state_ids=torch.empty((1,), dtype=torch.long, device='meta'),
                caches=None,  # type: ignore[arg-type]
                shared_state=None,  # type: ignore[arg-type]
                rotary_pos_emb_plain=None,  # type: ignore[arg-type]
                rotary_pos_emb_compress=None,  # type: ignore[arg-type]
                aux_layers=(),
                use_fused_mhc=False,
            )
            is None
        )
        assert model._can_capture_replay_tail_cudagraph(num_tokens=512, hidden_dim=5120, dtype=torch.bfloat16) is False
        assert model._can_capture_replay_tail_cudagraph(num_tokens=128, hidden_dim=5120, dtype=torch.float32) is False
        assert model._can_capture_replay_tail_cudagraph(num_tokens=128, hidden_dim=4096, dtype=torch.bfloat16) is False
        fi._disabled = True
        assert model._can_capture_replay_tail_cudagraph(num_tokens=128, hidden_dim=5120, dtype=torch.bfloat16) is False

        # 7. Chunked V41Engram.forward gating matches unchunked bit-identically (with & without image_mask).
        from lmdeploy.pytorch.models.deepseek_v41 import engram as engram_mod
        from lmdeploy.pytorch.models.deepseek_v41.engram import EngramLayout, V41Engram

        assert engram_mod._ENGRAM_GATE_CHUNK_SIZE == 2048
        torch.manual_seed(123)
        layout = EngramLayout.from_config({
            'engram_layer_ids': [1],
            'engram_max_ngram_size': 3,
            'engram_vocab_size': 64,
            'engram_n_heads': 2,
            'engram_head_dim': 32,
        })
        eng = V41Engram(
            layer_id=1,
            layer_hash_index=0,
            layout=layout,
            hidden_size=32,
            hc_mult=4,
            norm_eps=1e-20,
            quant_config=None,
            dtype=torch.bfloat16,
            device='cpu',
            placement='cpu',
        )
        eng.wkv.weight.data.normal_(0.0, 0.05)
        eng.q_weight.data.normal_(1.0, 0.1)
        eng.k_weight.data.normal_(1.0, 0.1)
        x_in = torch.randn(1, 2113, 4, 32, dtype=torch.bfloat16)
        pf_emb = torch.randn(2113, layout.n_hash_cols, layout.head_dim, dtype=torch.bfloat16)
        hash_dummy = torch.zeros(2113, layout.n_hash_cols, dtype=torch.int64)
        img_mask = (torch.arange(2113) % 7 == 0).unsqueeze(0)

        with torch.no_grad():
            out_chunked = eng(x_in, hash_dummy, image_mask=None, prefetched=pf_emb)
            out_chunked_img = eng(x_in, hash_dummy, image_mask=img_mask, prefetched=pf_emb)
            monkeypatch.setattr(engram_mod, '_ENGRAM_GATE_CHUNK_SIZE', 4096)
            out_unchunked = eng(x_in, hash_dummy, image_mask=None, prefetched=pf_emb)
            out_unchunked_img = eng(x_in, hash_dummy, image_mask=img_mask, prefetched=pf_emb)
        assert torch.equal(out_chunked, out_unchunked)
        assert torch.equal(out_chunked_img, out_unchunked_img)

        # 8. Replay-tail CG key is strictly TP-rank-invariant (zero data_ptr in key), tracks
        #    persistent cache ptr changes outside key, never evicts from a full shared pool, and
        #    skips capture above _V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN.
        from lmdeploy.pytorch.consts import (
            V41_COMPRESSED_KV_R1_CACHE_NAME,
            V41_INDEX_KV_R1_CACHE_NAME,
            V41_WINDOW_KV_CACHE_NAME,
        )
        from lmdeploy.pytorch.models.deepseek_v41.model import V41SharedStepState

        def _make_stub_meta(*, max_kv: int = 1024, sum_kv: int = 1024, sum_q: int = 128,
                            pw_n: int = 128, ps_n: int = 128):
            r1_prefill = SimpleNamespace(
                cu_seqlens_k=torch.zeros(2, dtype=torch.int32),
                flat_kv_lens=torch.tensor([max_kv], dtype=torch.int32),
                total_flat_kv_tokens=max_kv + 128,
                max_flat_kv_len=max_kv + 128,
                compress_width=max_kv,
            )
            r1_meta = SimpleNamespace(prefill=r1_prefill, index_score_meta=None)
            return SimpleNamespace(
                kv_seqlens=torch.tensor([max_kv], dtype=torch.int32),
                q_seqlens=torch.tensor([128], dtype=torch.int32),
                cu_q_seqlens=torch.tensor([0, 128], dtype=torch.int32),
                start_pos=torch.tensor([max_kv - 128], dtype=torch.long),
                block_offsets=torch.zeros((1, 16), dtype=torch.int32),
                max_q_seqlen=128,
                max_kv_seqlen=max_kv,
                sum_q_seqlen=sum_q,
                sum_kv_seqlen=sum_kv,
                cu_seqlens_k=None,
                kv_floor=torch.zeros(1, dtype=torch.long),
                write_floor=None,
                ring_storage_capacity=128,
                window_snapshot_fn=None,
                prefill_window=SimpleNamespace(
                    slot=torch.zeros(pw_n, dtype=torch.long),
                    ring_pos=torch.zeros(pw_n, dtype=torch.long),
                ),
                prefill_shared=SimpleNamespace(
                    token_seq=torch.zeros(ps_n, dtype=torch.long),
                    token_pos=torch.arange(ps_n, dtype=torch.long),
                    uncompressed_kv_lens=torch.tensor([128], dtype=torch.long),
                ),
                get_ratio_meta=lambda ratio: r1_meta,
            )

        h_stub = torch.zeros((1, 128, 4, 256), dtype=torch.bfloat16)
        pre_mix_stub = torch.zeros((1, 128, 4), dtype=torch.float32)
        pre_attn_stub = torch.zeros((1, 128, 256), dtype=torch.bfloat16)
        rot_stub = (
            torch.zeros((128, 32), dtype=torch.float32),
            torch.zeros((128, 32), dtype=torch.float32),
            torch.zeros((128, 32), dtype=torch.float32),
        )
        m_meta = _make_stub_meta()
        ss_a = V41SharedStepState(
            main_kv=torch.zeros((4, 64, 584), dtype=torch.uint8),
            index_k=torch.zeros((4, 64, 1, 132), dtype=torch.uint8),
        )
        ss_b = V41SharedStepState(
            main_kv=torch.zeros((4, 64, 584), dtype=torch.uint8),
            index_k=torch.zeros((4, 64, 1, 132), dtype=torch.uint8),
        )
        assert ss_a.main_kv.data_ptr() != ss_b.main_kv.data_ptr()
        assert ss_a.index_k.data_ptr() != ss_b.index_k.data_ptr()
        key_a = model._build_replay_tail_graph_key(
            cut=2, h=h_stub, v41_meta=m_meta, shared_state=ss_a, aux_layers=(), use_fused_mhc=False
        )
        key_b = model._build_replay_tail_graph_key(
            cut=2, h=h_stub, v41_meta=m_meta, shared_state=ss_b, aux_layers=(), use_fused_mhc=False
        )
        assert key_a is not None and key_a == key_b
        assert ss_a.main_kv.data_ptr() not in key_a and ss_a.index_k.data_ptr() not in key_a
        assert key_a != model._build_replay_tail_graph_key(
            cut=2, h=h_stub, v41_meta=_make_stub_meta(pw_n=127), shared_state=ss_a, aux_layers=(), use_fused_mhc=False
        )
        assert key_a != model._build_replay_tail_graph_key(
            cut=2, h=h_stub, v41_meta=_make_stub_meta(ps_n=127), shared_state=ss_a, aux_layers=(), use_fused_mhc=False
        )
        assert key_a != model._build_replay_tail_graph_key(
            cut=2, h=h_stub, v41_meta=_make_stub_meta(sum_q=64), shared_state=ss_a, aux_layers=(), use_fused_mhc=False
        )
        assert key_a != model._build_replay_tail_graph_key(
            cut=2,
            h=h_stub,
            v41_meta=_make_stub_meta(sum_kv=2048),
            shared_state=ss_a,
            aux_layers=(),
            use_fused_mhc=False,
        )

        # Persistent cache ptr change clears _replay_tail_graphs; full cap stays eager without eviction;
        # > _V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN returns None immediately.
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda *a, **kw: (1, 0))
        monkeypatch.setattr(v41_model_mod, '_V41_REPLAY_TAIL_GRAPH_MAX_ENTRIES', 1)
        win_a = torch.zeros((2, 128, 584), dtype=torch.uint8)
        win_b = torch.zeros((2, 128, 584), dtype=torch.uint8)
        caches_a = SimpleNamespace(
            state_cache=lambda name, lid: win_a if name == V41_WINDOW_KV_CACHE_NAME else None,
            block_caches={
                V41_COMPRESSED_KV_R1_CACHE_NAME: ss_a.main_kv,
                V41_INDEX_KV_R1_CACHE_NAME: ss_a.index_k,
            },
        )
        caches_b = SimpleNamespace(
            state_cache=lambda name, lid: win_b if name == V41_WINDOW_KV_CACHE_NAME else None,
            block_caches={
                V41_COMPRESSED_KV_R1_CACHE_NAME: ss_b.main_kv,
                V41_INDEX_KV_R1_CACHE_NAME: ss_b.index_k,
            },
        )
        model._clear_replay_tail_graphs()
        sentinel_entry = object()
        model._replay_tail_graphs[('existing_hot_key',)] = sentinel_entry  # type: ignore[assignment]
        model._replay_tail_cache_ptrs = (
            int(win_a.data_ptr()),
            int(ss_a.main_kv.data_ptr()),
            int(ss_a.index_k.data_ptr()),
            int(ss_a.main_kv.data_ptr()),
            int(ss_a.index_k.data_ptr()),
        )
        # Same persistent cache pointers + full table -> returns None without evicting sentinel_entry.
        ret_full = model._maybe_run_replay_tail_cudagraph(
            cut=2, h=h_stub, pre_mix=pre_mix_stub, pre_attn_in=pre_attn_stub, v41_meta=m_meta,
            safe_state_ids=torch.zeros(1, dtype=torch.long), caches=caches_a, shared_state=ss_a,
            rotary_pos_emb_plain=rot_stub, rotary_pos_emb_compress=rot_stub, aux_layers=(), use_fused_mhc=False,
        )
        assert ret_full is None
        assert model._replay_tail_graphs == {('existing_hot_key',): sentinel_entry}
        # > MAX_KV_SEQLEN returns None eagerly before touching cache state.
        ret_long = model._maybe_run_replay_tail_cudagraph(
            cut=2, h=h_stub, pre_mix=pre_mix_stub, pre_attn_in=pre_attn_stub,
            v41_meta=_make_stub_meta(max_kv=v41_model_mod._V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN + 1),
            safe_state_ids=torch.zeros(1, dtype=torch.long), caches=caches_b, shared_state=ss_b,
            rotary_pos_emb_plain=rot_stub, rotary_pos_emb_compress=rot_stub, aux_layers=(), use_fused_mhc=False,
        )
        assert ret_long is None
        assert model._replay_tail_graphs == {('existing_hot_key',): sentinel_entry}
        # Reallocated persistent caches (caches_b / ss_b) invalidate the entire table cleanly.
        ret_rebind = model._maybe_run_replay_tail_cudagraph(
            cut=2, h=h_stub, pre_mix=pre_mix_stub, pre_attn_in=pre_attn_stub, v41_meta=m_meta,
            safe_state_ids=torch.zeros(1, dtype=torch.long), caches=caches_b, shared_state=ss_b,
            rotary_pos_emb_plain=rot_stub, rotary_pos_emb_compress=rot_stub, aux_layers=(), use_fused_mhc=False,
        )
        assert ret_rebind is None
        assert not model._replay_tail_graphs and not model._replay_tail_graph_seen
        assert model._replay_tail_cache_ptrs is None
        assert model._retired_replay_pools[-1][1][('existing_hot_key',)] is sentinel_entry
        model._clear_replay_tail_graphs()

    @pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
    @pytest.mark.parametrize('use_replay', [False, True])
    def test_wave3_single_forward_internal_checkpoint_bit_exact_equivalence(self, monkeypatch, tmp_path, use_replay):
        """1-forward internal checkpoint export matches 2-forward cut bit-
        identically across all 3 state caches."""
        from lmdeploy.pytorch import envs

        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'gpu')
        device = torch.device('cuda:0')
        ckpt_dir = tmp_path / 'ckpt'
        cfg = _make_engram_v41_config(
            hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[1], model_path=str(ckpt_dir)
        )
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        tiny_helper = TestDeepseekV41TinyForward()
        model, ctx_mgr = tiny_helper._init_deterministic_tiny_model(
            cfg,
            device,
            enable_return_routed_experts=False,
            enable_deterministic=not use_replay,
            weight_std=0.02,
            expert_scale_exp=118,
        )
        model.load_external_weights(str(ckpt_dir))
        model.eval()
        alloc = tiny_helper._allocate_caches

        monkeypatch.setattr(envs, 'v41_decoder_replay', use_replay)
        monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', use_replay)

        all_toks = [(i * 19) % 240 + 3 for i in range(400)]
        blocks = list(range(1, 10))
        save_end = 256
        turn1_end = 300
        turn2_end = 340

        def _copy_slot(st, src_slot: int, dst_slot: int) -> None:
            for val in st._data.values():
                if isinstance(val, dict):
                    for t in val.values():
                        t[dst_slot].copy_(t[src_slot])
                else:
                    val[:, dst_slot].copy_(val[:, src_slot])

        def _run(st, bc, toks, start_pos, state_id, *, save_dst=None, save_off=None, is_chunk=False,
                 is_last_chunk=True):
            q_len = len(toks)
            ctx, kw = _make_batch_step(
                toks, [q_len], [start_pos + q_len], [state_id], [blocks], st, bc, device,
                is_decoding=False, num_gpu_blocks=12,
            )
            ctx.is_chunk = is_chunk
            ctx.is_first_chunk = start_pos == 0
            ctx.is_last_chunk = is_last_chunk
            ctx.cache_config.enable_prefix_caching = True
            if save_dst is not None and save_off is not None:
                ctx.state_save_dst_slots = torch.tensor([save_dst], dtype=torch.long, device=device)
                ctx.state_save_offsets = torch.tensor([save_off], dtype=torch.long, device=device)
                ctx.state_save_offsets_host = [save_off]
                ctx.swa_save_offsets = (save_off,)
            with torch.inference_mode(), ctx_mgr.context(ctx):
                return model(**kw)

        # Reference (same-M exact-end save): bsz=2 [0..256, dummy 44] has identical M=300 (and M_replay=172)
        # so cuBLAS GEMM tiling matches 1-forward [0..300] and proves 100% bit-exactness of internal export!
        st_ref, bc_ref = alloc(model, cfg, device, num_blocks=16, num_slots=6)
        ctx_r, kw_r = _make_batch_step(
            all_toks[:save_end] + all_toks[save_end:turn1_end],
            [save_end, turn1_end - save_end],
            [save_end, turn1_end - save_end],
            [1, 5],
            [blocks[:6], [10, 0, 0, 0, 0, 0]],
            st_ref,
            bc_ref,
            device,
            is_decoding=False,
            num_gpu_blocks=16,
        )
        ctx_r.is_chunk = True
        ctx_r.is_first_chunk = True
        ctx_r.is_last_chunk = False
        ctx_r.cache_config.enable_prefix_caching = True
        with torch.inference_mode(), ctx_mgr.context(ctx_r):
            model(**kw_r)
        _copy_slot(st_ref, 1, 2)  # exact-end checkpoint at 256

        # Subject: 1-forward internal export (0..300 on slot 1, pre-seed slot 2 from slot 1, save internally at 256).
        st_int, bc_int = alloc(model, cfg, device, num_blocks=16, num_slots=6)
        _copy_slot(st_int, 1, 2)  # pre-forward seed
        _run(st_int, bc_int, all_toks[:turn1_end], 0, 1, save_dst=2, save_off=save_end)

        # 1) All 3 state caches at checkpoint slot 2 (pos=256) are 100% bit-identical!
        for lid in range(cfg.num_hidden_layers):
            assert torch.equal(
                st_int.layer('v41_window_kv_fp8', lid)[2].view(torch.uint8),
                st_ref.layer('v41_window_kv_fp8', lid)[2].view(torch.uint8),
            ), f'window_kv_fp8 checkpoint mismatch at layer {lid} (use_replay={use_replay})'
        for r2_lid in model._r2_source_layer_ids():
            assert torch.equal(
                st_int.layer('v41_compress_state_r2', r2_lid)[2],
                st_ref.layer('v41_compress_state_r2', r2_lid)[2],
            ), f'compress_state_r2 checkpoint mismatch at layer {r2_lid}'
        assert torch.equal(
            st_int.layer('v41_engram_history', 0)[2],
            st_ref.layer('v41_engram_history', 0)[2],
        ), 'engram_history checkpoint mismatch'

        # 2) Resumed Turn-2 (256..340) restoring from checkpoint slot 2 -> slot 3 matches 100% bit-identically!
        _copy_slot(st_ref, 2, 3)
        _copy_slot(st_int, 2, 3)
        h_ref_t2 = _run(st_ref, bc_ref, all_toks[save_end:turn2_end], save_end, 3)
        h_int_t2 = _run(st_int, bc_int, all_toks[save_end:turn2_end], save_end, 3)
        assert torch.equal(h_int_t2, h_ref_t2), f'Turn-2 resumed hidden mismatch (use_replay={use_replay})'

        # 2b) Unpadded 2-forward cut (M=256 then M=44) vs 1-forward internal export (M=300): tight numeric parity
        #     (only cuBLAS SGEMM M=256 vs M=300 ~1e-6 tiling ULP) and bit-exact engram history.
        st_2f, bc_2f = alloc(model, cfg, device, num_blocks=16, num_slots=6)
        _run(st_2f, bc_2f, all_toks[:save_end], 0, 1, is_chunk=True, is_last_chunk=False)
        _copy_slot(st_2f, 1, 2)
        _copy_slot(st_2f, 2, 3)
        h_2f_t2 = _run(st_2f, bc_2f, all_toks[save_end:turn2_end], save_end, 3)
        assert torch.equal(st_int.layer('v41_engram_history', 0)[2], st_2f.layer('v41_engram_history', 0)[2])
        for r2_lid in model._r2_source_layer_ids():
            r2_diff = (st_int.layer('v41_compress_state_r2', r2_lid)[2]
                       - st_2f.layer('v41_compress_state_r2', r2_lid)[2]).abs().max().item()
            assert r2_diff < 1e-4, f'2-forward r2 diff={r2_diff}'
        cos_t2 = float(F.cosine_similarity(h_int_t2.float(), h_2f_t2.float(), dim=-1).min())
        assert cos_t2 > 0.999, f'2-forward Turn-2 cosine={cos_t2}'

        # 3) Prefix-hit internal save with save_off=64 (< window_size=128) preserves pre-seeded <256 history
        #    bit-identically (same M=84 batch [64, 20] vs [84])!
        _copy_slot(st_ref, 2, 4)
        ctx_r2, kw_r2 = _make_batch_step(
            all_toks[save_end:320] + all_toks[320:turn2_end],
            [64, turn2_end - 320],
            [320, turn2_end - 320],
            [4, 5],
            [blocks[:6], [11, 0, 0, 0, 0, 0]],
            st_ref,
            bc_ref,
            device,
            is_decoding=False,
            num_gpu_blocks=16,
        )
        ctx_r2.is_chunk = True
        ctx_r2.is_first_chunk = False
        ctx_r2.is_last_chunk = False
        ctx_r2.cache_config.enable_prefix_caching = True
        with torch.inference_mode(), ctx_mgr.context(ctx_r2):
            model(**kw_r2)
        _copy_slot(st_int, 2, 3)
        _copy_slot(st_int, 3, 4)  # pre-forward seed from restored slot 3
        _run(st_int, bc_int, all_toks[save_end:turn2_end], save_end, 3, save_dst=4, save_off=64)
        for lid in range(cfg.num_hidden_layers):
            assert torch.equal(
                st_int.layer('v41_window_kv_fp8', lid)[4].view(torch.uint8),
                st_ref.layer('v41_window_kv_fp8', lid)[4].view(torch.uint8),
            ), f'prefix-hit save_off=64 window mismatch at layer {lid}'
        for r2_lid in model._r2_source_layer_ids():
            assert torch.equal(
                st_int.layer('v41_compress_state_r2', r2_lid)[4],
                st_ref.layer('v41_compress_state_r2', r2_lid)[4],
            ), f'prefix-hit save_off=64 r2 mismatch at layer {r2_lid}'
        assert torch.equal(
            st_int.layer('v41_engram_history', 0)[4],
            st_ref.layer('v41_engram_history', 0)[4],
        ), 'prefix-hit save_off=64 engram mismatch'

        monkeypatch.setenv('LMDEPLOY_V41_REPLAY_CG_LIVE_CAPTURE', '1')
        # 4) When use_replay=True, widened replay tail (kept_tokens=172) captures & replays CUDA graph cleanly.
        if use_replay:
            model._clear_replay_tail_graphs()
            st_cg, bc_cg = alloc(model, cfg, device, num_blocks=16, num_slots=4)
            for _ in range(2):
                _copy_slot(st_cg, 1, 2)
                h_cg = _run(st_cg, bc_cg, all_toks[:turn1_end], 0, 1, save_dst=2, save_off=save_end)
            assert len(model._replay_tail_graphs) == 1
            for lid in range(cfg.num_hidden_layers):
                assert torch.equal(
                    st_cg.layer('v41_window_kv_fp8', lid)[2].view(torch.uint8),
                    st_ref.layer('v41_window_kv_fp8', lid)[2].view(torch.uint8),
                ), f'CG replay widened internal window mismatch at layer {lid}'
            assert h_cg.shape == (1, turn1_end, cfg.hidden_size)
            model._clear_replay_tail_graphs()


def test_replay_bucket_preserves_live_lengths_and_branch_boundaries():
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM, V41SharedStepState

    model = SimpleNamespace(args=SimpleNamespace(
        window_size=128, index_topk=512, candidate_topk_blocks=2048, candidate_block_size=8))
    keys = {}
    shared = V41SharedStepState(main_kv=torch.empty(1), index_k=torch.empty(1))
    for length, expected in ((512, 512), (513, 2048), (4096, 4096), (4100, 8704), (8182, 8704), (8192, 8704),
                             (8196, 8704), (8704, 8704), (8705, 16384), (16384, 16384), (16385, 32767),
                             (32768, 33280), (33280, 33280), (33281, 65536), (65536, 65536),
                             (65537, 131072), (91008, 131072), (131072, 131072), (131073, 262144),
                             (200000, 262144), (262144, 262144)):
        pages = (length + 63) // 64
        kv = torch.tensor([length])
        q = torch.tensor([128])
        raw = V41AttentionMetadata(
            is_decoding=False, block_offsets=torch.arange(pages, dtype=torch.int32).view(1, -1),
            kv_seqlens=kv, q_seqlens=q, max_q_seqlen=128, max_kv_seqlen=length,
            cu_q_seqlens=torch.tensor([0, 128], dtype=torch.int32), block_size=64,
            sum_kv_seqlen=length, start_pos=kv - q)
        meta = V41AttentionMetadata.build_replay(raw, q, kv - q, torch.tensor([0]),
                                                max_q_seqlen=128, sum_uncompressed_kv=128)
        padded = DeepseekV41ForCausalLM._bucket_replay_meta(model, meta)
        assert padded.sum_kv_seqlen == padded.max_kv_seqlen == expected
        assert meta.max_kv_seqlen == length and padded.kv_seqlens is kv
        assert padded.block_offsets.shape == (1, (expected + 63) // 64)
        assert (padded.block_offsets[:, pages:] == -1).all()
        r1 = padded.get_ratio_meta(1)
        assert r1.prefill.flat_kv_lens.item() == length + 128
        assert r1.prefill.total_flat_kv_tokens == r1.prefill.max_flat_kv_len == expected + 128
        assert r1.index_score_meta.max_k_seqlen == expected
        assert r1.index_score_meta.topk_seqlens[-1] == length
        assert r1.index_score_meta.block_offsets.size(1) == padded.block_offsets.size(1)
        key = DeepseekV41ForCausalLM._build_replay_tail_graph_key(
            cut=20, h=torch.empty((1, 128, 4, 1)), v41_meta=padded, shared_state=shared,
            aux_layers=(), use_fused_mhc=True)
        assert key is not None and keys.setdefault(expected, key) == key
    assert len(set(keys.values())) == len(keys)


@pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
def test_replay_bucket_graph_reuse_eager_parity(monkeypatch):
    from lmdeploy.pytorch import envs

    device = torch.device('cuda')
    cfg = _make_engram_v41_config(hidden_size=256, hc_sinkhorn_iters=5, engram_layer_ids=[])
    for config in (cfg, cfg.text_config):
        config.index_n_heads = 32
        config.index_topk = 512
        config.candidate_topk_blocks = 2048
        config.candidate_block_size = 8
    helper = TestDeepseekV41TinyForward()
    model, mgr = helper._init_deterministic_tiny_model(
        cfg, device, enable_return_routed_experts=False, weight_std=0.02, expert_scale_exp=118)
    monkeypatch.setattr(envs, 'v41_decoder_replay', True)
    monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)
    state, caches = helper._allocate_caches(model, cfg, device, num_blocks=132, num_slots=2)

    def checked_forward(ctx, inputs):
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            previous = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode('warn')
            try:
                with torch.inference_mode(), mgr.context(ctx):
                    result = model(**inputs)
            finally:
                torch.cuda.set_sync_debug_mode(previous)
        assert not [w for w in caught if 'synchroniz' in str(w.message).lower()
                    and w.filename.endswith(('deepseek_v41/model.py', 'v41_indexer.py'))]
        return result

    def run(length, graph):
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', graph)
        ctx, inputs = _make_batch_step(
            [(i + length) % 240 + 3 for i in range(256)], [256], [length], [0],
            [list(range(1, 1 + math.ceil(length / 64)))], state, caches, device,
            is_decoding=False, num_gpu_blocks=132)
        return checked_forward(ctx, inputs)

    monkeypatch.delenv('LMDEPLOY_V41_REPLAY_CG_LIVE_CAPTURE', raising=False)
    # Exercise startup capture, including the wider dummy page table and masked slot.
    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', True)
    model._prepare_replay_graphs = True
    ctx, inputs = _make_batch_step(
        [9] * 1536, [1536], [1536], [-1], [[0] * 1536], state, caches, device,
        is_decoding=False, num_gpu_blocks=132)
    ctx.is_dummy = True
    ctx.local_adapter_ids = torch.zeros(1, device=device, dtype=torch.long)
    with torch.inference_mode(), mgr.context(ctx):
        model(**inputs)
    graphs = dict(model._replay_tail_graphs)
    expected_buckets = {(q, k) for q in (128, 192, 1)
                        for k in (2048, 4096, 8704, 16384, 32767, 33280, 65536, 131072, 262144)
                        if q != 1 or k >= 8704}
    assert len(graphs) == 25
    assert {(k[2].q, k[2].kv) for k in graphs} == expected_buckets

    def reset():
        for buf in caches.values():
            buf.zero_()
        state._data['v41_window_kv_fp8'].zero_()
        for val in state._data['v41_compress_state_r2'].values():
            val.zero_()

    def window_values(slot=0):
        from lmdeploy.pytorch.kernels.cuda.v4_pack_window import _split_pack_window_views

        window = state._data['v41_window_kv_fp8'][:, slot].contiguous()
        nope, rope, scales, _ = _split_pack_window_views(window, 448, 64, 7)
        values = nope.float() * torch.exp2(scales.float() - 127).repeat_interleave(64, -1)
        return torch.cat((values, rope.float()), dim=-1)

    for length in (8192, 4100, 8182, 8196):
        reset()
        expected = run(length, False)
        expected_window = window_values()
        reset()
        got = run(length, True)
        # FlashMLA / parallel top-k also varies across repeated eager executions.
        assert F.cosine_similarity(got.float().flatten(), expected.float().flatten(), dim=0) > 0.999
        assert (got.float() - expected.float()).abs().max() <= 2e-2
        windows = window_values()
        assert F.cosine_similarity(windows.flatten(1), expected_window.flatten(1), dim=1).min() > 0.999
        if length == 4100:
            entry = next(e for k, e in graphs.items() if k[2].q == 128 and k[2].kv == 8704)
            for name in ('block_offsets', 'r1_idx_block_offsets'):
                assert (entry.inputs[name][:, math.ceil(length / 64):] == -1).all()
        assert all(model._replay_tail_graphs[k] is v for k, v in graphs.items())
    checkpoint = next(e for k, e in graphs.items() if k[2].q == 192 and k[2].kv == 8704)
    ptrs = {k: v.data_ptr() for k, v in checkpoint.inputs.items()}

    def internal(kept, graph):
        monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', graph)
        q = 128 + kept
        length = 7936 + q
        ctx, inputs = _make_batch_step(
            [(i + kept) % 240 + 3 for i in range(q)], [q], [length], [0],
            [list(range(1, 1 + math.ceil(length / 64)))], state, caches, device,
            is_decoding=False, num_gpu_blocks=132)
        ctx.cache_config.enable_prefix_caching = True
        ctx.state_save_dst_slots = torch.tensor([1], device=device)
        ctx.state_save_offsets = torch.tensor([256], device=device)
        ctx.state_save_offsets_host = [256]
        ctx.cache_config.prefill_save_alignment = 64
        return checked_forward(ctx, inputs)

    for kept in (132, 148, 171, 192, 132):
        reset()
        expected = internal(kept, False)
        windows = [window_values(i) for i in range(2)]
        reset()
        got = internal(kept, True)
        assert checkpoint.inputs['q_seqlens'].tolist() == [kept, 192 - kept]
        assert checkpoint.inputs['safe_state_ids'].tolist() == [0, -1]
        assert (checkpoint.inputs['int_save_slot'][kept:] == -1).all()
        assert (checkpoint.inputs['pw_slot'][kept:] == -1).all()
        assert not got[:, :-kept].any()
        assert (got.float() - expected.float()).abs().max() <= 2e-2
        assert F.cosine_similarity(got.flatten().float(), expected.flatten().float(), dim=0) > 0.999
        for slot, ref in enumerate(windows):
            assert ref.flatten(1).norm(dim=1).min() > 0
            assert F.cosine_similarity(window_values(slot).flatten(1), ref.flatten(1), dim=1).min() > 0.999
        assert ptrs == {k: v.data_ptr() for k, v in checkpoint.inputs.items()}
    assert len(model._replay_tail_graphs) == len(graphs)
    assert all(model._replay_tail_graphs[k] is v for k, v in graphs.items())


def test_checkpoint_bucket_dynamic_rows_and_inplace_refresh():
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
    from lmdeploy.pytorch.models.deepseek_v41.model import (
        _replay_meta_inputs,
        _static_replay_meta,
        _V41ReplayBucket,
    )

    args = SimpleNamespace(index_topk=512, window_size=128, candidate_topk_blocks=2048, candidate_block_size=8)
    buffers = None
    for q, kv in ((132, 8196), (148, 8704), (171, 4100), (191, 8255), (192, 8192), (129, 8193)):
        length = torch.tensor([kv], dtype=torch.int32)
        kept = torch.tensor([q], dtype=torch.int32)
        pages = (kv + 63) // 64
        raw = V41AttentionMetadata(
            is_decoding=False, block_offsets=torch.arange(1, pages + 1, dtype=torch.int32).view(1, -1),
            cu_q_seqlens=torch.tensor([0, q], dtype=torch.int32), q_seqlens=kept, kv_seqlens=length,
            max_kv_seqlen=kv, max_q_seqlen=q, sum_kv_seqlen=kv, block_size=64, start_pos=length - kept)
        meta = V41AttentionMetadata.build_replay(raw, kept, length - kept, torch.tensor([3]),
                                                 max_q_seqlen=q, sum_uncompressed_kv=q)
        bucket = _V41ReplayBucket.select(args, meta)
        assert bucket == (8704, 192, True)
        live = _replay_meta_inputs(meta)
        live.update(h=torch.full((1, q, 4, 16), 3.), safe_state_ids=torch.tensor([3]),
                    pre_mix=torch.ones(1, q, 4), pre_attn_in=torch.ones(1, q, 16),
                    cos_c=torch.ones(q, 32), int_save_slot=torch.full((q,), 4), int_save_pos=torch.arange(q))
        if buffers is None:
            buffers = bucket.copy_inputs(live, kv)
            ptrs = {k: t.data_ptr() for k, t in buffers.items()}
            padded = _static_replay_meta(meta, buffers, bucket)
        else:
            bucket.copy_inputs(live, kv, buffers)
            assert {k: t.data_ptr() for k, t in buffers.items()} == ptrs
        pad = 192 - q
        assert padded.q_seqlens.tolist() == [q, pad]
        assert padded.kv_seqlens.tolist() == [kv, pad]
        assert padded.start_pos.tolist() == padded.kv_floor.tolist() == [kv - q, 0]
        assert padded.cu_q_seqlens.tolist() == [0, q, 192]
        assert padded.cu_seqlens_k.tolist() == [0, kv, kv + pad]
        assert padded.max_q_seqlen == padded.sum_q_seqlen == 192
        assert padded.sum_kv_seqlen == 8704 + 64
        assert padded.block_offsets.shape == (2, 136)
        assert padded.block_offsets[1, 0] == 1 and (padded.block_offsets[:, pages:] == -1).all()
        assert padded.prefill_shared.uncompressed_kv_lens.tolist() == [q, pad]
        assert padded.prefill_shared.token_seq.tolist() == [0] * q + [1] * pad
        assert padded.prefill_shared.token_pos.tolist() == list(range(q)) + list(range(pad))
        flat = padded.get_ratio_meta(1).prefill
        assert flat.flat_kv_lens.tolist() == [kv + q, 2 * pad]
        assert flat.cu_seqlens_k.tolist() == [0, kv + q, kv + q + 2 * pad]
        assert flat.max_flat_kv_len == 8704 + 192 and flat.total_flat_kv_tokens == 8704 + 256
        idx = padded.get_ratio_meta(1).index_score_meta
        assert idx.block_offsets.shape == (192, 136)
        assert (idx.block_offsets[:, pages:] == -1).all()
        assert idx.topk_seqlens.tolist() == list(range(kv - q + 1, kv + 1)) + [0] * pad
        assert (idx.context_lens[q:] == 1).all()
        assert buffers['safe_state_ids'].tolist() == [3, -1]
        for key in ('pw_slot', 'pw_ring_pos', 'int_save_slot', 'int_save_pos'):
            assert (buffers[key][q:] == -1).all()
        for key in ('h', 'pre_mix', 'pre_attn_in'):
            assert torch.equal(buffers[key][:, :q], live[key]) and not buffers[key][:, q:].any()
        assert not buffers['cos_c'][q:].any()


def _exercise_sp_gloo(rank):
    """Compare real TP2 collectives with replicated computation, including non-
    uniform tail owners."""
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.config import TPMode
    from lmdeploy.pytorch.models.deepseek_v41.engram import EngramLayout, V41Engram
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM, V41MoE

    group = dist.group.WORLD
    torch.manual_seed(402)
    layout = EngramLayout(2, (1,), (32,), (((32,),),), 1, 32)
    eng = V41Engram(1, 0, layout, 16, 4, dtype=torch.float32, device='cpu', placement='cpu')
    eng.wkv = torch.nn.Linear(32, 80, bias=False)
    eng.store.set_tables(torch.randint(0, 64, (32, 32), dtype=torch.uint8),
                         torch.full((32, 1), 125, dtype=torch.uint8), 0, 32)

    def gate(x, mask, *, ids_dtype, **kwargs):
        return x[:, :2].contiguous(), (mask[:, None].int() + torch.arange(2)).to(ids_dtype)

    class Experts:
        tp_group = group

        def __call__(self, x, weights, ids, shared_out, all_reduce=True):
            assert ids.dtype == moe._gate_ids_dtype
            out = shared_out + (rank + 1) * x * (weights * ids).sum(-1, keepdim=True)
            if all_reduce:
                dist.all_reduce(out)
            return out

    moe = SimpleNamespace(dim=16, gate=gate, _gate_ids_dtype=torch.int32, layer_id=0, _fuse_shared_ar=True,
                          shared_experts=lambda x: x * (rank + 2), experts=Experts())
    wo = SimpleNamespace(tp_group=group, all_reduce=True, tp_mode=TPMode.DEFAULT,
                         lora_adapters={}, tp_reduce_dtype=None)
    attn = SimpleNamespace(wo_b=wo, is_kv_source=False, is_index_source=False, wq_a_wkv=lambda x: x[..., :8] * 2)
    layer = SimpleNamespace(attn=attn, ffn=moe, engram=None)
    model = SimpleNamespace(layers=[layer, layer], enable_deterministic=False, _any_rank_return_routed_experts=False)
    for tokens in (12, 13):
        x = torch.randn(1, tokens, 4, 16)
        ids = torch.arange(tokens)[:, None]
        mask = torch.arange(tokens) % 2 == 1
        for use_engram in (False, True):
            layer.engram = eng if use_engram else None
            for cut in (None, 1):
                # Only substitute the hardware check. Tensor operations and collectives run on Gloo.
                device_check = SimpleNamespace(is_cuda=True, size=x.size)
                with patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False):
                    args = (model, None, SimpleNamespace(is_decoding=False), device_check, cut, (), None, False, False)
                    os.environ['LMDEPLOY_V41_PREFILL_SP_MIN_TOKENS'] = '0'
                    assert DeepseekV41ForCausalLM._prefill_sp(*args) is None
                    os.environ['LMDEPLOY_V41_PREFILL_SP_MIN_TOKENS'] = '8'
                    sp = DeepseekV41ForCausalLM._prefill_sp(*args)
                    assert sp is not None
                local = sp.shard(x[0])[None]
                full = x
                if use_engram:
                    full = eng(x, ids)
                    local = eng(local, sp.shard(ids))
                for source in (False, True):
                    attn.is_index_source = source
                    x_full, qkv = sp.project_attention(attn, local.mean(2))
                    torch.testing.assert_close(qkv, attn.wq_a_wkv(full.mean(2)))
                    if source:
                        torch.testing.assert_close(x_full, full.mean(2))
                moe._gate_ids_dtype = torch.int32 if cut else torch.int64
                expected = V41MoE.forward(moe, full.mean(2), image_mask=mask)
                got = V41MoE.forward(moe, local.mean(2), image_mask=sp.shard(mask), sp=sp)
                if cut:
                    rows = torch.tensor([tokens - 1, 1, tokens // 2, tokens - 2])
                    torch.testing.assert_close(sp.replay_rows(local, rows), full[:, rows])
                    torch.testing.assert_close(sp.replay_rows(got, rows), expected[:, rows])
                else:
                    torch.testing.assert_close(sp.gather(got[0]), expected[0])


def _sp_tp2_worker(rank, rendezvous, backend, path):
    import os
    from datetime import timedelta

    import torch.distributed as dist

    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager

    if backend == 'nccl':
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=180))
    try:
        cpu = dist.new_group(backend='gloo') if backend == 'nccl' else dist.group.WORLD
        tp = DistGroup(rank=rank, gpu_group=dist.group.WORLD, cpu_group=cpu)
        ctx = DistContext(rank=rank, tp_group=tp, attn_tp_group=tp, moe_tp_group=tp, mlp_tp_group=tp,
                          dcp_group=DistGroup(), cpu_group=cpu, dist_config=DistConfig(tp=2))
        with get_dist_manager().context(ctx), torch.no_grad():
            if backend == 'gloo':
                _exercise_capability_vote(rank)
                _exercise_sp_gloo(rank)
                return
            from lmdeploy.pytorch import envs

            envs.v41_decoder_replay_cudagraph = False
            envs.v41_decoder_replay_min_dropped = 1
            envs.v41_moe_backend = 'triton'
            os.environ['LMDEPLOY_V41_MOE_BACKEND'] = 'triton'
            os.environ['LMDEPLOY_ENGRAM_PLACEMENT'] = 'cpu'
            device = torch.device('cuda', rank)
            helper = TestDeepseekV41TinyForward()
            for use_engram in (False, True):
                cfg = _make_engram_v41_config(engram_layer_ids=[1] if use_engram else [])
                cfg.text_config.moe_intermediate_size = 256
                model, mgr = helper._init_deterministic_tiny_model(
                    cfg, device, enable_return_routed_experts=False, weight_std=.01, expert_scale_exp=116)
                if use_engram:
                    _load_model_engram_tables(model, path, path / 'shm', device)
                try:
                    for layer in model.layers:
                        layer.ffn.gate.bias[0] = 10.
                    observed = []
                    model.layers[0].ffn.gate.register_forward_pre_hook(
                        lambda module, inputs: observed.append(inputs[0].size(0)))
                    for n, replay in ((12, False), (13, False), (260, True), (261, True)):
                        envs.v41_decoder_replay = replay
                        outputs = []
                        for threshold in ('0', '8'):
                            os.environ['LMDEPLOY_V41_PREFILL_SP_MIN_TOKENS'] = threshold
                            model._sync_distributed_capabilities()
                            state, caches = helper._allocate_caches(model, cfg, device, num_blocks=8, num_slots=2)
                            step, inputs = _make_batch_step(
                                [i % 200 + 3 for i in range(n)], [n], [n], [0], [list(range(1, 6))],
                                state, caches, device, is_decoding=False)
                            with mgr.context(step), torch.inference_mode():
                                outputs.append(model(**inputs))
                        assert observed[-2:] == [n, (n + 1) // 2]
                        ref, got = outputs
                        if replay:
                            assert not got[:, :-128].any() and got[:, -128:].abs().sum() > 0
                        assert F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0) > 0.999
                        assert (got.float() - ref.float()).abs().max() <= 2e-2
                finally:
                    _close_model_engram_tables(model)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('backend', ['gloo', 'nccl'])
def test_v41_prefill_sp_tp2(tmp_path, backend):
    if not torch.distributed.is_gloo_available():
        pytest.skip('Gloo required')
    if backend == 'nccl':
        if torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available():
            pytest.skip('Two CUDA devices and NCCL required')
        if torch.cuda.get_device_capability() < (8, 9):
            pytest.skip('SM89+ FP8 (fp8e4nv) required for NCCL GPU V4.1 forward')
        _write_tiny_engram_ckpt(tmp_path, _make_engram_v41_config(engram_layer_ids=[1]))
    torch.multiprocessing.spawn(_sp_tp2_worker, args=((tmp_path / 'sp-init').as_uri(), backend, tmp_path),
                                nprocs=2, join=True)


def _gate2_cpu_model(layers=4, engram=False, device='cpu'):
    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
    from lmdeploy.pytorch.models.patch import build_model_context

    cfg = _make_engram_v41_config(engram_layer_ids=[1] if engram else [])
    cfg.text_config.num_hidden_layers = layers
    cfg.text_config.compress_ratios = [0, 2] + [1] * (layers - 2)
    build = _build_ctx_for_config(cfg)
    with build_model_context(build):
        model = DeepseekV41ForCausalLM(cfg, StepContextManager(build), dtype=torch.bfloat16, device=device)
    if str(device).startswith('cuda'):
        for layer in model.layers:
            layer.ffn.experts.gate_up.scale.data.view(torch.uint8).fill_(127)
            layer.ffn.experts.down.scale.data.view(torch.uint8).fill_(127)
            layer.ffn.experts.gate_up.weight.data.zero_()
            layer.ffn.experts.down.weight.data.zero_()
            layer.ffn.experts.update_weights()
    model._weights_materialized = model._has_completed_initial_load = True
    return model


def _gate2_replay_meta(q, history):
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata

    kv = torch.tensor(q) + torch.tensor(history)
    pages = (int(kv.max()) + 63) // 64
    return V41AttentionMetadata(
        is_decoding=False, block_offsets=torch.zeros(len(q), pages, dtype=torch.int32),
        kv_seqlens=kv, q_seqlens=torch.tensor(q), cu_q_seqlens=torch.tensor([0, *q]).cumsum(0).int(),
        max_q_seqlen=max(q), max_kv_seqlen=int(kv.max()), block_size=64, sum_kv_seqlen=int(kv.sum()),
        sum_q_seqlen=sum(q), start_pos=torch.tensor(history), ring_storage_capacity=128)


def test_nonfinal_placeholder_needs_host_proof(monkeypatch):
    from types import SimpleNamespace

    model = _gate2_cpu_model()
    ctx = SimpleNamespace(is_chunk=True, is_last_chunk=False, cache_config=SimpleNamespace(enable_prefix_caching=False))

    def allowed(n=1, window=128):
        return model._nonfinal_placeholder(ctx, None, 8192, window, n)

    monkeypatch.setenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', '1')
    assert not allowed()
    for remaining in (1, 8, 63, 64, 127, 128, 136, 191, 192, 2048):
        for value in (remaining, [remaining], (remaining,), torch.tensor([remaining])):
            ctx.remaining_prompt_tokens = value
            assert allowed() == (remaining >= 128)
    assert not allowed(2)
    ctx.remaining_prompt_tokens = torch.empty(1, device='meta')
    assert not allowed()
    ctx.remaining_prompt_tokens = 2048
    ctx.prefill_layout = SimpleNamespace(remaining=(127,))
    assert not allowed()
    del ctx.prefill_layout
    ctx.cache_config.enable_prefix_caching = True
    ctx.cache_config.prefill_save_last_only = True
    ctx.cache_config.prefill_save_alignment = 64
    assert not allowed()
    # Exact prefix caching with align=64: 8192+128 saves at local offset 64 (<128) -> must reject!
    ctx.prefill_layout = SimpleNamespace(remaining=(128,), final_rows=(), keys=())
    assert not allowed()
    # 8064+136 with prefill_save_last_only=True saves at local offset 128 (>=128) -> allowed.
    ctx.prefill_layout = SimpleNamespace(remaining=(136,), final_rows=(), keys=())
    assert allowed()
    # With prefill_save_last_only=False (exact), require remaining >= 2*window_size (256).
    ctx.cache_config.prefill_save_last_only = False
    assert not allowed()
    ctx.prefill_layout = SimpleNamespace(remaining=(256,), final_rows=(), keys=())
    assert allowed()
    # Multimodal chunk under exact prefix caching is rejected.
    ctx.is_chunk_multimodal = True
    assert not allowed()
    ctx.is_chunk_multimodal = False
    # Bounded SWA allows remaining >= window_size (128).
    ctx.cache_config.bounded_swa = True
    ctx.prefill_layout = SimpleNamespace(remaining=(128,), final_rows=(), keys=())
    assert allowed()
    ctx.cache_config.bounded_swa = False
    ctx.cache_config.prefill_save_last_only = True
    ctx.cache_config.prefill_save_alignment = 0
    ctx.prefill_layout = SimpleNamespace(remaining=(256,), final_rows=(), keys=((0, 128),))
    assert not allowed()
    ctx.prefill_layout = SimpleNamespace(remaining=(256,), final_rows=(0,), keys=())
    assert not allowed()
    ctx.prefill_layout = SimpleNamespace(remaining=(256,), final_rows=(), keys=())
    assert allowed()
    ctx.cache_inputs = SimpleNamespace(state_save_plan=((0,), (1,)))
    assert not allowed()
    del ctx.cache_inputs
    del ctx.prefill_layout
    ctx.has_state_save = False
    assert allowed()
    for name, value in (('has_exact_end_state_save', True), ('state_save_plan', ()), ('is_mixed_batch', True),
                        ('state_save_dst_slots', torch.tensor([1]))):
        setattr(ctx, name, value)
        assert not allowed()
        delattr(ctx, name)
    monkeypatch.setenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', '0')
    assert not allowed()
    monkeypatch.setenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', '1')
    ctx.remaining_prompt_tokens = None
    ctx.is_nonfinal_with_safe_tail = True
    assert allowed() and not allowed(window=129)
    ctx.has_safe_nonfinal_tail = lambda width: width <= 256
    assert allowed(window=256)


def test_decoder_floor_short_ragged_and_slot_reuse(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch import envs

    monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)
    model = _gate2_cpu_model()
    slots = torch.tensor([0, 2, -1])
    model._has_any_skipped_decoder_swa = True
    model._store_decoder_floors(slots, torch.tensor([8064, 8192, 999]), 3)
    ctx = SimpleNamespace(is_chunk=True, is_first_chunk=False, is_last_chunk=True)
    meta = _gate2_replay_meta([136, 8, 1], [8064, 8192, 0])
    active = model._active_decoder_floor(ctx, meta, slots)
    assert active.tolist() == [8064, 8192, 0]
    # Batched state_restore_plan clears ONLY restored dst slot (2), preserving continuation slot (0).
    ctx_restore = SimpleNamespace(
        is_chunk=True, is_first_chunk=False, is_last_chunk=True,
        cache_inputs=SimpleNamespace(state_restore_plan=((9,), (2,))),
    )
    active_r = model._active_decoder_floor(ctx_restore, meta, slots)
    assert active_r.tolist() == [8064, 0, 0]
    # Multi-sequence continuation batch with fresh row (start_pos==0) clears ONLY fresh slot (2), preserving slot (0).
    model._store_decoder_floors(slots, torch.tensor([8064, 8192, 999]), 3)
    meta_mixed = _gate2_replay_meta([136, 136, 1], [8064, 0, 0])
    active_m = model._active_decoder_floor(SimpleNamespace(is_chunk=True, is_first_chunk=False), meta_mixed, slots)
    assert active_m.tolist() == [8064, 0, 0]
    # Non-chunk / first-chunk multi-sequence prefill resets stale floors on ALL slots (even with prefix start_pos > 0).
    model._store_decoder_floors(slots, torch.tensor([8064, 8192, 999]), 3)
    assert model._active_decoder_floor(SimpleNamespace(is_chunk=False, is_first_chunk=True), meta_mixed, slots) is None
    assert model._decoder_swa_valid_floor[:3].tolist() == [-1, -1, -1]
    # Unrelated 136-row continuation (active_floor==0) must NOT be trimmed when min_dropped=64!
    m_136 = _gate2_replay_meta([136], [8064])
    assert model._build_local_decoder_replay(
        ctx, m_136, slots[1:2], 1, active_decoder_kv_floor=torch.tensor([0])) is None
    # q=192 still trims to 128 and respects active_decoder_kv_floor.
    model._store_decoder_floors(slots, torch.tensor([8064, 8192, 999]), 3)
    m_192 = _gate2_replay_meta([192], [8200])
    active_192 = model._active_decoder_floor(ctx, m_192, slots[1:2])
    _, replay_192, count_192 = model._build_local_decoder_replay(
        ctx, m_192, slots[1:2], 1, active_decoder_kv_floor=active_192)
    assert count_192 == 128 and replay_192.kv_floor.item() == 8264
    model._finish_decoder_floor(slots, meta.kv_seqlens, torch.tensor([8064, 8192, 0]))
    assert model._decoder_swa_valid_floor[:3].tolist() == [-1, -1, 8192]
    # Single-sequence non-chunk / first-chunk clears its own slot.
    for is_chunk, is_first in ((False, False), (True, True)):
        model._store_decoder_floors(slots[:1], torch.tensor([8064]), 3)
        c1 = SimpleNamespace(is_chunk=is_chunk, is_first_chunk=is_first)
        assert model._active_decoder_floor(c1, _gate2_replay_meta([136], [0]), slots[:1]) is None
        assert model._decoder_swa_valid_floor[0].item() == -1
    for hook in (model.on_sleep, model.on_wakeup, model.on_release):
        model._store_decoder_floors(slots, meta.kv_seqlens, 3)
        model._has_any_skipped_decoder_swa = True
        hook()
        assert model._decoder_swa_valid_floor is None and not model._has_any_skipped_decoder_swa


def _gate2_expert_shards(model, lid):
    for eid in range(model.args.n_routed_experts):
        for proj in ('w1', 'w2', 'w3'):
            rows, cols = model.args.moe_inter_dim, model.args.dim
            if proj == 'w2':
                rows, cols = cols, rows
            for suffix, div in (('weight', 2), ('scale', 32)):
                name = f'layers.{lid}.ffn.experts.{eid}.{proj}.{suffix}'
                fill = 127 if suffix == 'scale' else 0
                yield name, torch.full((rows, cols // div), fill, dtype=torch.uint8)


@pytest.mark.parametrize('late_vote', [False, True])
def test_online_moe_abort_requires_all_touched_layers(monkeypatch, late_vote):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = _gate2_cpu_model(layers=15, device=dev)
    a, b = model.layers[2].ffn.experts, model.layers[14].ffn.experts
    model.begin_weight_update()
    model.load_weights(_gate2_expert_shards(model, 2))
    model.load_weights(_gate2_expert_shards(model, 14))
    if late_vote:
        model.process_weights_after_loading()
        assert model._last_update_touched_moe_layers == {2, 14}
    else:
        with monkeypatch.context() as mp:
            def fail():
                assert not a.gate_up._has_dirty and not a.down._has_dirty
                raise RuntimeError('late L14 failure')

            mp.setattr(b, 'update_weights', fail)
            with pytest.raises(RuntimeError, match='L14'):
                model.process_weights_after_loading()
    model.abort_weight_update()
    assert a._aborted_dirty and b._aborted_dirty
    assert not model._are_weights_materialized()
    assert not model._has_completed_initial_load
    with pytest.raises(RuntimeError, match='aborted'):
        model(None, None)
    with pytest.raises(RuntimeError, match='aborted'):
        model.fill_buffers_cudagraph(None, None, None, [], None, None)
    model.begin_weight_update()
    model.load_weights(_gate2_expert_shards(model, 14))
    for layer in model.layers:
        layer._updated_since_load = True
    # P0-B full-checkpoint check rejects partial reload after mutated abort.
    with pytest.raises(RuntimeError, match='Missing'):
        model.process_weights_after_loading()
    # Isolate expert-level dirty-poison check (L2 still aborted when only L14 reloaded).
    with monkeypatch.context() as mp:
        mp.setattr(model, 'get_missing_checkpoint_weights', lambda include_external=False: set())
        mp.setattr(model, 'validate_external_weights_ready', lambda: None)
        with pytest.raises(RuntimeError, match='aborted gate_up'):
            model.process_weights_after_loading()
        model.abort_weight_update()
        model.begin_weight_update()
        for lid in (2, 14):
            model.load_weights(_gate2_expert_shards(model, lid))
        model.process_weights_after_loading()
    assert model._are_weights_materialized() and not (a._aborted_dirty or b._aborted_dirty)
    # After global commit, a pre-begin abort (e.g. deserialization error) must NOT poison committed layers.
    model.commit_weight_update()
    assert not model._last_update_touched_moe_layers and not model._uncommitted_online_update
    model.abort_weight_update()
    assert model._are_weights_materialized() and not (a._aborted_dirty or b._aborted_dirty)


def test_engram_internal_checkpoint_reuses_cached_ops(monkeypatch):
    from lmdeploy.pytorch.models.deepseek_v41 import engram
    from lmdeploy.pytorch.models.deepseek_v41 import model as model_mod

    model = _gate2_cpu_model(engram=True)
    device = torch.device('cpu')
    state, blocks = TestDeepseekV41TinyForward()._allocate_caches(model, model.config, device)
    ctx, kwargs = _make_batch_step([4, 5, 6, 7], [4], [4], [0], [[1]], state, blocks, device, is_decoding=False)
    ctx.state_save_dst_slots = torch.tensor([1])
    ctx.state_save_offsets = torch.tensor([2])
    monkeypatch.setattr(model_mod, '_has_tokenizer_json', lambda path: True)
    monkeypatch.setattr(engram, 'build_compressed_token_map', lambda path: (list(range(256)), 256))
    monkeypatch.setattr(engram, 'get_backend', lambda: pytest.fail('unexpected hasher backend lookup'))
    monkeypatch.setattr(model_mod, 'get_backend', lambda: pytest.fail('unexpected forward backend lookup'))

    class HistorySaved(Exception):
        pass

    def stop_after_history(ids):
        raise HistorySaved

    monkeypatch.setattr(model.embed, 'forward', stop_after_history)
    with model.ctx_mgr.context(ctx), pytest.raises(HistorySaved):
        model(**kwargs)
    history = state.layer('v41_engram_history', 0)
    assert history[:2].tolist() == [[5, 6, 7], [-1, 4, 5]]


def test_online_update_tx_id_resets_to_committed_on_any_abort():
    model = _gate2_cpu_model()
    model._committed_online_tx_id = 7
    model._online_update_tx_id = 7
    model.begin_weight_update()
    model.begin_weight_update()  # A second bucket must keep the same pending tx_id.
    assert model._online_update_tx_id == 8
    model.abort_weight_update()
    assert model._online_update_tx_id == 7

    # Even after a partial regular-weight mutation, abort MUST reset tx_id to the unanimous
    # committed baseline so peers that did not write never diverge on the next full reload.
    model.begin_weight_update()
    model.load_weights([('embed.weight', torch.zeros_like(model.embed.weight))])
    assert model._online_update_tx_id == 8
    model.abort_weight_update()
    assert model._online_update_tx_id == 7
    model.abort_weight_update()  # Repeated abort stays idempotent.
    assert model._online_update_tx_id == 7

    # Only unanimous global commit advances the committed baseline.
    model.begin_weight_update()
    assert model._online_update_tx_id == 8
    model.commit_weight_update()
    assert model._committed_online_tx_id == 8 and model._online_update_tx_id == 8
    model.begin_weight_update()
    assert model._online_update_tx_id == 9


def test_online_update_fences_forward_and_graph_fill(monkeypatch):
    from types import SimpleNamespace

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = _gate2_cpu_model(device=dev)
    if dev == 'cpu':
        # The deployment RMSNorm backend dispatches directly to a CUDA kernel.
        model.norm = torch.nn.RMSNorm(model.args.dim, dtype=torch.bfloat16)
    calls = []
    hidden = torch.zeros(1, 1, model.args.dim, dtype=torch.bfloat16, device=dev)
    with model.ctx_mgr.context(SimpleNamespace(global_is_decoding=lambda: True)):
        assert model.support_cuda_graph(None, None, [])
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, 'is_available', lambda: True)
            mp.setattr(torch.cuda, 'is_initialized', lambda: True)
            mp.setattr(torch.cuda, 'synchronize', lambda: calls.append(1))
            model.begin_weight_update()
            model.begin_weight_update()
        assert calls == [1] and model._online_update_tx_id == 1
        assert not model.support_cuda_graph(None, None, [])
        with pytest.raises(RuntimeError, match='in progress'):
            model(None, None)
        with pytest.raises(RuntimeError, match='in progress'):
            model.fill_buffers_cudagraph(None, None, None, [], None, None)
        with pytest.raises(RuntimeError, match='in progress'):
            model.get_logits(hidden)
        model.process_weights_after_loading()
        model.commit_weight_update()
        assert model.support_cuda_graph(None, None, [])
        assert model.get_logits(hidden).shape == (1, 1, model.args.vocab_size)
        model.begin_weight_update()
        assert model._online_update_tx_id == 2
        model.abort_weight_update()
        with pytest.raises(RuntimeError, match='aborted'):
            model.get_logits(hidden)


def test_mixed_bucket_regular_failure_reaches_engram_vote(monkeypatch):
    model = _gate2_cpu_model(engram=True)
    seen = []

    def vote(name, tensor, *, tx_id, prior_error):
        seen.append((tx_id, prior_error))
        raise RuntimeError('vote failed')

    monkeypatch.setattr(model.layers[1].engram, 'load_online_embed_tensor', vote)
    # Frozen default: regular-only bucket runs zero manifest collectives; embed tensor raises locally.
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '1')
    with monkeypatch.context() as mp:
        mp.setattr(model, '_check_engram_manifest', lambda embeds: pytest.fail('unexpected frozen collective'))
        model.begin_weight_update()
        model.load_weights([])
        with pytest.raises(RuntimeError, match='frozen'):
            model.load_weights([('layers.1.engram.embed.weight', torch.empty(1))])
        model.abort_weight_update()
    # Unfrozen: regular failure propagates into Engram vote, and multi-node manifest selects world CPU group.
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    from lmdeploy.pytorch.models.deepseek_v41 import engram_loader as el_mod

    used_pgs = []
    local_pg, world_pg = object(), object()
    model.layers[1].engram.store._shm_pg = local_pg
    with monkeypatch.context() as mp:
        mp.setattr(torch.distributed, 'is_initialized', lambda: True)
        mp.setattr(
            torch.distributed,
            'get_world_size',
            lambda group=None: 16 if group is None else (8 if group is local_pg else 16),
        )
        mp.setattr(el_mod, '_get_world_cpu_group', lambda: world_pg)

        def fake_gather(out, obj, group=None):
            used_pgs.append(group)
            for i in range(len(out)):
                out[i] = obj

        mp.setattr(torch.distributed, 'all_gather_object', fake_gather)
        model._check_engram_manifest([('layers.1.engram.embed.weight', torch.empty(1))])
    assert used_pgs == [world_pg]
    model.layers[1].engram.store._shm_pg = None
    monkeypatch.setattr(model, '_check_engram_manifest', lambda embeds: None)
    model.begin_weight_update()
    with pytest.raises(RuntimeError, match='vote failed'):
        model.load_weights([('layers.1.engram.embed.weight', torch.empty(1)), ('bad.weight', torch.empty(1))])
    # Previous zero-write abort restored _online_update_tx_id back to 0, so this new tx is 1.
    assert len(seen) == 1 and seen[0][0] == 1 and 'bad.weight' in seen[0][1]
    model.abort_weight_update()


def _exercise_capability_vote(rank):
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.config import TPMode
    from lmdeploy.pytorch.distributed import get_dist_manager
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM as Model

    # Use the actual two-rank Gloo group, with disagreeing environment and module capabilities.
    group = get_dist_manager().current_context().attn_tp_group.gpu_group
    runner = SimpleNamespace()
    wo = SimpleNamespace(all_reduce=True, tp_group=group, tp_mode=TPMode.DEFAULT, tp_reduce_dtype=None)
    attn = SimpleNamespace(wo_b=wo, indexer=SimpleNamespace(runner=runner))
    layer = SimpleNamespace(attn=attn, engram=None, ffn=SimpleNamespace(
        _fuse_shared_ar=True, experts=SimpleNamespace(tp_group=group)), hc_attn_fn=torch.empty(0))
    model = SimpleNamespace(layers=[layer], _decoder_replay_cut=0, _in_online_weight_update=False,
                            enable_deterministic=False, _local_replay_cg_capable=lambda **kw: not rank)
    with patch.dict(os.environ, {
            'LMDEPLOY_V41_PREFILL_SP_MIN_TOKENS': str(2048 + rank),
            'LMDEPLOY_V41_WQA_SP_MIN_TOKENS': str(4096 - rank),
            'LMDEPLOY_V41_INDEX_TP_SHARD': str(rank),
            'LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER': str(rank)}), \
         patch.object(envs, 'v41_decoder_replay_min_dropped', 32 + rank * 32):
        Model._sync_distributed_capabilities(model)
        assert model._synced_sp_min_tokens == 2049 and attn.wqa_sp_min_tokens == 4096
        assert not runner._tp_shard_allowed and not model._synced_replay_cg_enabled
        assert model._synced_placeholder_enabled is False
        assert model._synced_replay_min_dropped == 64
        os.environ['LMDEPLOY_V41_WQA_SP_MIN_TOKENS'] = str(rank)
        if rank:
            layer.engram = SimpleNamespace(placement='gpu', store=SimpleNamespace(has_peer=False))
        Model._sync_distributed_capabilities(model)
        assert model._synced_sp_min_tokens == attn.wqa_sp_min_tokens == 0


def test_lora_two_sequence_compaction_and_projection_guards(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.deepseek_v41 import model as mod

    model = _gate2_cpu_model(engram=True)
    ctx = SimpleNamespace(local_adapter_ids=torch.tensor([0, 1]))
    meta = _gate2_replay_meta([1024, 1024], [0, 0])
    slots = torch.tensor([0, 1])
    x = SimpleNamespace(is_cuda=True, size=lambda i: (1, 2048)[i])
    assert model._prefill_sp(ctx, meta, x, None, (), None, False, False) is None
    assert model._build_local_decoder_replay(ctx, meta, slots, 1) is None
    ctx.local_adapter_ids = None
    assert model._build_local_decoder_replay(ctx, meta, slots, 1)[2] == 256
    tail = model.layers[2]
    for proj in (tail.attn.wq_a_wkv, tail.attn.wq_b, tail.attn.wo_b, tail.attn.indexer.wq_b,
                 tail.attn.indexer.weights_proj, tail.ffn.shared_experts.w13, tail.ffn.shared_experts.w2):
        with monkeypatch.context() as mp:
            mp.setattr(proj, 'lora_adapters', torch.nn.ModuleDict({'test': torch.nn.Identity()}))
            assert mod._layer_has_lora(tail)
            assert model._build_local_decoder_replay(ctx, meta, slots, 1) is None
    eng = model.layers[1].engram
    eng.wkv.lora_adapters['test'] = torch.nn.Identity()
    assert mod._layer_has_lora(model.layers[1])

    for by_context in (False, True):
        # No CUDA driver call is allowed once the projection has a global-row LoRA dependency.
        proj = torch.nn.Identity()
        proj.lora_adapters = {} if by_context else {'adapter': True}
        wqa = SimpleNamespace(attn_tp=2, wq_a_wkv=proj, enable_deterministic=False, wqa_sp_min_tokens=1)
        assert mod.V41Attention._project_q_kv(wqa, x, meta, allow_wqa_sp=not by_context) is x

        class Runner:
            def get_prefill_tp_shard_spec(self, *args):
                raise AssertionError('LoRA must not pre-shard Indexer inputs')

            def __call__(self, q, weights, *args, **kwargs):
                assert not kwargs['pre_sharded'] and q.size(1) == weights.size(1) == 2048
                return True, None

        monkeypatch.setattr(mod, '_apply_rotary_single_inplace', lambda *a: None)
        for target in ('wq_b', 'weights_proj'):
            layer = SimpleNamespace(rope_head_dim=2, n_heads=1, head_dim=8, owns_k=False, uses_candidates=False,
                                    apply_rotary=None, runner=Runner(), is_candidate_source=False,
                                    wq_b=torch.nn.Identity(), weights_proj=torch.nn.Identity())
            setattr(layer, target, proj)
            data = torch.ones(1, 2048, 8)
            assert mod.V41Indexer.forward(layer, data, data, None, None, meta, (None,) * 3, None, None,
                                          allow_tp_shard=not by_context)


def test_live_graph_miss_never_synchronizes_or_votes(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
    from lmdeploy.pytorch.models.deepseek_v41.model import V41SharedStepState

    monkeypatch.delenv('LMDEPLOY_V41_REPLAY_CG_LIVE_CAPTURE', raising=False)
    model = _gate2_cpu_model()
    model._replay_tail_graph_warmup = 0
    monkeypatch.setattr(model, '_can_capture_replay_tail_cudagraph', lambda **kwargs: True)
    monkeypatch.setattr(model, '_vote_replay_tail_capture_ok', lambda *a: pytest.fail('live vote'))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: pytest.fail('live synchronization'))
    raw = _gate2_replay_meta([256], [0])
    meta = V41AttentionMetadata.build_replay(raw, torch.tensor([128]), torch.tensor([128]), torch.tensor([0]),
                                            max_q_seqlen=128, sum_uncompressed_kv=128)
    window = torch.zeros(1)
    caches = SimpleNamespace(state_cache=lambda *a: window, block_caches={})
    state = V41SharedStepState(main_kv=torch.zeros(1), index_k=torch.zeros(1))
    h = torch.empty(1, 128, 4, 8)
    for stale, live_cap in ((False, '0'), (True, '0'), (True, '1')):
        monkeypatch.setenv('LMDEPLOY_V41_REPLAY_CG_LIVE_CAPTURE', live_cap)
        if stale:
            model._replay_tail_cache_ptrs = (1, 2, 3, 4, 5)
            model._replay_tail_graphs[('stale',)] = object()
        assert model._maybe_run_replay_tail_cudagraph(
            cut=2, h=h, pre_mix=h, pre_attn_in=h, safe_state_ids=torch.tensor([0]), v41_meta=meta, caches=caches,
            shared_state=state, rotary_pos_emb_plain=None, rotary_pos_emb_compress=None, aux_layers=(),
            use_fused_mhc=False) is None
        assert not model._replay_tail_graphs and not model._replay_tail_graph_seen


def test_checkpoint_planning_host_mirrors_and_device_stride(monkeypatch):
    from types import SimpleNamespace

    model = _gate2_cpu_model()
    ctx = SimpleNamespace(cache_config=SimpleNamespace(prefill_save_alignment=64))
    meta = _gate2_replay_meta([8196], [0])
    device_only = torch.empty(1, dtype=torch.long, device='meta')
    slots = torch.tensor([0])
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, 'tolist', lambda *a: pytest.fail('unexpected D2H'))
        # Missing host mirror must fall back to full prefill (never guess stride, which breaks MM pullback).
        assert model._build_local_decoder_replay(ctx, meta, slots, 1, save_offsets=device_only) is None
        exact = model._build_local_decoder_replay(ctx, meta, slots, 1, save_offsets=device_only,
                                                 save_offsets_host=[8192])
    assert exact[2] == 132
    ctx.prefill_layout = SimpleNamespace(lengths=(256, 44), remaining=(0, 0))
    ragged = model._build_local_decoder_replay(ctx, _gate2_replay_meta([256, 44], [0, 0]),
                                               torch.tensor([0, 1]), 1, save_offsets=torch.tensor([192, 0]))
    assert ragged[1].q_seqlens.tolist() == [192, 44]


def test_multimodal_extract_and_host_start_pos_zero_sync(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM

    mm = SimpleNamespace(
        start=4,
        end=10,
        data=torch.empty(0),
        meta={
            'image_grid_thw': torch.empty(3, device='meta'),
            'image_grid_thw_host': (1, 2, 3),
            'token_types': torch.zeros(6, dtype=torch.long),
        },
    )
    ctx = SimpleNamespace(
        input_multimodals=[{'image': [mm]}],
        swa_q_lengths=(16,),
        swa_start_pos=(0,),
    )
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, 'tolist', lambda *a: pytest.fail('unexpected multimodal D2H'))
        spans = DeepseekV41ForCausalLM._extract_vision_items(
            ctx, torch.empty(1, device='meta'), torch.empty(1, device='meta')
        )
    assert spans is not None and len(spans) == 1
    assert (spans[0].n_h, spans[0].n_w, spans[0].dst_lo, spans[0].dst_hi) == (2, 3, 4, 10)


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
def test_hc_hilo_deferred_cpu_update_wakeup():
    model = _gate2_cpu_model()
    block = model.layers[0]
    block.hc_attn_fn.data.fill_(.75)
    block.update_weights()
    assert block._hc_hilo_needs_refresh and block._hc_attn_fn_hilo is None
    block.cuda()
    assert not block._hc_hilo_needs_refresh and block._hc_attn_fn_hi.eq(.75).all()
    block._hc_hilo_needs_refresh = True
    block._hc_attn_fn_hilo = None
    model.on_wakeup()
    assert block._hc_attn_fn_hilo is not None and not block._hc_hilo_needs_refresh
    assert block._hc_attn_fn_hi.data_ptr() == block._hc_attn_fn_hilo.data_ptr()
    attn, ffn = block._hc_attn_fn_hilo, block._hc_ffn_fn_hilo
    with torch.inference_mode():
        block.hc_attn_fn.fill_(.5)
        block.hc_ffn_fn.fill_(.25)
        block.update_weights()
    assert block._hc_attn_fn_hilo is attn and block._hc_ffn_fn_hilo is ffn
    assert not attn.is_inference() and not ffn.is_inference()
    assert block._hc_attn_fn_hi.eq(.5).all() and block._hc_ffn_fn_hi.eq(.25).all()


@pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for V4.1 FlashMLA/FP8 forward')
@pytest.mark.parametrize('chunks,replay_last', [
    ((8064, 136), True), ((8192, 128), True), ((8192, 191), True), ((8192, 192), True),
    ((8192, 8192, 136), True), ((8064, 136), False),
])
@torch.inference_mode()
def test_decoder_floor_poisoned_ring_end_to_end(monkeypatch, chunks, replay_last):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8

    monkeypatch.setenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', '1')
    monkeypatch.setattr(envs, 'v41_decoder_replay', True)
    monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)
    monkeypatch.setattr(envs, 'v41_decoder_replay_cudagraph', False)
    device = torch.device('cuda')
    cfg = _make_engram_v41_config(engram_layer_ids=[])
    helper = TestDeepseekV41TinyForward()
    model, mgr = helper._init_deterministic_tiny_model(
        cfg, device, enable_return_routed_experts=False, weight_std=.01, expert_scale_exp=116)
    count = math.ceil(sum(chunks) / 64) + 1

    def run(poison):
        state, caches = helper._allocate_caches(model, cfg, device, num_blocks=count, num_slots=2)
        tail = state._data['v41_window_kv_fp8'][model._decoder_replay_cut:]
        for window in tail:
            pack_window_tokens_fp8(torch.full((128, 512), poison, device=device, dtype=torch.bfloat16), window,
                                   torch.zeros(128, dtype=torch.long, device=device), torch.arange(128, device=device))
        initial = tail.view(torch.uint8).clone()
        end = 0
        for i, n in enumerate(chunks):
            end += n
            ctx, kw = _make_batch_step([j % 200 + 3 for j in range(n)], [n], [end], [0],
                                       [list(range(1, count))], state, caches, device,
                                       is_decoding=False, num_gpu_blocks=count)
            ctx.is_chunk = True
            ctx.is_first_chunk = i == 0
            ctx.is_last_chunk = i == len(chunks) - 1
            ctx.remaining_prompt_tokens = sum(chunks) - end
            monkeypatch.setattr(envs, 'v41_decoder_replay', not ctx.is_last_chunk or replay_last)
            ctx.cache_config.enable_prefix_caching = False
            with mgr.context(ctx):
                out = model(**kw)
            if not ctx.is_last_chunk:
                assert torch.equal(initial, tail.view(torch.uint8))
                assert model._decoder_swa_valid_floor[0].item() == end
        assert model._decoder_swa_valid_floor[0].item() == -1
        return out, tail.view(torch.uint8)

    clean, expected = run(0.)
    actual, windows = run(999.)
    assert torch.equal(actual, clean)
    assert torch.equal(windows, expected)


def test_tp_rebind_eager_preserves_peer_graph_collective_width(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
    from lmdeploy.pytorch.models.deepseek_v41.model import V41SharedStepState

    model = _gate2_cpu_model()
    model.args.index_topk = 512
    model.args.candidate_topk_blocks = 2048
    slots = torch.tensor([3])
    raw = _gate2_replay_meta([260], [7936])
    meta = V41AttentionMetadata.build_replay(
        raw, torch.tensor([132]), torch.tensor([8064]), slots, max_q_seqlen=132, sum_uncompressed_kv=132)
    shared = V41SharedStepState(internal_win_save=(torch.full((132,), 2), torch.arange(132)))
    h = torch.randn(1, 132, 4, 16)
    x = h[:, :, 0, :]

    checked = []

    def can_use(tokens, *args):
        checked.append(tokens)
        return tokens <= 48

    def eager(**kwargs):
        assert kwargs['use_fused_mhc'] is False
        assert kwargs['h'].shape == (1, 192, 4, 16)
        assert kwargs['safe_state_ids'].tolist() == [3, -1]
        assert kwargs['v41_meta'].q_seqlens.tolist() == [132, 60]
        assert all((v[132:] == -1).all() for v in kwargs['shared_state'].internal_win_save)
        return kwargs['pre_attn_in'], kwargs['h'][:, :, 1]

    monkeypatch.setattr(model._hc_impl, 'can_use_shifted_mhc', can_use)
    monkeypatch.setattr(model, '_run_replay_tail_eager', eager)
    out, aux = model._run_padded_tail_fallback(
        2, h, torch.ones(1, 132, 4), x, meta, slots, None, shared, (x[0],) * 3, (3,), True)
    assert checked == [192]
    assert torch.equal(out, x) and torch.equal(aux, h[:, :, 1])


def test_l0_hilo_refresh_preserves_graph_storage():
    model = _gate2_cpu_model()
    model.enable_deterministic = False
    model.layers[0].hc_attn_fn.data.fill_(.125)
    with torch.inference_mode():
        model._refresh_l0_hc_presum()
        fn_sum, hilo = model._l0_hc_attn_fn_sum, model._l0_hc_attn_fn_sum_hilo
        model.layers[0].hc_attn_fn.fill_(.375)
        model._refresh_l0_hc_presum()
    assert model._l0_hc_attn_fn_sum is fn_sum
    assert model._l0_hc_attn_fn_sum_hilo is hilo
    assert not fn_sum.is_inference() and not hilo.is_inference()
    assert torch.all(fn_sum == 1.5)
    assert torch.all(hilo[:24] == 1.5) and torch.count_nonzero(hilo[24:]) == 0


def test_replay_tail_prefill_aux_reuses_inverse_rms(monkeypatch):
    from types import SimpleNamespace

    model = _gate2_cpu_model()
    h = torch.randn(1, 64, 4, model.args.dim, dtype=torch.bfloat16)
    pre_attn = h[:, :, 0].contiguous()
    pre = torch.full((1, 64, 4), .25)
    post = torch.ones_like(pre)
    comb = torch.eye(4).expand(1, 64, 4, 4)
    norms, mixes, attn_args = [], [], []

    def fused(out, residual, *args, return_aux_mean=False, return_inv_rms=False, **kw):
        norms.append((return_aux_mean, return_inv_rms))
        inv = out.new_full((64, 1), len(norms))
        updated = residual + out.unsqueeze(2)
        return (updated, out, updated.mean(dim=2), inv) if return_aux_mean else (updated, out, inv)

    def compute(*args, inv_rms):
        mixes.append(None if inv_rms is None else inv_rms[0, 0].item())
        return pre, post, comb

    def attention(x, *args, skip_kv_write, **kwargs):
        attn_args.append((x, skip_kv_write))
        return torch.ones_like(x)

    monkeypatch.setattr(model._hc_impl, 'hc_post_expand_rms_norm', fused)
    for layer in model.layers[2:]:
        monkeypatch.setattr(layer, 'use_prefill_fusion', lambda h, meta: True)
        monkeypatch.setattr(layer, 'compute_hc_mixes', compute)
        monkeypatch.setattr(layer.attn, 'forward', attention)
        monkeypatch.setattr(layer.ffn, 'forward', torch.zeros_like)
        monkeypatch.setattr(layer.hc_prepost, 'post_expand', lambda x, residual, *args: residual)
        monkeypatch.setattr(layer.hc_prepost, 'pre_reduce', lambda residual, *args: residual.mean(dim=2))

    out, aux = model._run_replay_tail_eager(
        cut=2, h=h, pre_mix=pre, pre_attn_in=pre_attn, v41_meta=SimpleNamespace(is_decoding=False),
        safe_state_ids=torch.tensor([0]), caches=None, shared_state=None, rotary_pos_emb_compress=(pre_attn[0],) * 3,
        aux_layers=(3,), use_fused_mhc=False,
    )
    assert attn_args[0][0] is pre_attn and [skip for _, skip in attn_args] == [True, False]
    assert norms == [(False, True), (True, True), (False, True)]
    assert mixes == [None, 1, 2, 3]
    torch.testing.assert_close(aux, (h + 1).mean(dim=2), atol=0, rtol=0)
    torch.testing.assert_close(out, ((h + 1) + 1).mean(dim=2), atol=0, rtol=0)


def test_grouped_wo_a_reuses_explicit_counters(monkeypatch):
    from types import SimpleNamespace

    wo_a = _gate2_cpu_model().layers[0].attn.wo_a
    wo_a.enable_deterministic = False
    g, r, k = wo_a.batch, wo_a.out_features, wo_a.in_features
    canonical = torch.zeros((g, r, k), dtype=torch.float8_e4m3fn)
    scale = torch.ones(g, r // 32, k // 32)
    wo_a.set_canonical_fp8(canonical, scale, block_size=(32, 32))
    packed_w = torch.zeros((g, r // 16, k // 32, 512), dtype=torch.uint8)
    packed_s = torch.zeros_like(scale, dtype=torch.int32)

    allocations, groups, dispatched = [], [], []

    def alloc(w):
        assert not torch.is_inference_mode_enabled()
        counters = torch.zeros(w.size(0) * w.size(1), dtype=torch.int32)
        allocations.append(counters)
        return counters

    def bmm(x, w, s, out, *, counters):
        dispatched.append(counters)
        return out.zero_()

    def max_tokens(num_groups):
        groups.append(num_groups)
        return 48

    bmm._allow_cpu = True
    bmm._supports_counters_kwarg = True
    fake = SimpleNamespace(pack_wo_a_mxfp8=lambda w, s: (packed_w, packed_s), v41_wo_a_fp8_bmm=bmm,
                           alloc_wo_a_counters=alloc, get_wo_a_fp8_max_tokens=max_tokens)
    monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.kernels.cuda.v41_mxfp8_gemv', fake)
    # Emulate a CUDA packed buffer to exercise counters without initializing CUDA.
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda ten: ten.ndim == 4 and ten.dtype == torch.uint8))
    with torch.inference_mode():
        wo_a.update_weights()
        counters = wo_a._fp8_counters
        counters.fill_(3)
        wo_a.update_weights()
        x, out = torch.ones(48, g, k, dtype=torch.bfloat16), torch.empty(48, g, r, dtype=torch.bfloat16)
        wo_a(x, out)
    assert len(allocations) == 1 and groups == [g, g]
    assert wo_a._fp8_counters is counters and dispatched[0] is counters
    assert not counters.is_inference() and torch.count_nonzero(counters) == 0
    assert torch.count_nonzero(out) == 0
    wo_a.on_sleep()
    assert wo_a._fp8_counters is None


def test_prefill_mhc_fusion_includes_verify_above_shifted_cutoff():
    from types import SimpleNamespace

    layer = _gate2_cpu_model().layers[0]
    layer.enable_deterministic = False
    layer._hc_attn_fn_hi = layer._hc_ffn_fn_hi = torch.empty(0, dtype=torch.bfloat16)

    def h(tokens):
        return SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, size=lambda d: tokens if d == 1 else 5120)

    for decoding in (False, True):
        meta = SimpleNamespace(is_decoding=decoding)
        assert not layer.use_prefill_fusion(h(48), meta)
        assert layer.use_prefill_fusion(h(49), meta)


def test_replay_startup_selects_mhc_for_each_q_bucket(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
    from lmdeploy.pytorch.models.deepseek_v41 import model as mod

    model = _gate2_cpu_model()
    model.enable_deterministic = False
    model.args.index_topk = 512
    model.args.candidate_topk_blocks = 2048
    model.args.max_position_embeddings = 8704

    slots = torch.tensor([0])
    raw = _gate2_replay_meta([256], [1280])
    meta = V41AttentionMetadata.build_replay(
        raw, torch.tensor([128]), torch.tensor([1408]), slots, max_q_seqlen=128, sum_uncompressed_kv=128)
    h = torch.zeros((1, 128, 4, 16), dtype=torch.bfloat16)
    pre_attn = h[:, :, 0].contiguous()
    calls = set()

    def capture(**step):
        q = step['v41_meta'].max_q_seqlen
        assert step['h'].size(1) == q
        assert (step['shared_state'].internal_win_save is not None) == (q == 132)
        assert step['allow_capture']
        calls.add((q, step['warmup_kv'], step['use_fused_mhc'], step['write_window']))
        return pre_attn, None

    monkeypatch.setattr(model._hc_impl, 'can_use_shifted_mhc', lambda tokens, *args: tokens <= 48)
    monkeypatch.setattr(model, '_maybe_run_replay_tail_cudagraph', capture)
    model._warmup_replay_tail(
        cut=2, h=h, pre_mix=h[:, :, :, 0], pre_attn_in=pre_attn, v41_meta=meta, safe_state_ids=slots,
        caches=None, shared_state=mod.V41SharedStepState(), rotary_pos_emb_compress=(pre_attn[0],) * 3,
        aux_layers=(), use_fused_mhc=False,
    )
    assert calls == {(q, kv, False, True) for q in (128, 132) for kv in (2048, 4096, 8704)} | {
        (1, 8704, True, False),
    }


def _exercise_p1_s1_1_sp_full_cut_and_exact_aux(rank, rendezvous):
    from datetime import timedelta
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.backends.default.norm import DefaultRMSNormImpl
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager
    from lmdeploy.pytorch.models.deepseek_v41 import model as mod

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        group = dist.group.WORLD
        tp = DistGroup(rank=rank, gpu_group=group, cpu_group=group)
        dctx = DistContext(rank=rank, tp_group=tp, attn_tp_group=tp, moe_tp_group=tp, mlp_tp_group=tp,
                           dcp_group=DistGroup(), cpu_group=group, dist_config=DistConfig(tp=2))
        with get_dist_manager().context(dctx), torch.no_grad():
            model = _gate2_cpu_model(layers=4, engram=False)
            model.enable_deterministic = False
            model.args.window_size = 4
            model._decoder_replay_cut = 2
            model.get_rotary_pos_emb = lambda pos: (
                torch.ones(pos.numel(), 4), torch.zeros(pos.numel(), 4), torch.zeros(pos.numel(), 4)
            )
            model._write_cut_kv = lambda *a, **k: None
            model._get_target_aux_layers = lambda: (3,)
            model._synced_sp_min_tokens = 8
            model._any_rank_return_routed_experts = False
            dim = model.args.dim
            torch.manual_seed(17)
            model.embed.weight.data.normal_(0, 0.05)

            for lid, layer in enumerate(model.layers):
                layer.attn_norm.impl = DefaultRMSNormImpl(dim, model.args.norm_eps)
                layer.ffn_norm.impl = DefaultRMSNormImpl(dim, model.args.norm_eps)
                layer.use_prefill_fusion = lambda h, meta: False
                layer.hc_prepost.pre_reduce = lambda h, mix, dtype: (h * mix.unsqueeze(-1).to(h.dtype)).sum(dim=2)
                layer.hc_prepost.post_expand = lambda out, res, post, comb: res + out.unsqueeze(2) * 0.05
                layer.hc_prepost.hc_mixes = lambda h, fn, scale, base, eps, *a, **k: (
                    h.new_full((h.size(0), h.size(1), h.size(2)), 0.25, dtype=torch.float32),
                    h.new_ones((h.size(0), h.size(1), h.size(2)), dtype=torch.float32),
                    None,
                )

                def _make_attn(layer_id):
                    def _attn(x, *args, sp=None, **kwargs):
                        # Validate no double-gather: if SP is active, x must match sp.rows (not full T).
                        if sp is not None:
                            assert x.size(1) == sp.rows, (
                                f'layer {layer_id} got x.size(1)={x.size(1)} with sp.rows={sp.rows}'
                            )
                        return x * (1.0 + 0.02 * layer_id)
                    return _attn

                def _make_ffn(layer_id):
                    def _ffn(x, *args, sp=None, **kwargs):
                        if sp is not None:
                            assert x.size(1) == sp.rows
                        return x * (0.5 + 0.01 * layer_id)
                    return _ffn

                layer.attn.forward = _make_attn(lid)
                layer.ffn.forward = _make_ffn(lid)

            # 1. Verify _prefill_sp aux_layers gate directly for replay_cut=None vs replay_cut=2.
            fake_cuda = SimpleNamespace(is_cuda=True, size=lambda i: (1, 13)[i])
            meta_gate = _gate2_replay_meta([13], [0])
            ctx_gate = SimpleNamespace(local_adapter_ids=None, dp_meta=None)
            with patch.object(mod, '_sp_layer_supported', return_value=True), \
                 patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False):
                assert model._prefill_sp(ctx_gate, meta_gate, fake_cuda, None, (3,), None, False, False) is not None
                assert model._prefill_sp(ctx_gate, meta_gate, fake_cuda, 2, (3,), None, False, False) is not None
                assert model._prefill_sp(ctx_gate, meta_gate, fake_cuda, 2, (1,), None, False, False) is None

            # 2. Run forward() for both full_cut (decoder_mode='mask') and exact mode (replay_cut=None).
            num_tokens = 13
            tokens = [i % 200 + 3 for i in range(num_tokens)]
            helper = TestDeepseekV41TinyForward()
            state, block_caches = helper._allocate_caches(
                model, model.config, torch.device('cpu'), num_blocks=4, num_slots=2)
            for mode_name, policy, dec_mode, expect_cut in (
                ('full_cut_mask', 'hot_swa_plus_bounded_replay', 'mask', 2),
                ('exact_aux', 'exact', 'off', None),
            ):
                seen_cuts = []
                outputs = []
                for use_sp in (False, True):
                    def _fake_sp(ctx, meta, h_emb, replay_cut, aux_layers, *a, _use=use_sp):
                        seen_cuts.append(replay_cut)
                        if not _use:
                            return None
                        return mod._V41PrefillSP(h_emb.size(1), 2, rank, group)

                    ctx, kw = _make_batch_step(
                        tokens, [num_tokens], [num_tokens], [0], [[1]], state, block_caches,
                        torch.device('cpu'), is_decoding=False)
                    ctx.cache_config.swa_recovery_policy = policy
                    ctx.cache_config.encoder_swa_bounded_replay = 'off'
                    ctx.cache_config.decoder_swa_bounded_replay = dec_mode
                    with patch.object(model, '_prefill_sp', side_effect=_fake_sp), \
                         model.ctx_mgr.context(ctx):
                        out = model(**kw)
                    outputs.append(out)
                assert seen_cuts == [expect_cut, expect_cut], f'{mode_name}: got seen_cuts={seen_cuts}'
                ref, got = outputs
                torch.testing.assert_close(got['hidden_states'], ref['hidden_states'], rtol=0, atol=0)
                torch.testing.assert_close(got['aux_hidden_states'], ref['aux_hidden_states'], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_p1_s1_1_prefill_sp_full_cut_unshard_and_aux_gather(tmp_path):
    """P1-S1-1: TP2 Gloo test for full_cut SP unshard at L20 (no double-AllGather) and exact-mode aux_cat gather."""
    if not torch.distributed.is_gloo_available():
        pytest.skip('Gloo required')
    torch.multiprocessing.spawn(
        _exercise_p1_s1_1_sp_full_cut_and_exact_aux,
        args=((tmp_path / 'sp_full_cut').as_uri(),),
        nprocs=2,
    )


def test_p1_s1_3_engram_abort_invalidates_store_and_blocks_mixed_reload(tmp_path, monkeypatch):
    """P1-S1-3: Aborting an unfrozen online Engram update invalidates touched stores and blocks regular-only reload."""
    from lmdeploy.pytorch.models.deepseek_v41.engram import V41Engram

    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '0')
    model = _gate2_cpu_model(layers=4, engram=True)
    # Write a valid disk checkpoint to also verify _maybe_autoload_engram skips stale disk autoload after mutation.
    ckpt_dir = tmp_path / 'ckpt'
    _write_tiny_engram_ckpt(ckpt_dir, model.config)
    model.set_external_weights_context({'model_path': str(ckpt_dir), 'runai_uri': None, 'runai_config': None})
    model.load_external_weights(str(ckpt_dir), device='cpu')
    eng = model.layers[1].engram
    assert eng.store.is_loaded
    w_name, s_name = V41Engram.embed_tensor_names(1)
    new_w = torch.full(eng.store.weight.shape, 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn)
    new_s = torch.full(eng.store.scale.shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    # Seed regular checkpoint keys so reload can emulate full non-external recovery.
    expected_regular = model.expected_checkpoint_weight_names(include_external=False)

    # 1. Bucket 1 writes embed.weight only -> scale is invalidated immediately so mixed (B, A) cannot finalize.
    # Also verify non-Engram empty bucket skips _check_engram_manifest collective when unfrozen (P1-S1-B).
    model.begin_weight_update()
    with monkeypatch.context() as mp:
        mp.setattr(model, '_check_engram_manifest', lambda _e: pytest.fail('unexpected empty-embeds collective'))
        model.load_weights([])
    model.load_weights([(w_name, new_w)])
    assert eng.store._weight_populated is True
    assert eng.store._scale_populated is False
    assert eng.store.is_loaded is False

    # 1b. P1-S1-A: sleep(1) during open online update aborts it, and wakeup() MUST NOT reload stale disk ckpt A.
    model.on_sleep(1)
    assert model._in_online_weight_update is False and model._online_update_aborted is True
    assert eng.store._weight_populated is False and eng.store._scale_populated is False
    model.on_wakeup()
    assert eng.store.is_loaded is False and eng.store._mutated_online is True

    # 2. Explicit abort_weight_update after partial write clears both halves and removes external keys.
    model.begin_weight_update()
    model.load_weights([(w_name, new_w)])
    model.abort_weight_update()
    assert eng.store._weight_populated is False
    assert eng.store._scale_populated is False
    assert eng.store.is_loaded is False
    assert w_name not in model._loaded_external_keys and s_name not in model._loaded_external_keys
    model.on_sleep(1)
    model.on_wakeup()
    assert eng.store.is_loaded is False and eng.store._mutated_online is True

    # 3. Regular-only reload MUST fail validate_external_weights_ready (and must NOT autoload stale disk ckpt).
    model.begin_weight_update()
    model._loaded_checkpoint_keys.update(expected_regular)
    with pytest.raises(RuntimeError, match='external Engram weights are not loaded'):
        model.process_weights_after_loading()
    assert eng.store.is_loaded is False

    # 4. Reloading complete Engram pair (weight + scale) recovers cleanly.
    model.begin_weight_update()
    model._loaded_checkpoint_keys.update(expected_regular)
    model.load_weights([(w_name, new_w), (s_name, new_s)])
    model.process_weights_after_loading()
    assert eng.store.is_loaded is True
    assert 1 in model._last_update_touched_engram_layers

    # 5. Post-finalize, pre-commit abort (e.g. peer vote / graph refresh failure) ALSO invalidates touched Engram.
    model.abort_weight_update()
    assert eng.store.is_loaded is False
    assert eng.store._weight_populated is False and eng.store._scale_populated is False

    # 6. Full reload + finalize + commit clears _last_update_touched_engram_layers so idle abort is a no-op.
    model.begin_weight_update()
    model._loaded_checkpoint_keys.update(expected_regular)
    model.load_weights([(w_name, new_w), (s_name, new_s)])
    model.process_weights_after_loading()
    model.commit_weight_update()
    assert not model._last_update_touched_engram_layers
    model.abort_weight_update()
    assert eng.store.is_loaded is True


def test_decoder_replay_min_dropped_boundary_under_resolved_cache_config(monkeypatch):
    """Resolved default CacheConfig honors min_dropped=64 (191 intact vs 192
    compacted); explicit compact overrides."""
    from types import SimpleNamespace

    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.configurations.deepseek_v41 import update_cache_config
    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
    from lmdeploy.pytorch.models.patch import build_model_context

    monkeypatch.delenv('LMDEPLOY_V41_DECODER_SWA_BOUNDED_REPLAY', raising=False)
    monkeypatch.delenv('LMDEPLOY_V41_SWA_RECOVERY_POLICY', raising=False)
    monkeypatch.setattr(envs, 'v41_decoder_swa_bounded_replay', None)
    monkeypatch.setattr(envs, 'v41_decoder_replay', True)
    monkeypatch.setattr(envs, 'v41_decoder_replay_min_dropped', 64)

    cfg = _make_tiny_v41_config(num_layers=6, quantized=False)
    cfg.compress_ratios = [0, 2, 1, 1, 1, 1]
    cfg.text_config.compress_ratios = [0, 2, 1, 1, 1, 1]
    cfg.kv_source_layer_ids = [1, 2]
    cfg.text_config.kv_source_layer_ids = [1, 2]
    cfg.index_source_layer_ids = [1, 2, 3, 4, 5]
    cfg.text_config.index_source_layer_ids = [1, 2, 3, 4, 5]
    cfg.sliding_window = 128
    cfg.text_config.sliding_window = 128

    bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False)
    ctx_mgr = StepContextManager(bm_ctx)
    with build_model_context(bm_ctx):
        model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device='cpu')

    slot = torch.tensor([0], dtype=torch.long)

    def _meta_and_ctx(q_len: int, cache_cfg):
        pages = (q_len + 63) // 64
        bo = torch.arange(pages, dtype=torch.int32).view(1, pages)
        q_t = torch.tensor([q_len], dtype=torch.int32)
        kv_t = torch.tensor([q_len], dtype=torch.int32)
        attn_m = SimpleNamespace(
            q_seqlens=q_t,
            kv_seqlens=kv_t,
            cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32),
            block_offsets=bo,
        )
        step_m = SimpleNamespace(
            is_decoding=False,
            cache_config=cache_cfg,
            max_q_seqlen=q_len,
            max_kv_seqlen=q_len,
            sum_kv_seqlen=q_len,
            q_start_loc=torch.tensor([0], dtype=torch.int32),
        )
        meta = V41AttentionMetadata.from_step_context(attn_m, step_m, window_size=128, slot=slot)
        ctx = SimpleNamespace(
            require_all_logits=False,
            has_logits_indices=False,
            dp_meta=None,
            enable_microbatch=False,
            is_chunk=False,
            is_last_chunk=True,
            cache_config=cache_cfg,
            block_offsets=bo,
        )
        return ctx, meta

    # 1. Resolved default CacheConfig (hot_swa_plus_bounded_replay -> decoder_swa_bounded_replay='compact',
    #    _decoder_swa_replay_explicit=False): 191 stays intact (63 < 64), 192 compacts to 128 (64 >= 64).
    ccfg_default = CacheConfig(
        max_batches=4, block_size=64, num_cpu_blocks=2, num_gpu_blocks=8, window_size=-1,
        swa_recovery_policy='hot_swa_plus_bounded_replay',
    )
    update_cache_config(ccfg_default)
    update_cache_config(ccfg_default)  # idempotent
    assert ccfg_default.decoder_swa_bounded_replay == 'compact'
    assert ccfg_default._decoder_swa_replay_explicit is False

    ctx_191, meta_191 = _meta_and_ctx(191, ccfg_default)
    assert model._build_decoder_replay_plan(ctx_191, meta_191, slot, 1) is None

    ctx_192, meta_192 = _meta_and_ctx(192, ccfg_default)
    plan_192 = model._build_decoder_replay_plan(ctx_192, meta_192, slot, 1)
    assert plan_192 is not None and plan_192.rows is not None and plan_192.rows.numel() == 128
    assert plan_192.rows.tolist() == list(range(64, 192))

    # 2. Explicit decoder_swa_bounded_replay='compact' sets _decoder_swa_replay_explicit=True -> min_dropped=1.
    ccfg_explicit = CacheConfig(
        max_batches=4, block_size=64, num_cpu_blocks=2, num_gpu_blocks=8, window_size=-1,
        swa_recovery_policy='hot_swa_plus_bounded_replay',
        decoder_swa_bounded_replay='compact',
    )
    update_cache_config(ccfg_explicit)
    assert ccfg_explicit.decoder_swa_bounded_replay == 'compact'
    assert ccfg_explicit._decoder_swa_replay_explicit is True
    ctx_191_exp, meta_191_exp = _meta_and_ctx(191, ccfg_explicit)
    plan_191_exp = model._build_decoder_replay_plan(ctx_191_exp, meta_191_exp, slot, 1)
    assert plan_191_exp is not None and plan_191_exp.rows is not None and plan_191_exp.rows.numel() == 128

    # 3. Raw stub without update_cache_config preserves existing fallback semantics.
    stub_compact = SimpleNamespace(block_size=64, decoder_swa_bounded_replay='compact')
    ctx_stub, meta_stub = _meta_and_ctx(191, stub_compact)
    plan_stub = model._build_decoder_replay_plan(ctx_stub, meta_stub, slot, 1)
    assert plan_stub is not None and plan_stub.rows is not None and plan_stub.rows.numel() == 128
