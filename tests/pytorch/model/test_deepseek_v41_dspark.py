# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config
from lmdeploy.pytorch.consts import V4_PACKED_TOKEN_DIM
from lmdeploy.pytorch.model_inputs import BuildModelContext, SpecModelBuildContext, StepContextManager
from lmdeploy.pytorch.models.deepseek_v41.dspark import (
    V41_DSPARK_WINDOW_KV_CACHE_NAME,
    DeepseekV41DSparkModel,
    DSparkConfidenceHead,
    _unpack_window_tokens_fp8_ref,
    build_dspark_draft_sparse_indices,
    build_v41_dspark_model_config,
    compute_v41_dspark_ring_capacity,
    is_deepseek_v41_bundled_dspark,
    prepare_v41_dspark_hf_config,
)
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.spec_decode.dspark_utils import (
    parse_dspark_config,
    prepare_dspark_hf_config,
    validate_dspark_target_config,
)


def _first_accessible_dir(*paths: str | None) -> Path:
    """Return the first existing, traversable meta dir containing config.json,
    ignoring OSError on unreadable parents."""
    for p in paths:
        if not p:
            continue
        try:
            if (Path(p) / 'config.json').is_file():
                return Path(p)
        except OSError:  # py<=3.12: is_file() raises on unreadable parents
            pass
    return Path('nonexistent-meta-dir')


META_DIR = _first_accessible_dir(
    os.environ.get('LMDEPLOY_DSV41_TEST_META'),
    '/work/scratch/meta',
    '/tmp/daixu_v41/dspark-av/meta',
    '/home/daixu/GLM5.3-flash/ds-v41-flash-work/meta',
)
META_CONFIG = META_DIR / 'config.json'
META_INDEX = META_DIR / 'model.safetensors.index.json'
HAS_META = META_CONFIG.is_file() and META_INDEX.is_file()
HAS_CUDA = torch.cuda.is_available()
HAS_FP8_CUDA = HAS_CUDA and torch.cuda.get_device_capability() >= (8, 9)
HAS_SM90 = HAS_CUDA and torch.cuda.get_device_capability()[0] >= 9


def _make_tiny_v41_bundled_hf_config(
    *,
    num_layers: int = 8,
    num_mtp_layers: int = 3,
    hidden_size: int = 256,
    moe_inter: int = 128,
    num_heads: int = 8,
    head_dim: int = 512,
    q_lora_rank: int = 64,
    o_lora_rank: int = 64,
    o_groups: int = 4,
    vocab_size: int = 256,
    sliding_window: int = 128,
    dspark_block_size: int = 5,
    dspark_markov_rank: int = 32,
    dspark_n_routed_experts: int = 8,
    dspark_num_experts_per_tok: int = 3,
    quantized: bool = False,
):
    quant_cfg = None
    if quantized:
        quant_cfg = {
            'quant_method': 'fp8',
            'activation_scheme': 'dynamic',
            'weight_block_size': [32, 32],
            'scale_fmt': 'ue8m0',
            'expert_dtype': 'fp4',
        }
    target_ids = [num_layers - 3, num_layers - 2, num_layers - 1]
    return DeepseekV41Config(
        architectures=['DeepseekV41ForCausalLM'],
        dtype='bfloat16',
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        image_token_id=vocab_size - 1,
        quantization_config=quant_cfg,
        text_config={
            'model_type': 'deepseek_v41_text',
            'vocab_size': vocab_size,
            'hidden_size': hidden_size,
            'moe_intermediate_size': moe_inter,
            'num_hidden_layers': num_layers,
            'num_attention_heads': num_heads,
            'num_key_value_heads': 1,
            'head_dim': head_dim,
            'qk_rope_head_dim': 64,
            'q_lora_rank': q_lora_rank,
            'o_lora_rank': o_lora_rank,
            'o_groups': o_groups,
            'hidden_act': 'silu',
            'swiglu_limit': 10.0,
            'rms_norm_eps': 1e-20,
            'attention_bias': False,
            'tie_word_embeddings': False,
            'max_position_embeddings': 4096,
            'rope_theta': 10000,
            'n_routed_experts': 16,
            'n_shared_experts': 1,
            'num_experts_per_tok': 6,
            'scoring_func': 'sqrtsoftplus',
            'norm_topk_prob': True,
            'routed_scaling_factor': 1.5,
            'sliding_window': sliding_window,
            'compress_ratios': [0] * (num_layers + num_mtp_layers),
            'kv_source_layer_ids': [],
            'index_source_layer_ids': [],
            'index_n_heads': 8,
            'index_head_dim': 64,
            'index_topk': 16,
            'hc_mult': 4,
            'hc_sinkhorn_iters': 4,
            'hc_eps': 1e-6,
            'engram_layer_ids': [],
            'num_nextn_predict_layers': num_mtp_layers,
            'dspark_block_size': dspark_block_size,
            'dspark_noise_token_id': vocab_size - 2,
            'dspark_target_layer_ids': target_ids,
            'dspark_markov_rank': dspark_markov_rank,
            'dspark_n_routed_experts': dspark_n_routed_experts,
            'dspark_num_experts_per_tok': dspark_num_experts_per_tok,
        },
    )


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    return (weight.float() * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps))).to(x.dtype)


def _ref_rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000.0, inverse: bool = False) -> torch.Tensor:
    dim = x.size(-1)
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=x.device) / dim))
    angles = torch.outer(positions.float().reshape(-1), freqs)
    cis = torch.polar(torch.ones_like(angles), angles)
    if inverse:
        cis = cis.conj()
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if xc.ndim == 3:
        cis = cis.view(xc.size(0), 1, -1)
    else:
        cis = cis.view(1, xc.size(1), 1, -1)
    return torch.view_as_real(xc * cis).flatten(-2).to(x.dtype)


def _build_synthetic_dspark_model(device: str = 'cpu', *, num_heads: int = 8, enable_conf: bool = True,
                                  with_markov: bool = True, sample_method: str = 'greedy'):
    raw_cfg = _make_tiny_v41_bundled_hf_config(num_heads=num_heads, quantized=False)
    draft_hf = prepare_v41_dspark_hf_config(raw_cfg)
    draft_hf.enable_confidence_head = enable_conf
    draft_hf.confidence_head_with_markov = with_markov
    draft_hf.dspark_draft_sample_method = sample_method
    dspark_cfg = parse_dspark_config(draft_hf, num_speculative_tokens=5, target_num_layers=8)
    for k, v in (
        ('markov_rank', dspark_cfg.markov_rank),
        ('markov_head_type', dspark_cfg.markov_head_type),
        ('draft_vocab_size', dspark_cfg.draft_vocab_size),
        ('dspark_sample_from_anchor', dspark_cfg.sample_from_anchor),
        ('dspark_draft_query_len', dspark_cfg.draft_query_len),
        ('dspark_num_speculative_tokens', 5),
    ):
        setattr(draft_hf, k, v)

    build_ctx = BuildModelContext(
        enable_deterministic=True,
        spec_model_ctx=SpecModelBuildContext(
            target_aux_hidden_state_layers=dspark_cfg.target_layer_ids,
            speculative_mask_token_id=dspark_cfg.mask_token_id,
        ),
    )
    ctx_mgr = StepContextManager(build_ctx)
    with build_model_context(build_ctx):
        model = DeepseekV41DSparkModel(draft_hf, ctx_mgr, dtype=torch.bfloat16, device=device)

    # Populate deterministic finite weights via explicit initialization.
    torch.manual_seed(42)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dtype in (torch.float32, torch.bfloat16, torch.float16):
                if 'norm' in name:
                    param.fill_(1.0)
                elif 'hc_' in name and 'scale' in name:
                    param.fill_(0.05)
                elif 'hc_' in name and 'base' in name:
                    param.zero_()
                elif 'attn_sink' in name:
                    param.fill_(-1.0)
                else:
                    param.copy_(torch.randn(param.shape, dtype=torch.float32, device=device).to(param.dtype) * 0.02)
            elif param.dtype == torch.int8:
                param.fill_(0x22)
            elif param.dtype == torch.float8_e8m0fnu:
                param.view(torch.uint8).fill_(125)
            elif param.dtype == torch.uint8:
                param.fill_(0x22 if 'weight' in name else 125)
        # Keep context_wkv_proj weights identical to each stage's wkv slice in wq_a_wkv.
        q_rank = model.args.q_lora_rank
        head_dim = model.args.head_dim
        for sid, layer in enumerate(model.layers):
            wkv_slice = layer.attn.wq_a_wkv.weight[q_rank : q_rank + head_dim]
            model.context_wkv_proj.weight[sid * head_dim : (sid + 1) * head_dim].copy_(wkv_slice)
    model.update_weights()

    embed = torch.nn.Embedding(model.args.vocab_size, model.args.dim, dtype=torch.bfloat16, device=device)
    head = torch.nn.Linear(model.args.dim, model.args.vocab_size, bias=False, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        embed.weight.copy_(torch.randn_like(embed.weight) * 0.05)
        head.weight.copy_(torch.randn_like(head.weight) * 0.05)
    model.set_input_embeddings(embed)
    model.set_output_head(head)
    return model, ctx_mgr, draft_hf


def _split_window_regions(window_state: torch.Tensor, window_size: int = 128):
    """Split FlashMLA 584B flat cache ``[L, S, R, 584]`` into Region A (0..W-1)
    & Region B (W..R-1) bytes."""
    n_layers, n_slots, ring_cap, packed_dim = window_state.shape
    flat = window_state.view(torch.uint8).reshape(n_layers, n_slots, ring_cap * packed_dim)
    nope_rope = flat[:, :, : ring_cap * 576].reshape(n_layers, n_slots, ring_cap, 576)
    scales = flat[:, :, ring_cap * 576 :].reshape(n_layers, n_slots, ring_cap, 8)
    reg_a = (nope_rope[:, :, :window_size, :].clone(), scales[:, :, :window_size, :].clone())
    reg_b = (nope_rope[:, :, window_size:, :].clone(), scales[:, :, window_size:, :].clone())
    return reg_a, reg_b


def _make_step_ctx(ctx_mgr, *, input_ids, position_ids, q_seqlens, kv_seqlens, state_offsets, window_state,
                   is_decoding: bool, accepted_lengths=None):
    attn_meta = SimpleNamespace(
        is_decoding=is_decoding,
        q_seqlens=q_seqlens,
        kv_seqlens=kv_seqlens,
        block_offsets=torch.zeros((q_seqlens.numel(), 1), dtype=torch.int32, device=input_ids.device),
    )
    return SimpleNamespace(
        input_ids=input_ids,
        position_ids=position_ids,
        q_seqlens=q_seqlens,
        kv_seqlens=kv_seqlens,
        state_offsets=state_offsets,
        attn_metadata=attn_meta,
        named_state_caches={V41_DSPARK_WINDOW_KV_CACHE_NAME: window_state},
        block_caches={},
        accepted_lengths=accepted_lengths,
    )


def test_ring_capacity_never_134_and_two_region_aligned():
    cap = compute_v41_dspark_ring_capacity(window_size=128, block_size=5)
    assert cap == 144
    assert cap != 134
    assert cap % 16 == 0
    assert (cap * V4_PACKED_TOKEN_DIM) % 128 == 0
    assert (cap * 576) % 1024 == 0
    assert (cap * 8) % 128 == 0


@pytest.mark.skipif(not HAS_META, reason='Real DeepSeek-V4.1 meta files not available.')
def test_real_meta_config_and_exact_2401_key_zero_restream_manifest():
    raw_dict = json.loads(META_CONFIG.read_text())
    assert is_deepseek_v41_bundled_dspark(raw_dict) is True
    # Legacy DeepSeek-V4 remains rejected by V4.1 detector.
    assert is_deepseek_v41_bundled_dspark({'model_type': 'deepseek_v4', 'dspark_block_size': 5}) is False

    target_hf = DeepseekV41Config(**raw_dict)
    draft_hf = prepare_dspark_hf_config(DeepseekV41Config(**raw_dict))
    assert draft_hf.architectures == ['DeepseekV41DSparkModel']
    assert draft_hf.model_type == 'deepseek_v41_dspark'
    # Separate draft MoE dimensions (128 experts, top-3) vs target (384, top-6).
    assert draft_hf.n_routed_experts == 128
    assert draft_hf.num_experts_per_tok == 3
    assert target_hf.text_config.n_routed_experts == 384
    assert target_hf.text_config.num_experts_per_tok == 6
    assert draft_hf.target_layer_ids == [37, 38, 39]

    dspark_cfg = parse_dspark_config(draft_hf, num_speculative_tokens=5, target_num_layers=40)
    validate_dspark_target_config(draft_hf, target_hf, dspark_cfg)
    assert dspark_cfg.bundled_draft is True
    assert dspark_cfg.target_layer_ids == (37, 38, 39)
    assert dspark_cfg.mask_token_id == 128799
    assert dspark_cfg.markov_rank == 256
    assert dspark_cfg.sample_from_anchor is True
    assert dspark_cfg.draft_query_len == 5
    assert dspark_cfg.verify_block_len == 6
    assert dspark_cfg.ring_storage_capacity == 144
    assert dspark_cfg.enable_confidence_head is True
    assert dspark_cfg.confidence_head_with_markov is True
    assert dspark_cfg.adaptive_verification_uses_draft_logits is False

    mcfg = build_v41_dspark_model_config(draft_hf, num_spec_tokens=5)
    assert mcfg.num_layers == 3
    assert mcfg.use_standard_kv_cache is False
    assert mcfg.v4_ring_storage_capacity == 144
    assert len(mcfg.state_cache_specs) == 1
    spec = mcfg.state_cache_specs[0]
    assert spec.name == V41_DSPARK_WINDOW_KV_CACHE_NAME
    assert tuple(spec.shape) == (144, V4_PACKED_TOKEN_DIM)
    assert spec.layer_ids == [0, 1, 2]
    assert spec.prefix_checkpoint is True

    # Meta-device instantiation checks exact 2,401-key manifest & 3-shard filter.
    for k, v in (
        ('markov_rank', 256),
        ('markov_head_type', 'vanilla'),
        ('draft_vocab_size', 129280),
        ('dspark_sample_from_anchor', True),
        ('dspark_draft_query_len', 5),
        ('dspark_num_speculative_tokens', 5),
    ):
        setattr(draft_hf, k, v)
    build_ctx = BuildModelContext(
        spec_model_ctx=SpecModelBuildContext(
            target_aux_hidden_state_layers=(37, 38, 39),
            speculative_mask_token_id=128799,
        )
    )
    with build_model_context(build_ctx):
        meta_model = DeepseekV41DSparkModel(
            draft_hf, StepContextManager(build_ctx), dtype=torch.bfloat16, device='meta'
        )

    wm = json.loads(META_INDEX.read_text())['weight_map']
    used_keys = {k for k in wm if not meta_model.is_unused_checkpoint_weight(k)}
    used_shards = sorted({wm[k] for k in used_keys})
    assert used_shards == [
        'model-00044-of-00048.safetensors',
        'model-00045-of-00048.safetensors',
        'model-00046-of-00048.safetensors',
    ]
    assert len(used_keys) == 2401
    expected = meta_model.expected_checkpoint_weight_names()
    assert expected == used_keys


def test_confidence_head_fp32_standalone_cpu():
    head_m = DSparkConfidenceHead(hidden_size=32, markov_rank=8, with_markov=True, device='cpu')
    assert head_m.proj.weight.dtype == torch.float32
    assert head_m.input_dim == 40
    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    m = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    logits = head_m(x, m)
    ref = F.linear(torch.cat([x.float(), m.float()], dim=-1), head_m.proj.weight).squeeze(-1)
    assert logits.dtype == torch.float32
    torch.testing.assert_close(logits, ref, atol=1e-6, rtol=1e-6)
    head_no_m = DSparkConfidenceHead(hidden_size=32, markov_rank=8, with_markov=False, device='cpu')
    assert head_no_m.input_dim == 32
    assert head_no_m(x, None).shape == (2, 5)


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA backend required for DeepseekV41 RMSNorm/MoE.')
def test_confidence_head_fp32_pre_norm_and_input_token_markov_alignment():
    dev = 'cuda' if HAS_CUDA else 'cpu'
    model, _, _ = _build_synthetic_dspark_model(dev, enable_conf=True, with_markov=True)
    # Load BF16 checkpoint weight into FP32 confidence_head.
    bf16_w = torch.randn(1, model.args.dim + model.markov_head.markov_rank, dtype=torch.bfloat16, device=dev) * 0.25
    model.load_weights([('mtp.2.confidence_head.proj.weight', bf16_w)])
    assert model.confidence_head is not None
    assert model.confidence_head.proj.weight.dtype == torch.float32
    torch.testing.assert_close(model.confidence_head.proj.weight, bf16_w.float(), atol=0, rtol=0)

    bsz, q_len = 2, 5
    torch.manual_seed(7)
    collapsed_h = torch.randn(1, bsz * q_len, model.args.dim, dtype=torch.bfloat16, device=dev)
    input_ids = torch.full((1, bsz * q_len), model.config.mask_token_id, dtype=torch.long, device=dev)
    anchors = torch.tensor([11, 27], dtype=torch.long, device=dev)
    input_ids.view(bsz, q_len)[:, 0] = anchors

    proposal_ids, confidences, _ = model.sample_proposal(collapsed_h, input_ids)
    assert confidences is not None
    assert confidences.dtype == torch.float32
    assert confidences.shape == (bsz, q_len)

    # Exact reference from meta/inference/model.py:1140-1159.
    x = collapsed_h.view(bsz, q_len, model.args.dim)
    ref_base = model.get_output_head()(_ref_rms_norm(x, model.norm.weight, model.args.norm_eps))
    ref_prev = anchors.clone()
    ref_ids = []
    ref_embeds = []
    for i in range(q_len):
        emb_i = model.markov_head.markov_w1(ref_prev)
        ref_embeds.append(emb_i)
        bias_i = model.markov_head.markov_w2(emb_i)
        tok_i = (ref_base[:, i] + bias_i).argmax(dim=-1)
        ref_ids.append(tok_i)
        ref_prev = tok_i
    ref_proposal = torch.stack(ref_ids, dim=1)
    ref_markov = torch.stack(ref_embeds, dim=1)
    # PRE-NORM x concatenated with INPUT-token markov_embed in FP32!
    ref_conf = torch.sigmoid(F.linear(torch.cat([x.float(), ref_markov.float()], dim=-1), bf16_w.float()).squeeze(-1))

    torch.testing.assert_close(proposal_ids, ref_proposal, atol=0, rtol=0)
    torch.testing.assert_close(confidences, ref_conf, atol=1e-5, rtol=1e-5)

    # Prove post-norm x would diverge (guards against P0 norm(x) bug).
    norm_x_f = _ref_rms_norm(x, model.norm.weight, model.args.norm_eps).float()
    wrong_norm_conf = torch.sigmoid(
        F.linear(torch.cat([norm_x_f, ref_markov.float()], dim=-1), bf16_w.float()).squeeze(-1)
    )
    assert (confidences - wrong_norm_conf).abs().max().item() > 1e-3

    # Verify confidence_head_with_markov=False uses dim=hidden_size.
    head_no_m = DSparkConfidenceHead(model.args.dim, model.markov_head.markov_rank, with_markov=False, device=dev)
    assert head_no_m.input_dim == model.args.dim
    out_no_m = head_no_m(x, None)
    assert out_no_m.shape == (bsz, q_len) and out_no_m.dtype == torch.float32

    # Verify missing confidence_head weight gracefully disables head instead of crashing.
    model2, _, _ = _build_synthetic_dspark_model(dev, enable_conf=True)
    model2._loaded_checkpoint_keys = model2.expected_checkpoint_weight_names() - {'mtp.2.confidence_head.proj.weight'}
    model2._confidence_head_loaded = False
    model2.process_weights_after_loading()
    assert model2.confidence_head is None


@pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for DeepSeek-V4.1 FlashMLA/FP8 draft forward.')
def test_two_region_ring_context_tail_slice_wraparound_bidirectional_and_no_shared_param_dup():
    dev = 'cuda' if HAS_CUDA else 'cpu'
    model, ctx_mgr, _ = _build_synthetic_dspark_model(dev)
    # Shared embed/head must NOT appear in draft named_parameters().
    param_names = set(dict(model.named_parameters()).keys())
    assert not any('embed' in n and 'markov_head' not in n for n in param_names)
    assert not any(n.startswith('_shared_') for n in param_names)

    num_slots = 4
    ring_cap = model.ring_storage_capacity
    assert ring_cap == 144
    window_state = torch.zeros(
        (model.num_stages, num_slots, ring_cap, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=dev
    )

    # 1) Long prefill S=200 -> tail-128 slice populates Region A [0..127], leaves Region B zero.
    seq_len = 200
    target_h = torch.randn(seq_len, model.args.dim * 3, dtype=torch.bfloat16, device=dev)
    pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev)
    state_ids = torch.tensor([1], dtype=torch.long, device=dev)
    ctx_pf = _make_step_ctx(
        ctx_mgr,
        input_ids=torch.zeros((1, seq_len), dtype=torch.long, device=dev),
        position_ids=pos_ids.unsqueeze(0),
        q_seqlens=torch.tensor([seq_len], dtype=torch.long, device=dev),
        kv_seqlens=torch.tensor([seq_len], dtype=torch.long, device=dev),
        state_offsets=state_ids,
        window_state=window_state,
        is_decoding=False,
    )
    with ctx_mgr.context(ctx_pf):
        model.precompute_and_store_context_kv(
            target_h, pos_ids, attn_metadata=ctx_pf.attn_metadata, max_q_seqlen=seq_len
        )

    # Region B (128..135 payloads AND scales) must remain completely untouched after context materialization.
    reg_a_pf, reg_b_pf = _split_window_regions(window_state)
    assert int(reg_b_pf[0][:, 1].sum().item()) == 0
    assert int(reg_b_pf[1][:, 1].sum().item()) == 0
    # Unused slot 0 remains untouched.
    assert int(window_state[:, 0, :, :].view(torch.uint8).sum().item()) == 0

    # Verify exact tail-128 content at wrapped ring positions (72..199 mod 128).
    main_x_tail = model.project_target_hidden(target_h[-128:])
    all_kv_tail = model.context_wkv_proj(main_x_tail).split(model.args.head_dim, dim=-1)
    ref_stage0_kv = model.layers[0].attn.kv_norm(all_kv_tail[0])
    ref_stage0_kv[..., -64:] = _ref_rope(ref_stage0_kv[..., -64:].unsqueeze(1), pos_ids[-128:]).squeeze(1)
    unpacked_s0 = _unpack_window_tokens_fp8_ref(window_state[0])  # [S, 144, 512]
    ring_order = (pos_ids[-128:] % 128).long()
    torch.testing.assert_close(unpacked_s0[1, ring_order], ref_stage0_kv.float(), atol=5e-2, rtol=5e-2)

    # 2) Decode verify with accepted_lengths=2 out of 6 -> rows 2..5 MUST NOT write to Region A!
    reg_a_before, _ = _split_window_regions(window_state)
    verify_h = torch.randn(6, model.args.dim * 3, dtype=torch.bfloat16, device=dev)
    verify_pos = torch.arange(200, 206, dtype=torch.long, device=dev)
    ctx_dec = _make_step_ctx(
        ctx_mgr,
        input_ids=torch.zeros((1, 6), dtype=torch.long, device=dev),
        position_ids=verify_pos.unsqueeze(0),
        q_seqlens=torch.tensor([6], dtype=torch.long, device=dev),
        kv_seqlens=torch.tensor([206], dtype=torch.long, device=dev),
        state_offsets=state_ids,
        window_state=window_state,
        is_decoding=False,
        accepted_lengths=torch.tensor([2], dtype=torch.long, device=dev),
    )
    with ctx_mgr.context(ctx_dec):
        model.precompute_and_store_context_kv(verify_h, verify_pos, attn_metadata=ctx_dec.attn_metadata, max_q_seqlen=6)
    reg_a_after_dec, _ = _split_window_regions(window_state)
    # Positions 202..205 mod 128 = 74..77 must remain bit-identical to pre-step Region A (both payload & scale)!
    for rej_pos in range(202, 206):
        r = rej_pos % 128
        assert torch.equal(reg_a_after_dec[0][:, 1, r], reg_a_before[0][:, 1, r])
        assert torch.equal(reg_a_after_dec[1][:, 1, r], reg_a_before[1][:, 1, r])

    # 3) Draft query forward: Region A (payload + scales) MUST remain bit-identical before & after query forward!
    reg_a_pre_query, _ = _split_window_regions(window_state)
    q_ids = torch.tensor([[15, 254, 254, 254, 254]], dtype=torch.long, device=dev)
    q_pos = torch.arange(202, 207, dtype=torch.long, device=dev).unsqueeze(0)
    ctx_q = _make_step_ctx(
        ctx_mgr,
        input_ids=q_ids,
        position_ids=q_pos,
        q_seqlens=torch.tensor([5], dtype=torch.long, device=dev),
        kv_seqlens=torch.tensor([207], dtype=torch.long, device=dev),
        state_offsets=state_ids,
        window_state=window_state,
        is_decoding=True,
    )
    with ctx_mgr.context(ctx_q):
        out1 = model(q_ids, q_pos, attn_metadata=ctx_q.attn_metadata, state_ids=state_ids)
    reg_a_post_query, _ = _split_window_regions(window_state)
    assert torch.equal(reg_a_post_query[0][:, 1], reg_a_pre_query[0][:, 1])
    assert torch.equal(reg_a_post_query[1][:, 1], reg_a_pre_query[1][:, 1])
    assert out1['draft_token_ids'].shape == (1, 5)
    assert out1['draft_confidences'].shape == (1, 5)
    assert ((out1['draft_confidences'] >= 0.0) & (out1['draft_confidences'] <= 1.0)).all()

    # 4) Bidirectional attention check: perturbing query token 4 changes hidden state at token 1!
    q_ids_pert = q_ids.clone()
    q_ids_pert[0, 4] = 99
    with ctx_mgr.context(ctx_q):
        out2 = model(q_ids_pert, q_pos, attn_metadata=ctx_q.attn_metadata, state_ids=state_ids)
    diff_tok1 = (out1['hidden_states'][0, 1] - out2['hidden_states'][0, 1]).abs().max().item()
    assert diff_tok1 > 1e-4, f'Expected bidirectional draft attention (token 4 -> token 1), got diff={diff_tok1}'


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA backend required for DeepseekV41 RMSNorm/MoE.')
def test_probabilistic_mixed_greedy_gumbel_sampling():
    dev = 'cuda' if HAS_CUDA else 'cpu'
    model, _, _ = _build_synthetic_dspark_model(dev, sample_method='probabilistic')
    bsz, q_len = 2, 5
    torch.manual_seed(123)
    h = torch.randn(1, bsz * q_len, model.args.dim, dtype=torch.bfloat16, device=dev)
    ids = torch.full((1, bsz * q_len), model.config.mask_token_id, dtype=torch.long, device=dev)
    ids.view(bsz, q_len)[:, 0] = torch.tensor([5, 9], device=dev)

    greedy_ids, greedy_conf, _ = model.sample_proposal(h, ids)
    gen = torch.Generator(device=dev).manual_seed(999)
    temp = torch.tensor([0.0, 0.8], dtype=torch.float32, device=dev)
    is_greedy = torch.tensor([True, False], dtype=torch.bool, device=dev)
    prob_ids, prob_conf, draft_probs = model.sample_proposal(
        h, ids, temperature=temp, is_greedy=is_greedy, return_draft_probs=True, generator=gen
    )
    # Row 0 is greedy -> must match greedy path bit-exact!
    torch.testing.assert_close(prob_ids[0], greedy_ids[0], atol=0, rtol=0)
    torch.testing.assert_close(prob_conf[0], greedy_conf[0], atol=1e-6, rtol=1e-6)
    assert draft_probs is not None and draft_probs.shape == (bsz, q_len, model.args.vocab_size)
    torch.testing.assert_close(draft_probs.sum(dim=-1), torch.ones(bsz, q_len, device=dev), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for FlashMLA/FP8 draft attention.')
def test_cuda_two_region_indices_flashmla_and_cudagraph_parity():
    device = 'cuda'
    # 1) Triton vs CPU bit-exact two-region index builder across wrap-around + padded slots.
    hist = torch.tensor([0, 7, 128, 129, 256, 512], dtype=torch.long, device=device)
    slots = torch.tensor([0, 2, 1, 3, -1, 0], dtype=torch.long, device=device)
    idx_gpu, len_gpu = build_dspark_draft_sparse_indices(hist, slots, query_len=5, window_size=128, ring_capacity=144)
    idx_cpu, len_cpu = build_dspark_draft_sparse_indices(
        hist.cpu(), slots.cpu(), query_len=5, window_size=128, ring_capacity=144
    )
    assert torch.equal(idx_gpu.cpu(), idx_cpu)
    assert torch.equal(len_gpu.cpu(), len_cpu)

    # 2) FlashMLA CUDA sparse attention vs exact FP32 sparse attention reference on GPU
    #    for BOTH TP8 head count (h_q=8, padded to 64) AND DP8 head count (h_q=64, unpadded)!
    for num_heads in (8, 64):
        model_gpu, ctx_gpu, _ = _build_synthetic_dspark_model('cuda', num_heads=num_heads)
        num_slots = 4
        ring_cap = model_gpu.ring_storage_capacity
        win_gpu = torch.zeros((3, num_slots, ring_cap, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=device)

        torch.manual_seed(2026 + num_heads)
        prefill_len = 140
        target_h_gpu = torch.randn(prefill_len, model_gpu.args.dim * 3, dtype=torch.bfloat16, device=device)
        pos_gpu = torch.arange(prefill_len, dtype=torch.long, device=device)
        s_gpu = torch.tensor([2], dtype=torch.long, device=device)

        c_pf_gpu = _make_step_ctx(
            ctx_gpu,
            input_ids=torch.zeros((1, prefill_len), dtype=torch.long, device=device),
            position_ids=pos_gpu.unsqueeze(0),
            q_seqlens=torch.tensor([prefill_len], device=device),
            kv_seqlens=torch.tensor([prefill_len], device=device),
            state_offsets=s_gpu,
            window_state=win_gpu,
            is_decoding=False,
        )
        with ctx_gpu.context(c_pf_gpu):
            model_gpu.precompute_and_store_context_kv(
                target_h_gpu, pos_gpu, attn_metadata=c_pf_gpu.attn_metadata, max_q_seqlen=prefill_len
            )

        q_ids_gpu = torch.tensor([[12, 254, 254, 254, 254]], dtype=torch.long, device=device)
        q_pos_gpu = torch.arange(prefill_len, prefill_len + 5, dtype=torch.long, device=device).unsqueeze(0)
        c_q_gpu = _make_step_ctx(
            ctx_gpu,
            input_ids=q_ids_gpu,
            position_ids=q_pos_gpu,
            q_seqlens=torch.tensor([5], device=device),
            kv_seqlens=torch.tensor([prefill_len + 5], device=device),
            state_offsets=s_gpu,
            window_state=win_gpu,
            is_decoding=True,
        )

        with ctx_gpu.context(c_q_gpu):
            out_flashmla = model_gpu(q_ids_gpu, q_pos_gpu, attn_metadata=c_q_gpu.attn_metadata, state_ids=s_gpu)

        orig_runners = [layer.attn._run_cuda_sparse_attn for layer in model_gpu.layers]
        try:
            for layer in model_gpu.layers:
                layer.attn._run_cuda_sparse_attn = layer.attn._sparse_attn_ref
            with ctx_gpu.context(c_q_gpu):
                out_ref = model_gpu(q_ids_gpu, q_pos_gpu, attn_metadata=c_q_gpu.attn_metadata, state_ids=s_gpu)
        finally:
            for layer, orig in zip(model_gpu.layers, orig_runners):
                layer.attn._run_cuda_sparse_attn = orig

        torch.testing.assert_close(out_flashmla['hidden_states'], out_ref['hidden_states'], atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(
            out_flashmla['draft_confidences'], out_ref['draft_confidences'], atol=2e-2, rtol=2e-2
        )

    # 3) Multi-batch B=1 -> B=3 dynamic batch size + CUDA Graph capture & replay with changing topk_length!
    q_ids_b3 = torch.tensor([[12, 254, 254, 254, 254, 18, 254, 254, 254, 254, 25, 254, 254, 254, 254]],
                            dtype=torch.long, device=device)
    q_pos_b3 = torch.cat([
        torch.arange(12, 17, device=device),
        torch.arange(140, 145, device=device),
        torch.arange(0, 5, device=device),
    ]).unsqueeze(0)
    s_b3 = torch.tensor([2, 2, -1], dtype=torch.long, device=device)
    kv_b3 = torch.tensor([17, 145, 5], dtype=torch.long, device=device)
    c_q_b3 = _make_step_ctx(
        ctx_gpu,
        input_ids=q_ids_b3,
        position_ids=q_pos_b3,
        q_seqlens=torch.tensor([5, 5, 5], device=device),
        kv_seqlens=kv_b3,
        state_offsets=s_b3,
        window_state=win_gpu,
        is_decoding=True,
    )
    with ctx_gpu.context(c_q_b3):
        out_b3 = model_gpu(q_ids_b3, q_pos_b3, attn_metadata=c_q_b3.attn_metadata, state_ids=s_b3)
    assert out_b3['draft_token_ids'].shape == (3, 5)
    assert torch.isfinite(out_b3['hidden_states']).all()

    # CUDA graph capture at hist=12 -> replay at hist=140 (verifies fresh per-step sched_meta)!
    reg_a_before, _ = _split_window_regions(win_gpu)
    kv_len_buf = torch.tensor([17], dtype=torch.long, device=device)
    q_pos_buf = torch.arange(12, 17, dtype=torch.long, device=device).unsqueeze(0)
    c_graph = _make_step_ctx(
        ctx_gpu,
        input_ids=q_ids_gpu,
        position_ids=q_pos_buf,
        q_seqlens=torch.tensor([5], device=device),
        kv_seqlens=kv_len_buf,
        state_offsets=s_gpu,
        window_state=win_gpu,
        is_decoding=True,
    )
    g = torch.cuda.CUDAGraph()
    with ctx_gpu.context(c_graph):
        _ = model_gpu(q_ids_gpu, q_pos_buf, attn_metadata=c_graph.attn_metadata, state_ids=s_gpu)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            graph_out = model_gpu(q_ids_gpu, q_pos_buf, attn_metadata=c_graph.attn_metadata, state_ids=s_gpu)
    # Mutate dynamic inputs to hist=140 and replay!
    kv_len_buf.fill_(prefill_len + 5)
    q_pos_buf.copy_(q_pos_gpu)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_out['draft_token_ids'], out_flashmla['draft_token_ids'], atol=0, rtol=0)
    torch.testing.assert_close(graph_out['draft_confidences'], out_flashmla['draft_confidences'], atol=1e-5, rtol=1e-5)
    # Region A (payload + scales) bit-exact untouched after graph replay!
    reg_a_after, _ = _split_window_regions(win_gpu)
    assert torch.equal(reg_a_after[0], reg_a_before[0])
    assert torch.equal(reg_a_after[1], reg_a_before[1])


@pytest.mark.skipif(not HAS_SM90, reason='CUDA SM90+ required for DeepSeek-V4.1 FlashMLA/FP8 draft forward.')
def test_forward_spec_3layer_reference_parity_against_meta_equations():
    """Verify full 3-layer DSpark forward + Markov + FP32 confidence matches
    meta/inference/model.py."""
    dev = 'cuda' if HAS_CUDA else 'cpu'
    model, ctx_mgr, _ = _build_synthetic_dspark_model(dev, num_heads=8, enable_conf=True, with_markov=True)
    # Zero out routed experts and rely on shared_experts + attention + mHC + Markov + confidence
    # so the pure-PyTorch reference does not depend on MXFP4 kernel rounding differences.
    with torch.no_grad():
        for layer in model.layers:
            layer.ffn.experts.gate_up.weight.zero_()
            layer.ffn.experts.down.weight.zero_()
        model.update_weights()

    num_slots = 2
    ring_cap = model.ring_storage_capacity
    win = torch.zeros((3, num_slots, ring_cap, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=dev)
    torch.manual_seed(777)
    hist_len = 20
    target_h = torch.randn(hist_len, model.args.dim * 3, dtype=torch.bfloat16, device=dev)
    hist_pos = torch.arange(hist_len, dtype=torch.long, device=dev)
    slot_t = torch.tensor([0], dtype=torch.long, device=dev)

    ctx_pf = _make_step_ctx(
        ctx_mgr,
        input_ids=torch.zeros((1, hist_len), dtype=torch.long, device=dev),
        position_ids=hist_pos.unsqueeze(0),
        q_seqlens=torch.tensor([hist_len], device=dev),
        kv_seqlens=torch.tensor([hist_len], device=dev),
        state_offsets=slot_t,
        window_state=win,
        is_decoding=False,
    )
    with ctx_mgr.context(ctx_pf):
        model.precompute_and_store_context_kv(target_h, hist_pos, attn_metadata=ctx_pf.attn_metadata,
                                              max_q_seqlen=hist_len)

    q_ids = torch.tensor([[7, 254, 254, 254, 254]], dtype=torch.long, device=dev)
    q_pos = torch.arange(hist_len, hist_len + 5, dtype=torch.long, device=dev).unsqueeze(0)
    ctx_q = _make_step_ctx(
        ctx_mgr,
        input_ids=q_ids,
        position_ids=q_pos,
        q_seqlens=torch.tensor([5], device=dev),
        kv_seqlens=torch.tensor([hist_len + 5], device=dev),
        state_offsets=slot_t,
        window_state=win,
        is_decoding=True,
    )
    with ctx_mgr.context(ctx_q):
        actual = model(q_ids, q_pos, attn_metadata=ctx_q.attn_metadata, state_ids=slot_t)

    # Independent meta/inference/model.py:1022-1276 reference computation!
    args = model.args
    main_x = _ref_rms_norm(F.linear(target_h, model.main_proj.weight), model.main_norm.weight, args.norm_eps)
    h = model.get_input_embeddings()(q_ids).unsqueeze(2).repeat(1, 1, args.hc_mult, 1)  # [1, 5, 4, D]
    pre_mix = torch.zeros((1, 5, args.hc_mult), dtype=torch.float32, device=dev)
    pre_mix[..., 0] = 1.0
    for sid, layer in enumerate(model.layers):
        attn_pre, attn_post, attn_comb = layer.hc_prepost.hc_mixes(
            h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, args.norm_eps
        )
        attn_in = _ref_rms_norm(layer.hc_prepost.pre_reduce(h, pre_mix, h.dtype), layer.attn_norm.weight, args.norm_eps)
        # Bidirectional DSparkAttention: concat(context_kv(main_x), query_kv(attn_in))!
        w_q = layer.attn.wq_a_wkv.weight[: args.q_lora_rank]
        w_kv = layer.attn.wq_a_wkv.weight[args.q_lora_rank :]
        q = F.linear(_ref_rms_norm(F.linear(attn_in[0], w_q), layer.attn.q_norm.weight, args.norm_eps),
                     layer.attn.wq_b.weight).view(5, args.n_heads, args.head_dim)
        kv_ctx = _ref_rms_norm(F.linear(main_x, w_kv), layer.attn.kv_norm.weight, args.norm_eps)
        kv_q = _ref_rms_norm(F.linear(attn_in[0], w_kv), layer.attn.kv_norm.weight, args.norm_eps)
        q[..., -64:] = _ref_rope(q[..., -64:], q_pos[0])
        kv_ctx[..., -64:] = _ref_rope(kv_ctx[..., -64:].unsqueeze(1), hist_pos).squeeze(1)
        kv_q[..., -64:] = _ref_rope(kv_q[..., -64:].unsqueeze(1), q_pos[0]).squeeze(1)
        kv_all = torch.cat([kv_ctx, kv_q], dim=0).float()  # [25, 512]
        scores = torch.einsum('thd,kd->thk', q.float(), kv_all) * (args.head_dim**-0.5)
        sink = layer.attn.attn_sink.float().view(1, args.n_heads, 1).expand(5, args.n_heads, 1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        attn_v = torch.einsum('thk,kd->thd', probs, kv_all).to(h.dtype)
        attn_v[..., -64:] = _ref_rope(attn_v[..., -64:], q_pos[0], inverse=True)
        grouped = attn_v.view(5, args.o_groups, -1)
        proj = torch.einsum('tgd,gdr->tgr', grouped.float(), layer.attn.wo_a.weight.float()).to(h.dtype)
        attn_out = F.linear(proj.flatten(-2, -1), layer.attn.wo_b.weight).unsqueeze(0)
        h = layer.hc_prepost.post_expand(attn_out, h, attn_post, attn_comb)

        ffn_pre, ffn_post, ffn_comb = layer.hc_prepost.hc_mixes(
            h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, args.norm_eps
        )
        ffn_in = _ref_rms_norm(layer.hc_prepost.pre_reduce(h, attn_pre, h.dtype), layer.ffn_norm.weight, args.norm_eps)
        ffn_out = layer.ffn.shared_experts(ffn_in)
        h = layer.hc_prepost.post_expand(ffn_out, h, ffn_post, ffn_comb)
        pre_mix = ffn_pre

    ref_collapsed = layer.hc_prepost.pre_reduce(h, pre_mix, h.dtype)
    torch.testing.assert_close(actual['hidden_states'], ref_collapsed, atol=5e-2, rtol=5e-2)

    # Verify Markov + FP32 pre-norm confidence head parity on top of ref_collapsed!
    ref_base = model.get_output_head()(_ref_rms_norm(ref_collapsed[0], model.norm.weight, args.norm_eps))
    prev = q_ids[:, 0]
    ref_toks, ref_embs = [], []
    for i in range(5):
        emb = model.markov_head.markov_w1(prev)
        ref_embs.append(emb)
        tok = (ref_base[i] + model.markov_head.markov_w2(emb)).argmax(dim=-1)
        ref_toks.append(tok)
        prev = tok
    ref_conf = torch.sigmoid(
        F.linear(torch.cat([ref_collapsed[0].float(), torch.stack(ref_embs, dim=1)[0].float()], dim=-1),
                 model.confidence_head.proj.weight).squeeze(-1)
    ).unsqueeze(0)
    torch.testing.assert_close(actual['draft_confidences'], ref_conf, atol=2e-2, rtol=2e-2)


def test_fused_add_argmax_vocab_i64_bit_exact_ties_negatives_and_tp_sharding():
    """Verify bit-packed IEEE-754 order-preserving MAX-reduce matches full-
    vocab argmax."""
    from lmdeploy.pytorch.models.deepseek_v41.dspark import (
        _VOCAB_ID_MASK,
        _pack_local_argmax_i64_ref,
        fused_add_argmax_vocab_i64,
    )

    devices = ['cpu'] + (['cuda'] if HAS_CUDA else [])
    for dev in devices:
        for dtype in (torch.bfloat16, torch.float32):
            torch.manual_seed(1234)
            bsz, vocab = 6, 530  # Non-multiple of 64 to test padded tail shard!
            base = torch.randn(bsz, vocab, dtype=dtype, device=dev) * 3.0
            bias = torch.randn(bsz, vocab, dtype=dtype, device=dev) * 2.0
            # Row 0: all negative values with exact tie across ranks.
            base[0].fill_(-10.0)
            bias[0].fill_(-5.0)
            base[0, 41] = -0.25
            bias[0, 41] = -0.50
            base[0, 390] = -0.25
            bias[0, 390] = -0.50
            # Row 1: -0.0 vs +0.0 tie across ranks (left index must win!).
            base[1].fill_(-2.0)
            bias[1].fill_(-1.0)
            base[1, 130] = -0.0
            bias[1, 130] = -0.0
            base[1, 260] = +0.0
            bias[1, 260] = +0.0
            # Row 2: -inf everywhere except one finite negative + one NaN.
            base[2].fill_(float('-inf'))
            bias[2].fill_(0.0)
            base[2, 5] = float('nan')
            base[2, 410] = -1e4
            # Row 3: +inf tie across ranks.
            base[3, 17] = float('inf')
            bias[3, 17] = 0.0
            base[3, 400] = float('inf')
            bias[3, 400] = 0.0

            ref_sum = base + bias
            ref_sum_no_nan = torch.where(torch.isnan(ref_sum), torch.full_like(ref_sum, float('-inf')), ref_sum)
            ref_argmax = ref_sum_no_nan.argmax(dim=-1)

            # Simulate TP=8 sharding (padded shard size = 72, last rank partially padded).
            shard = 72
            reduced = torch.zeros(bsz, dtype=torch.int64, device=dev)
            for rank in range(8):
                start = rank * shard
                valid_v = max(0, min(vocab, start + shard) - start)
                if valid_v > 0:
                    local_base = base[:, start : start + valid_v]
                    local_bias = bias[:, start : start + valid_v]
                    p_ref = _pack_local_argmax_i64_ref(local_base, local_bias, start, valid_v)
                    p_kern = fused_add_argmax_vocab_i64(local_base, local_bias, start, valid_v)
                    assert torch.equal(p_kern, p_ref), f'Kernel/ref mismatch dev={dev} dtype={dtype} rank={rank}'
                    assert bool((p_kern >= 0).all().item())
                    reduced = torch.maximum(reduced, p_kern)

            decoded = _VOCAB_ID_MASK - (reduced & _VOCAB_ID_MASK)
            assert torch.equal(decoded, ref_argmax), f'Decoded {decoded.tolist()} != ref {ref_argmax.tolist()}'
            assert int(decoded[0].item()) == 41   # left tie-breaking on negative values
            assert int(decoded[1].item()) == 130  # -0.0 == +0.0 left tie-breaking
            assert int(decoded[2].item()) == 410  # finite negative beats NaN and -inf
            assert int(decoded[3].item()) == 17   # +inf left tie-breaking


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA GPU required.')
def test_fused_add_argmax_vocab_cudagraph_capture_and_replay():
    from lmdeploy.pytorch.models.deepseek_v41.dspark import _VOCAB_ID_MASK, fused_add_argmax_vocab_i64

    dev = 'cuda'
    bsz, local_v, vocab_start = 4, 16160, 32320
    # Non-contiguous strided view matching local_base[:, idx] in sample_proposal!
    base_3d = torch.randn(bsz, 5, local_v, dtype=torch.bfloat16, device=dev)
    bias_2d = torch.randn(bsz, local_v, dtype=torch.bfloat16, device=dev)
    out_buf = torch.empty(bsz, dtype=torch.int64, device=dev)

    # Warmup outside capture.
    out_buf.copy_(fused_add_argmax_vocab_i64(base_3d[:, 2], bias_2d, vocab_start, local_v))
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf.copy_(fused_add_argmax_vocab_i64(base_3d[:, 2], bias_2d, vocab_start, local_v))

    # Replay with freshly mutated buffers and check bit-exact match.
    for seed in (11, 22):
        torch.manual_seed(seed)
        base_3d.copy_(torch.randn_like(base_3d))
        bias_2d.copy_(torch.randn_like(bias_2d))
        g.replay()
        got = _VOCAB_ID_MASK - (out_buf & _VOCAB_ID_MASK)
        expected = vocab_start + (base_3d[:, 2] + bias_2d).argmax(dim=-1)
        assert torch.equal(got, expected)


def test_dspark_wo_a_lifecycle_hooks_forwarding():
    """Verify DeepseekV41DSparkModel forwards
    sleep/wakeup/release/update_weights to wo_a."""
    calls: list[tuple[str, object]] = []

    class _FakeWoA:
        def update_weights(self):
            calls.append(('update', None))

        def on_sleep(self, level=1):
            calls.append(('sleep', level))

        def on_wakeup(self):
            calls.append(('wakeup', None))

        def on_release(self):
            calls.append(('release', None))

    dummy = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    dummy._load_buffers = {}
    dummy._in_online_weight_update = False
    dummy._initial_load_completed_this_update = False
    fake_layer = SimpleNamespace(attn=SimpleNamespace(wo_a=_FakeWoA()))
    dummy.layers = [fake_layer]

    dummy.on_sleep(level=1)
    dummy.on_wakeup()
    dummy.on_release()
    assert calls == [('sleep', 1), ('wakeup', None), ('release', None)]


def test_prepare_v41_dspark_hf_config_preserves_outer_bfloat16_dtype():
    """Verify nested text_config.dtype=None never clobbers outer
    dtype='bfloat16'."""
    cfg = SimpleNamespace(
        model_type='deepseek_v41',
        architectures=['DeepseekV41ForCausalLM'],
        dtype='bfloat16',
        torch_dtype=None,
        text_config=SimpleNamespace(
            dtype=None,
            torch_dtype=None,
            hidden_size=5120,
            vocab_size=129280,
            num_hidden_layers=40,
            num_nextn_predict_layers=3,
            dspark_block_size=5,
            dspark_target_layer_ids=[37, 38, 39],
            dspark_noise_token_id=128799,
            dspark_markov_rank=256,
            dspark_markov_head_type='vanilla',
            dspark_n_routed_experts=128,
            dspark_num_experts_per_tok=3,
            sliding_window=128,
        ),
    )
    out = prepare_v41_dspark_hf_config(cfg)
    assert out.dtype == 'bfloat16'


@pytest.mark.skipif(not HAS_FP8_CUDA, reason='CUDA SM89+ required for float8_e4m3fn Triton kernels.')
def test_materialize_context_direct_parity_and_cudagraph():
    """Verify materialize_context_direct matches
    precompute_and_store_context_kv bit-for-bit on both prefill (>window) and
    AV ragged decode (eager & CUDA-graphed zero-sync replay)."""
    for dev in ('cuda',):
        dtype = torch.bfloat16
        model, ctx_mgr, _ = _build_synthetic_dspark_model(device=dev)
        model.enable_deterministic = False
        ring_cap = model.ring_storage_capacity
        win = model.args.window_size
        hidden_dim = model.args.dim * len(model.target_layer_ids)

        def _make_caches(fill_val: int = 7):
            w_tensor = torch.full(
                (model.num_stages, 4, ring_cap, 584), fill_val, dtype=torch.uint8, device=dev
            ).view(torch.float8_e4m3fn)
            named = {V41_DSPARK_WINDOW_KV_CACHE_NAME: w_tensor}
            cache_engine = SimpleNamespace(
                state_cache_engine=SimpleNamespace(named_state_caches=named),
                block_caches={},
            )
            return w_tensor, cache_engine

        def _run_ref(h, pos, q_lens, hist, slots, w_tensor, *, is_decoding, accepted_lengths=None, max_q_seqlen=None):
            step_ctx = _make_step_ctx(
                ctx_mgr,
                input_ids=torch.zeros((1, h.size(0)), dtype=torch.long, device=dev),
                position_ids=pos.unsqueeze(0),
                q_seqlens=q_lens,
                kv_seqlens=hist + q_lens,
                state_offsets=slots,
                window_state=w_tensor,
                is_decoding=is_decoding,
                accepted_lengths=accepted_lengths,
            )
            with ctx_mgr.context(step_ctx):
                model.precompute_and_store_context_kv(
                    target_hidden=h,
                    position_ids=pos,
                    attn_metadata=step_ctx.attn_metadata,
                    max_q_seqlen=max_q_seqlen,
                    accepted_lengths=accepted_lengths,
                )

        # 1) Prefill tail-window slicing (q > window_size, multi-seq ragged).
        torch.manual_seed(2026)
        pf_q = torch.tensor([win + 17, 5], dtype=torch.long, device=dev)
        pf_hist = torch.tensor([4, 10], dtype=torch.long, device=dev)
        pf_slots = torch.tensor([1, 3], dtype=torch.long, device=dev)
        pf_h = torch.randn(win + 22, hidden_dim, dtype=dtype, device=dev)
        pf_pos = torch.cat([torch.arange(4, 4 + win + 17, device=dev), torch.arange(10, 15, device=dev)])

        w_ref, _ = _make_caches(11)
        _run_ref(pf_h, pf_pos, pf_q, pf_hist, pf_slots, w_ref, is_decoding=False, max_q_seqlen=win + 17)

        w_dir, ce_dir = _make_caches(11)
        pf_inputs = SimpleNamespace(
            seq_length=pf_q, history_lengths=pf_hist, state_offsets=pf_slots,
            target_position_ids=None, max_q_seqlen=win + 17, is_dummy=False, dp_meta=None,
        )
        model.materialize_context_direct(pf_inputs, pf_h, ce_dir, eager_mode=True)
        assert torch.equal(w_ref.view(torch.uint8), w_dir.view(torch.uint8))

        # 2) Ragged AV decode verify with partial acceptance & padded slot=-1.
        dec_q = torch.tensor([6, 3, 1, 5], dtype=torch.long, device=dev)
        dec_acc = torch.tensor([2, 3, 1, 0], dtype=torch.long, device=dev)
        dec_hist = torch.tensor([7, 15, 2, 9], dtype=torch.long, device=dev)
        dec_slots = torch.tensor([0, 2, -1, 1], dtype=torch.long, device=dev)
        dec_h = torch.randn(15, hidden_dim, dtype=dtype, device=dev)
        dec_pos = torch.cat([
            torch.arange(7, 13, device=dev),
            torch.arange(15, 18, device=dev),
            torch.arange(2, 3, device=dev),
            torch.arange(9, 14, device=dev),
        ])

        w_ref2, _ = _make_caches(19)
        _run_ref(dec_h, dec_pos, dec_q, dec_hist, dec_slots, w_ref2,
                 is_decoding=True, accepted_lengths=dec_acc, max_q_seqlen=6)

        w_eager, ce_eager = _make_caches(19)
        dec_inputs = SimpleNamespace(
            seq_length=dec_q, history_lengths=dec_hist, state_offsets=dec_slots,
            target_position_ids=None, max_q_seqlen=6, is_dummy=False, dp_meta=None,
        )
        model.materialize_context_direct(dec_inputs, dec_h, ce_eager, accepted_lengths=dec_acc, eager_mode=True)
        assert torch.equal(w_ref2.view(torch.uint8), w_eager.view(torch.uint8))

        if dev == 'cuda':
            # 3) CUDA-graphed capture + zero-sync replay on step 2 with different inputs!
            w_cg, ce_cg = _make_caches(19)
            model.materialize_context_direct(dec_inputs, dec_h, ce_cg, accepted_lengths=dec_acc, eager_mode=False)
            assert len(model._ctx_mat_graphs) == 1
            assert torch.equal(w_ref2.view(torch.uint8), w_cg.view(torch.uint8))

            # Step 2: fresh ragged values hitting same bucket (cap=16) under strict zero-sync mode!
            torch.manual_seed(9999)
            dec_q2 = torch.tensor([4, 6, 2], dtype=torch.long, device=dev)
            dec_acc2 = torch.tensor([4, 1, 2], dtype=torch.long, device=dev)
            dec_hist2 = torch.tensor([20, 3, 12], dtype=torch.long, device=dev)
            dec_slots2 = torch.tensor([3, 1, 0], dtype=torch.long, device=dev)
            dec_h2 = torch.randn(12, hidden_dim, dtype=dtype, device=dev)
            dec_pos2 = torch.cat([
                torch.arange(20, 24, device=dev),
                torch.arange(3, 9, device=dev),
                torch.arange(12, 14, device=dev),
            ])
            w_ref3, _ = _make_caches(19)
            _run_ref(dec_h, dec_pos, dec_q, dec_hist, dec_slots, w_ref3,
                     is_decoding=True, accepted_lengths=dec_acc, max_q_seqlen=6)
            _run_ref(dec_h2, dec_pos2, dec_q2, dec_hist2, dec_slots2, w_ref3,
                     is_decoding=True, accepted_lengths=dec_acc2, max_q_seqlen=6)

            dec_inputs2 = SimpleNamespace(
                seq_length=dec_q2, history_lengths=dec_hist2, state_offsets=dec_slots2,
                target_position_ids=None, max_q_seqlen=6, is_dummy=False, dp_meta=None,
            )
            torch.cuda.synchronize()
            prev_sync = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode('error')
                model.materialize_context_direct(
                    dec_inputs2, dec_h2, ce_cg, accepted_lengths=dec_acc2, eager_mode=False
                )
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
            torch.cuda.synchronize()
            assert len(model._ctx_mat_graphs) == 1
            assert torch.equal(w_ref3.view(torch.uint8), w_cg.view(torch.uint8))

            model.on_sleep(level=1)
            assert len(model._ctx_mat_graphs) == 0


def test_agent_bundled_dspark_preserves_decoder_replay():
    """Verify ModelAgent._async_model_forward sets require_all_logits=False for
    bundled DSpark prefill (unless return_ce_loss=True), preserving V4.1
    Decoder Replay."""
    import asyncio

    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    seen: list[bool] = []

    class _DummyAgent:
        memdecode_agent = None

        def __init__(self, bundled: bool):
            self.spec_agent = SimpleNamespace(
                is_enabled=lambda: True,
                shares_target_weights=bundled,
                update_main_model_outputs=lambda ret, inputs: (ret['hidden_states'], ret),
            )

        _is_prefill_input_logprobs = staticmethod(lambda inputs: False)

        async def async_forward(self, inputs, cache_inputs=None, *, require_all_logits=False):
            seen.append(require_all_logits)
            return {'hidden_states': torch.zeros((1, 4, 8))}

        def _postprocess_forward_output(self, ret, inputs):
            return ret

        def get_logits(self, h):
            return h

    inputs = SimpleNamespace(is_decoding=False, is_dummy=False, logits_indices=None, seq_logit_length=None)
    # Bundled DSpark: normal spec prefill -> require_all_logits=False (Replay enabled!).
    a_bundled = _DummyAgent(bundled=True)
    asyncio.run(BaseModelAgent._async_model_forward(a_bundled, inputs, return_logits=True, return_ce_loss=False))
    # Bundled DSpark + return_ce_loss=True -> require_all_logits=True.
    asyncio.run(BaseModelAgent._async_model_forward(a_bundled, inputs, return_logits=True, return_ce_loss=True))
    #Non-bundled spec (e.g. EAGLE/DFlash) -> require_all_logits=True preserved.
    a_other = _DummyAgent(bundled=False)
    asyncio.run(BaseModelAgent._async_model_forward(a_other, inputs, return_logits=True, return_ce_loss=False))
    assert seen == [False, True, True]


def test_bundled_v41_defaults_to_probabilistic_and_external_to_greedy():
    """Bundled V4.1 DSpark defaults draft_sample_method to 'probabilistic';
    external stays 'greedy'."""
    import argparse

    from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
    from lmdeploy.messages import SpeculativeConfig

    raw_cfg = _make_tiny_v41_bundled_hf_config(num_heads=8, quantized=False)
    draft_hf = prepare_v41_dspark_hf_config(raw_cfg)
    v41_default = parse_dspark_config(draft_hf, num_speculative_tokens=5, target_num_layers=8)
    assert v41_default.draft_sample_method == 'probabilistic'

    v41_greedy = parse_dspark_config(
        draft_hf, num_speculative_tokens=5, target_num_layers=8, draft_sample_method='greedy'
    )
    assert v41_greedy.draft_sample_method == 'greedy'

    ext_cfg = SimpleNamespace(
        architectures=['Qwen3DSparkModel'],
        model_type='qwen3',
        vocab_size=1024,
        block_size=5,
        mask_token_id=10,
        target_layer_ids=[1, 3],
        markov_rank=32,
        markov_head_type='vanilla',
        sample_from_anchor=False,
    )
    ext_default = parse_dspark_config(ext_cfg, num_speculative_tokens=3, target_num_layers=8)
    assert ext_default.draft_sample_method == 'greedy'

    parser = argparse.ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    cli_default = get_speculative_config(
        parser.parse_args(['--speculative-algorithm', 'dspark', '--speculative-num-draft-tokens', '5'])
    )
    assert cli_default is not None and cli_default.draft_sample_method is None
    assert SpeculativeConfig(method='dspark').draft_sample_method is None


@pytest.mark.parametrize(
    'history,q_len,save_off',
    [
        (0, 96, 64),     # short prompt <= 128 (eff_max_q <= win)
        (0, 300, 256),   # long prompt > 128 (eff_max_q > win)
        (128, 100, 64),  # prefix-hit continuation with save_off < 128 (uses pre-seeded dst_slot!)
    ],
)
def test_wave3_single_forward_internal_checkpoint_bit_exact_equivalence(
    history: int, q_len: int, save_off: int
):
    """Prove 1-forward internal checkpoint export (0..q_len saving at save_off)
    is 100% bit-exact vs 2-forward cut (0..save_off then save_off..q_len) for
    BOTH dst_slot & live_slot and Turn-2 forward."""
    devices = ['cpu', 'cuda'] if HAS_SM90 else ['cpu']
    for dev in devices:
        if dev == 'cpu':
            raw_cfg = _make_tiny_v41_bundled_hf_config(num_heads=8, quantized=False)
            draft_hf = prepare_v41_dspark_hf_config(raw_cfg)
            dspark_cfg = parse_dspark_config(draft_hf, num_speculative_tokens=5, target_num_layers=8)
            for k, v in (
                ('markov_rank', dspark_cfg.markov_rank),
                ('markov_head_type', dspark_cfg.markov_head_type),
                ('draft_vocab_size', dspark_cfg.draft_vocab_size),
                ('dspark_sample_from_anchor', dspark_cfg.sample_from_anchor),
                ('dspark_draft_query_len', dspark_cfg.draft_query_len),
                ('dspark_num_speculative_tokens', 5),
                ('dspark_draft_sample_method', 'greedy'),
            ):
                setattr(draft_hf, k, v)
            build_ctx = BuildModelContext(
                enable_deterministic=True,
                spec_model_ctx=SpecModelBuildContext(
                    target_aux_hidden_state_layers=dspark_cfg.target_layer_ids,
                    speculative_mask_token_id=dspark_cfg.mask_token_id,
                ),
            )
            ctx_mgr = StepContextManager(build_ctx)
            model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
            torch.nn.Module.__init__(model)
            model.ctx_mgr = ctx_mgr
            model.dtype = torch.bfloat16
            model.enable_deterministic = True
            model.num_stages = 3
            model.target_layer_ids = (1, 3, 5)
            model.args = SimpleNamespace(dim=64, head_dim=512, rope_head_dim=64, window_size=128)
            model.ring_storage_capacity = 144
            model._ctx_mat_graphs = {}
            model._ctx_mat_graph_pool = None
            model._ctx_mat_bufs = None
            torch.manual_seed(314)
            model.main_proj = torch.nn.Linear(64 * 3, 64, bias=False, dtype=torch.bfloat16)
            model.main_norm = torch.nn.LayerNorm(64, elementwise_affine=False, dtype=torch.bfloat16)
            model.context_wkv_proj = torch.nn.Linear(64, 512 * 3, bias=False, dtype=torch.bfloat16)
            model.rotary_emb_plain = lambda _ref, pos: (
                torch.cos(pos.float().unsqueeze(-1).expand(-1, -1, 64) * 0.01),
                torch.sin(pos.float().unsqueeze(-1).expand(-1, -1, 64) * 0.01),
            )

            class _FakeAttn(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.kv_norm = torch.nn.LayerNorm(512, elementwise_affine=False, dtype=torch.bfloat16)
                    self.apply_rotary = SimpleNamespace(
                        forward_single=lambda x, c, s, inplace=True, complex_mode=True: x
                    )

            object.__setattr__(model, 'layers', [SimpleNamespace(attn=_FakeAttn()) for _ in range(3)])
        else:
            model, ctx_mgr, _ = _build_synthetic_dspark_model('cuda', num_heads=8, sample_method='greedy')

        num_slots = 6
        ring_cap = model.ring_storage_capacity
        hidden_dim = model.args.dim * 3
        torch.manual_seed(2027 + history + q_len)

        def _alloc_win():
            w = torch.zeros((3, num_slots, ring_cap, V4_PACKED_TOKEN_DIM), dtype=torch.float8_e4m3fn, device=dev)
            ce = SimpleNamespace(
                state_cache_engine=SimpleNamespace(named_state_caches={V41_DSPARK_WINDOW_KV_CACHE_NAME: w}),
                block_caches=None,
            )
            return w, ce

        # Batch of 2: row 0 uses internal save (live_slot=1, dst_slot=3, save_off=save_off);
        # row 1 has NO internal save (live_slot=2, dst_slot=-1, save_off=0).
        q2 = 75
        prefix_h = torch.randn(history, hidden_dim, dtype=torch.bfloat16, device=dev) if history > 0 else None
        row0_h = torch.randn(q_len, hidden_dim, dtype=torch.bfloat16, device=dev)
        row1_h = torch.randn(q2, hidden_dim, dtype=torch.bfloat16, device=dev)

        # Reference 2-forward execution:
        w_ref, ce_ref = _alloc_win()
        if prefix_h is not None:
            pre_in = SimpleNamespace(
                seq_length=torch.tensor([history], dtype=torch.long, device=dev),
                history_lengths=torch.tensor([0], dtype=torch.long, device=dev),
                state_offsets=torch.tensor([1], dtype=torch.long, device=dev),
                target_position_ids=None, max_q_seqlen=history, is_decoding=False, is_dummy=False, dp_meta=None,
            )
            model.materialize_context_direct(pre_in, prefix_h, ce_ref)
        # Forward 1 of cut: row 0 runs [0..save_off], row 1 runs [0..q2], then row 0 saves slot 1 -> slot 3.
        cut1_in = SimpleNamespace(
            seq_length=torch.tensor([save_off, q2], dtype=torch.long, device=dev),
            history_lengths=torch.tensor([history, 0], dtype=torch.long, device=dev),
            state_offsets=torch.tensor([1, 2], dtype=torch.long, device=dev),
            target_position_ids=None, max_q_seqlen=max(save_off, q2),
            is_decoding=False, is_dummy=False, dp_meta=None,
        )
        model.materialize_context_direct(cut1_in, torch.cat([row0_h[:save_off], row1_h], dim=0), ce_ref)
        w_ref[:, 3].copy_(w_ref[:, 1])
        # Forward 2 of cut: row 0 runs remaining tail [save_off..q_len].
        tail_len = q_len - save_off
        cut2_in = SimpleNamespace(
            seq_length=torch.tensor([tail_len], dtype=torch.long, device=dev),
            history_lengths=torch.tensor([history + save_off], dtype=torch.long, device=dev),
            state_offsets=torch.tensor([1], dtype=torch.long, device=dev),
            target_position_ids=None, max_q_seqlen=tail_len,
            is_decoding=False, is_dummy=False, dp_meta=None,
        )
        model.materialize_context_direct(cut2_in, row0_h[save_off:], ce_ref)

        # Single-forward internal checkpoint export via materialize_context_direct:
        w_one, ce_one = _alloc_win()
        if prefix_h is not None:
            pre_in_one = SimpleNamespace(
                seq_length=torch.tensor([history], dtype=torch.long, device=dev),
                history_lengths=torch.tensor([0], dtype=torch.long, device=dev),
                state_offsets=torch.tensor([1], dtype=torch.long, device=dev),
                target_position_ids=None, max_q_seqlen=history, is_decoding=False, is_dummy=False, dp_meta=None,
            )
            model.materialize_context_direct(pre_in_one, prefix_h, ce_one)
        # ModelAgent._restore_cache_checkpoint pre-seeds internal dst_slot (3) from live_slot (1).
        w_one[:, 3].copy_(w_one[:, 1])

        one_in = SimpleNamespace(
            seq_length=torch.tensor([q_len, q2], dtype=torch.long, device=dev),
            history_lengths=torch.tensor([history, 0], dtype=torch.long, device=dev),
            state_offsets=torch.tensor([1, 2], dtype=torch.long, device=dev),
            state_save_dst_slots=torch.tensor([3, -1], dtype=torch.long, device=dev),
            state_save_offsets=torch.tensor([save_off, 0], dtype=torch.long, device=dev),
            target_position_ids=None, max_q_seqlen=max(q_len, q2),
            is_decoding=False, is_dummy=False, dp_meta=None,
        )
        model.materialize_context_direct(one_in, torch.cat([row0_h, row1_h], dim=0), ce_one)

        assert torch.equal(w_ref[:, 3].view(torch.uint8), w_one[:, 3].view(torch.uint8)), (
            f'Internal checkpoint dst_slot mismatch on {dev} (history={history}, q_len={q_len}, save_off={save_off})'
        )
        assert torch.equal(w_ref[:, 1].view(torch.uint8), w_one[:, 1].view(torch.uint8)), (
            f'Live slot 1 mismatch on {dev} (history={history}, q_len={q_len}, save_off={save_off})'
        )
        assert torch.equal(w_ref[:, 2].view(torch.uint8), w_one[:, 2].view(torch.uint8)), (
            f'Non-saved row slot 2 mismatch on {dev}'
        )

        # Also verify resumed Turn-2 draft decode forward from exported dst_slot (3) on CUDA is 100% bit-exact!
        if dev == 'cuda':
            mask_id = int(model.config.mask_token_id)
            q_ids = torch.tensor([[17, mask_id, mask_id, mask_id, mask_id]], dtype=torch.long, device=dev)
            start_p = history + save_off
            q_pos = torch.arange(start_p, start_p + 5, dtype=torch.long, device=dev).unsqueeze(0)
            q_len_t = torch.tensor([5], dtype=torch.long, device=dev)
            kv_len_t = torch.tensor([start_p + 5], dtype=torch.long, device=dev)
            slot_3 = torch.tensor([3], dtype=torch.long, device=dev)

            def _run_draft_turn2(win_cache):
                ctx = _make_step_ctx(
                    ctx_mgr,
                    input_ids=q_ids,
                    position_ids=q_pos,
                    q_seqlens=q_len_t,
                    kv_seqlens=kv_len_t,
                    state_offsets=slot_3,
                    window_state=win_cache,
                    is_decoding=True,
                )
                with ctx_mgr.context(ctx), torch.no_grad():
                    return model(
                        input_ids=q_ids,
                        position_ids=q_pos,
                        attn_metadata=ctx.attn_metadata,
                        state_ids=slot_3,
                    )

            out_ref = _run_draft_turn2(w_ref)
            out_one = _run_draft_turn2(w_one)
            assert torch.equal(out_ref['draft_token_ids'], out_one['draft_token_ids'])
            assert torch.equal(out_ref['draft_confidences'], out_one['draft_confidences'])
            assert torch.equal(out_ref['hidden_states'], out_one['hidden_states'])


def test_dspark_av_does_not_trigger_dflash2_packed_guards():
    """Ensure DSpark AV bypasses DFlash2-only packed verification guards."""
    from lmdeploy.pytorch.spec_decode.dflash_utils import validate_packed_dflash2_target
    from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory

    target_cfg = SimpleNamespace(
        hf_config=SimpleNamespace(model_type='deepseek_v4'),
        is_gated_delta=False,
        state_cache_is_indexed=False,
        bos_token_id=0,
    )
    dspark_spec = SimpleNamespace(
        method='dspark',
        enable_adaptive_verification=True,
        num_speculative_tokens=5,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=['DeepseekV41DSparkModel'])),
        dist_config=SimpleNamespace(dp=1, ep=1, attn_tp=8),
    )
    validate_packed_dflash2_target(target_cfg, dspark_spec)
    sampling_strategy = ARSpecStrategyFactory(target_cfg, dspark_spec).build_sampling_strategy()
    assert getattr(sampling_strategy, 'av_dist_config', None) is dspark_spec.dist_config

    bad_dflash_spec = SimpleNamespace(
        method='dflash',
        enable_adaptive_verification=True,
        num_speculative_tokens=5,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=['DFlash2DraftModel'])),
        dist_config=SimpleNamespace(dp=1, ep=1, attn_tp=8),
    )
    with pytest.raises(ValueError, match='glm5_next'):
        validate_packed_dflash2_target(target_cfg, bad_dflash_spec)
    dflash_sampling = ARSpecStrategyFactory(target_cfg, bad_dflash_spec).build_sampling_strategy()
    assert getattr(dflash_sampling, 'av_dist_config', None) is bad_dflash_spec.dist_config


def test_dspark_prepare_context_materialization_ignores_packed_dflash2_layout_path():
    """Ensure DSpark decode materialization does not treat DSpark
    VerificationLayout as DFlash2."""
    from lmdeploy.pytorch.model_inputs import ModelInputs
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import VerificationLayout
    from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    proposer = object.__new__(DSpark)
    proposer.specdecode_config = SimpleNamespace(
        method='dspark',
        num_speculative_tokens=5,
        enable_adaptive_verification=True,
        dspark=SimpleNamespace(bundled_draft=True),
    )
    proposer.num_speculative_tokens = 5

    layout = VerificationLayout(
        verified=torch.tensor([2, 1], dtype=torch.long),
        q_seqlens=torch.tensor([3, 2], dtype=torch.long),
        offsets=torch.tensor([0, 3, 5], dtype=torch.long),
        rows=torch.tensor([0, 0, 0, 1, 1], dtype=torch.long),
        columns=torch.tensor([0, 1, 2, 0, 1], dtype=torch.long),
        restore=torch.zeros((2, 6), dtype=torch.long),
        anchors_only=False,
        draft_budget=3,
        max_spec_tokens=5,
        batch_capacity=2,
        token_capacity=6,
    )
    model_inputs = ModelInputs(
        input_ids=torch.tensor([[10, 11, 12, 20, 21]], dtype=torch.long),
        seq_length=torch.tensor([3, 2], dtype=torch.long),
        history_lengths=torch.tensor([8, 4], dtype=torch.long),
        block_offsets=torch.zeros((2, 1), dtype=torch.long),
        is_decoding=True,
        num_ignored_history=torch.zeros(2, dtype=torch.long),
        max_q_seqlen=6,
        max_kv_seqlen=16,
        sum_kv_seqlen=17,
        state_offsets=torch.tensor([0, 1], dtype=torch.long),
    )
    extra_inputs = ARSpecExtraInputs(
        target_hidden_states=torch.zeros((1, 5, 16), dtype=torch.bfloat16),
        num_rejected_tokens=torch.tensor([4, 4], dtype=torch.long),
        effective_accepted=torch.tensor([2, 2], dtype=torch.long),
        verification_layout=layout,
    )
    ctx_inputs, target_hidden, ctx_lens, starts = proposer._prepare_context_materialization(
        model_inputs, extra_inputs)
    assert torch.equal(ctx_inputs.input_ids, model_inputs.input_ids)
    assert torch.equal(ctx_inputs.seq_length, model_inputs.seq_length)
    assert ctx_inputs.is_decoding is True
    assert torch.equal(ctx_inputs.state_offsets, model_inputs.state_offsets)
    assert target_hidden.shape == (5, 16)
    assert torch.equal(ctx_lens, torch.tensor([2, 2], dtype=torch.long))
    assert starts is None
