# Copyright (c) OpenMMLab. All rights reserved.
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config

from lmdeploy.pytorch.config import override_hf_config
from lmdeploy.pytorch.model_inputs import StepContextManager
from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from lmdeploy.pytorch.nn import FlashAttention
from lmdeploy.vl.constants import Modality


@pytest.mark.parametrize('device_backend, use_fa3', [('cuda', False), ('cuda', True), ('ascend', False)])
@torch.inference_mode()
def test_vision_attention_and_fusion(monkeypatch, device_backend, use_fa3):
    from lmdeploy.pytorch.backends.cuda import attention
    from lmdeploy.pytorch.kernels.cuda.apply_rotary_pos_emb import apply_rotary_pos_emb_qk_kernel

    config = Qwen3_5Config(
        vision_config=dict(depth=2, hidden_size=144, num_heads=2, out_hidden_size=64, intermediate_size=192,
                           num_position_embeddings=16, patch_size=2, temporal_patch_size=2),
        text_config=dict(hidden_size=64, vocab_size=32, num_hidden_layers=1, intermediate_size=128,
                         layer_types=['full_attention'], num_attention_heads=1, num_key_value_heads=1, head_dim=64))
    calls = []

    def native(q, k, v, **kwargs):
        assert kwargs['q_start_loc'].tolist() == [0, 4, 12]
        assert kwargs['q_seqlens'].tolist() == [4, 8, 8]
        assert kwargs['kv_start_loc'] is kwargs['q_start_loc']
        assert kwargs['kv_seqlens'] is kwargs['q_seqlens']
        assert not kwargs['causal']
        calls.append('native')
        return v

    def rotate(q, k, cos, sin, q_out, k_out, **kwargs):
        fp32 = device_backend == 'cuda'
        assert kwargs['ENABLE_FP32_COMPUTE'] == kwargs['FLASH_ATTN_ORDER'] == fp32
        assert cos.dtype == sin.dtype == (torch.float32 if fp32 else torch.bfloat16)
        assert q.dtype == k.dtype == torch.bfloat16
        q_out.copy_(q)
        k_out.copy_(k)
        calls.append('rotate')

    def fa3(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, softmax_scale, num_splits):
        assert cu_seqlens_q is cu_seqlens_k and cu_seqlens_q.dtype == torch.int32
        assert cu_seqlens_q.tolist() == [0, 4, 12, 20]
        assert max_seqlen_q == max_seqlen_k == 8
        assert not causal and num_splits == 1 and softmax_scale == 72**-0.5
        assert q.shape == k.shape == v.shape == (20, 2, 72)
        calls.append('fa3')
        return v

    monkeypatch.setattr('lmdeploy.pytorch.models.qwen3_5.get_backend',
                        lambda: SimpleNamespace(get_name=lambda: device_backend))
    monkeypatch.setattr(apply_rotary_pos_emb_qk_kernel, 'run', rotate)
    monkeypatch.setattr('lmdeploy.pytorch.kernels.cuda.flash_attn_varlen_func', native)
    monkeypatch.setattr(attention, 'use_fa3', use_fa3)
    if use_fa3:

        def text_kv_cache(*args, **kwargs):
            raise AssertionError('text attention must not run in the vision fusion test')

        # The text attention impl is built from the same module; it must import but never run.
        monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.third_party.flash_attn_interface',
                            SimpleNamespace(flash_attn_varlen_func=fa3, flash_attn_with_kvcache=text_kv_cache))
        override_hf_config(config, {'vision_config': {'attn_backend': 'fa3'}})
    model = Qwen3_5ForConditionalGeneration(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    for param in model.parameters():
        param.normal_(std=0.02)
    images = [
        SimpleNamespace(modality=Modality.IMAGE, meta=dict(grid_thw=torch.tensor([t, h, w]), image_token_id=3),
                        data=torch.randn(t * h * w, 24)) for t, h, w in [(1, 2, 2), (2, 4, 2)]
    ]
    ids = torch.tensor([[1, 3, 2, 3, 3, 3, 3, 2]])
    context = SimpleNamespace(input_ids=ids, position_ids=torch.arange(8)[None], attn_metadata=None,
                              named_state_caches=None, state_caches=[torch.empty(0, 0), torch.empty(0, 0)],
                              input_multimodals=[dict(mm_data=images)], input_embeddings=None,
                              input_embedding_indexing=None, state_offsets=None)
    inputs = model.prepare_inputs_for_generation([None], context=context)
    monkeypatch.setattr(model.model.language_model, 'forward', lambda **kwargs: kwargs['inputs_embeds'])
    projected = []
    model.model.visual.merger.register_forward_hook(lambda m, args, out: projected.append(out))
    fused = model(**inputs)['hidden_states']
    assert calls == ['rotate', 'fa3' if use_fa3 else 'native'] * 2
    assert torch.equal(fused[ids == 3], projected[0])
    assert torch.equal(fused[ids != 3], model.get_input_embeddings()(ids)[ids != 3])


def test_shared_vision_attention_keeps_native_defaults():
    from lmdeploy.pytorch.models.qwen2_5_vl import Qwen2_5_VLVisionAttention

    config = Qwen3_5Config(vision_config=dict(hidden_size=144, num_heads=2)).vision_config
    layer = Qwen2_5_VLVisionAttention(config, dtype=torch.bfloat16, device='cpu')
    assert not layer.apply_rotary_pos_emb.impl.enable_fp32_compute
    assert not layer.apply_rotary_pos_emb.impl.flash_attn_order


def test_fa3_requires_available_backend(monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.backends.cuda.attention.use_fa3', False)
    with pytest.raises(RuntimeError, match='FlashAttention-3'):
        FlashAttention(2, 72, causal=False, backend='fa3')
    with pytest.raises(ValueError, match='non-causal'):
        FlashAttention(2, 72, causal=True, backend='fa3')
    with pytest.raises(ValueError, match='Unsupported'):
        FlashAttention(2, 72, causal=False, backend='unknown')


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason='requires CUDA BF16')
def test_vision_rotary_matches_flash_attention():
    from lmdeploy.pytorch.nn import ApplyRotaryEmb

    rotary = pytest.importorskip('flash_attn.layers.rotary')
    qkv = torch.randn(1, 20, 3, 16, 72, dtype=torch.bfloat16, device='cuda')
    angles = torch.randn(20, 36, device='cuda')
    cos, sin = angles.cos(), angles.sin()
    # A BF16 tie depends on which product is rounded before the addition.
    qkv[:, 0, :2, :, 0], qkv[:, 0, :2, :, 36] = 2.984375, 0.251953125
    cos[0, 0], sin[0, 0] = 0.23300619423389435, 0.9724752306938171
    expected = rotary.apply_rotary_emb_qkv_(qkv.clone(), cos, sin, interleaved=False)
    q, k, v = qkv[0].unbind(1)
    apply = ApplyRotaryEmb(enable_fp32_compute=True, flash_attn_order=True)
    q, k = apply(q, k, cos.repeat(1, 2), sin.repeat(1, 2))
    assert torch.equal(torch.stack((q, k, v), dim=1), expected[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_vision_fa3_packed_frames():
    from lmdeploy.pytorch.backends.cuda.attention import use_fa3

    if not use_fa3:
        pytest.skip('requires FlashAttention-3')
    attention = FlashAttention(2, 72, causal=False, backend='fa3')
    q, k, v = torch.randn(20, 3, 2, 72, device='cuda', dtype=torch.bfloat16).unbind(1)
    cu = torch.tensor([0, 4, 12, 20], device='cuda', dtype=torch.int32)
    actual = attention.forward_packed(q, k, v, cu, 8)
    frames = []
    for start, end in [(0, 4), (4, 12), (12, 20)]:
        inputs = [x[start:end].transpose(0, 1).float() for x in (q, k, v)]
        frames.append(torch.nn.functional.scaled_dot_product_attention(*inputs).transpose(0, 1))
    torch.testing.assert_close(actual.float(), torch.cat(frames), atol=0.02, rtol=0.02)
