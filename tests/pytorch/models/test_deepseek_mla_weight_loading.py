# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Packed W4A16 loading contracts for DeepSeek MLA rotary channels."""

from types import SimpleNamespace

import torch

from lmdeploy.pytorch.models.deepseek_v2 import DeepseekV2ForCausalLM

_AWQ_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
_AWQ_INVERSE = tuple(_AWQ_ORDER.index(index) for index in range(8))


def _pack_u4(values):
    shifts = torch.arange(8, dtype=torch.int64) * 4
    logical = values.reshape(*values.shape[:-1], -1, 8).to(torch.int64)
    physical = logical[..., _AWQ_INVERSE]
    return ((physical << shifts).sum(-1)).to(torch.int32)


def _unpack_u4(values):
    shifts = torch.arange(8, dtype=torch.int64) * 4
    physical = (values.to(torch.int64).unsqueeze(-1) >> shifts) & 0xF
    return physical[..., _AWQ_ORDER].flatten(-2)


def _rotary_output_indices(num_heads=2, head_dim=128, pe_offset=64):
    indices = torch.arange(num_heads * head_dim).unflatten(0, (num_heads, head_dim))
    pe = indices[:, pe_offset:].unflatten(1, (-1, 2)).transpose(1, 2).flatten(1, 2)
    indices[:, pe_offset:] = pe
    return indices.flatten()


def test_mla_rotary_permutation_follows_packed_output_axis():
    model = DeepseekV2ForCausalLM.__new__(DeepseekV2ForCausalLM)
    model.config = SimpleNamespace(quantization_config={'quant_method': 'gptq'})
    mapping = [('q_proj', 128, 64)]
    indices = _rotary_output_indices()

    codes = torch.randint(0, 16, (16, 256), generator=torch.Generator().manual_seed(7), dtype=torch.int64)
    packed = _pack_u4(codes)
    scales = torch.arange(512, dtype=torch.float32).reshape(2, 256)

    cases = {
        'layer.q_proj.qweight': packed,
        'layer.q_proj.qzeros': packed[:2].clone(),
        'layer.q_proj.scales': scales,
    }
    for name, loaded in cases.items():
        param = torch.nn.Parameter(torch.empty_like(loaded), requires_grad=False)
        model._load_weight_attention(name, loaded, {name: param}, mapping)
        if name.endswith('.scales'):
            expected = loaded.index_select(-1, indices)
        else:
            expected = _pack_u4(_unpack_u4(loaded).index_select(-1, indices))
        assert torch.equal(param, expected), name


def test_v32_mtp_rotary_permutation_handles_packed_output_axis():
    from lmdeploy.pytorch.models.deepseek_v32_mtp import DeepseekV32MTPModel

    model = DeepseekV32MTPModel.__new__(DeepseekV32MTPModel)
    model.config = SimpleNamespace(quantization_config={'quant_method': 'gptq'})
    model._load_buffers = {}
    indices = _rotary_output_indices()
    codes = torch.randint(0, 16, (16, 256), generator=torch.Generator().manual_seed(11), dtype=torch.int64)
    loaded = _pack_u4(codes)
    name = 'model.layers.1.self_attn.q_proj.qweight'
    param = torch.nn.Parameter(torch.empty_like(loaded), requires_grad=False)

    model._load_weight_attention(name, loaded, {name: param}, [('q_proj', 128, 64)])

    expected = _pack_u4(_unpack_u4(loaded).index_select(-1, indices))
    assert torch.equal(param, expected)


def test_blocked_fp8_mla_scale_rows_are_not_channel_permuted():
    model = DeepseekV2ForCausalLM.__new__(DeepseekV2ForCausalLM)
    model.config = SimpleNamespace(quantization_config={'quant_method': 'compressed-tensors'})
    name = 'layer.kv_a_proj_with_mqa.weight_scale'
    loaded = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    param = torch.nn.Parameter(torch.empty_like(loaded), requires_grad=False)
    setattr(param, '_tm_scale_block_out', 128)

    model._load_weight_attention(name, loaded, {name: param}, [('kv_a_proj_with_mqa', 576, 512)])

    assert torch.equal(param, loaded)
