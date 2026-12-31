# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark as Draft
from lmdeploy.pytorch.models.dspark_heads import build_dspark_head, compute_dspark_proposal_ids
from lmdeploy.pytorch.models.patch import build_model_context


def shell():
    m = Draft.__new__(Draft)
    nn.Module.__init__(m)
    return m


def hc_model():
    m = shell()
    m.config = SimpleNamespace(rms_norm_eps=1.e-6, hc_eps=1.e-6)
    m.hc_head_fn = torch.randn(4, 4 * 32, device='cuda')
    m.hc_head_base = torch.randn(4, device='cuda')
    m.hc_head_scale = torch.ones(1, device='cuda')
    return m


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


@pytest.mark.parametrize('kind', ['vanilla', 'gated', 'rnn'])
@pytest.mark.parametrize('batch', [1, 4])
def test_hc_proposal_reference(kind, batch):
    torch.manual_seed(28)
    m = hc_model()
    m.dspark_num_speculative_tokens = m.dspark_draft_query_len = 3
    m.dspark_sample_from_anchor = True
    cfg = SimpleNamespace(markov_head_type=kind, vocab_size=53, draft_vocab_size=53, markov_rank=8, hidden_size=32)
    with build_model_context(BuildModelContext()):
        m.markov_head = build_dspark_head(cfg, dtype=torch.bfloat16, device='cuda')
    with torch.no_grad():
        for p in m.markov_head.parameters():
            p.normal_(std=.05)
    m.norm = nn.LayerNorm(32, device='cuda', dtype=torch.bfloat16)
    m.output_head = nn.Linear(32, 53, device='cuda', dtype=torch.bfloat16)
    h = torch.randn(1, batch * 3, 4, 32, dtype=torch.bfloat16, device='cuda')
    ids = torch.randint(53, (1, batch * 3), device='cuda')
    block = h.reshape(batch, 3, 4, 32)
    logits = m.output_head(m.norm(m._collapse_hc(block)))
    prev = ids.view(batch, 3)[:, 0]
    state = m.init_sequential_state(batch, h.dtype, h.device)
    expected = []
    for i in range(3):
        pos = m._collapse_hc(block[:, i:i + 1]).squeeze(1)
        bias, state = m.markov_head.step(prev, pos, state)
        prev = (logits[:, i] + bias).argmax(dim=-1)
        expected.append(prev)
    with patch.object(m, '_collapse_hc', wraps=m._collapse_hc) as collapse:
        actual = compute_dspark_proposal_ids(m, h, ids)
    assert collapse.call_count == 1
    torch.testing.assert_close(actual, torch.stack(expected, dim=1), rtol=0, atol=0)


@pytest.mark.parametrize('magnitude', [0., 1.e-30, 1.0078125, 65536.])
@pytest.mark.parametrize('strided', [False, True])
def test_hc_boundary(magnitude, strided):
    torch.manual_seed(29)
    m = hc_model()
    h = torch.randn(4, 6, 4, 32, device='cuda').mul_(magnitude).bfloat16()
    if strided:
        h = h[:, ::2]
    flat = h.flatten(2).float()
    proj = nn.functional.linear(flat, m.hc_head_fn)
    mixes = proj * torch.rsqrt(flat.square().mean(-1, keepdim=True) + m.config.rms_norm_eps)
    gate = torch.sigmoid(mixes * m.hc_head_scale + m.hc_head_base) + m.config.hc_eps
    expected = (h.float() * gate.unsqueeze(-1)).sum(-2).bfloat16()
    torch.testing.assert_close(m._collapse_hc(h), expected, rtol=.008, atol=1.e-6)


def test_shuffled_wkv_weights_and_window():
    from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear, MergedBlockedF8Linear

    torch.manual_seed(30)
    m = shell()
    m.num_stages = 3
    kwargs = dict(bias=False, dtype=torch.bfloat16, device='cuda', is_tp=False)
    with build_model_context(BuildModelContext()):
        m.context_wkv = MergedBlockedF8Linear(256, [512] * 3, **kwargs)
        m.layers = nn.ModuleList([nn.Module() for _ in range(3)])
        for layer in m.layers:
            layer.attn = nn.Module()
            layer.attn.wkv = BlockedF8Linear(256, 512, **kwargs)
    staged = [(torch.randn(512, 256, device='cuda').to(torch.float8_e4m3fn),
               torch.rand(4, 2, device='cuda') + i + 1) for i in range(3)]
    order = [(2, 1), (0, 0), (1, 1), (2, 0), (0, 1), (1, 0)]
    m.load_weights([(f'mtp.{i}.attn.wkv.{("weight", "scale")[j]}', staged[i][j]) for i, j in order])
    for i, layer in enumerate(m.layers):
        torch.testing.assert_close(layer.attn.wkv.weight.view(torch.uint8), staged[i][0].view(torch.uint8))
        torch.testing.assert_close(m.context_wkv.weight_scale_inv.chunk(3)[i], staged[i][1])

    # The weight loader above only copies bytes; the forward below compiles native E4M3 operations.
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip('native FP8 E4M3 forward requires SM89 or newer')

    x = torch.randn(16, 256, device='cuda', dtype=torch.bfloat16)
    slots = torch.arange(16, device='cuda') % 2
    positions = (torch.arange(16, device='cuda') + 130) % 134
    joined = m.context_wkv(x).split(512, dim=-1)
    for i, layer in enumerate(m.layers):
        ref = layer.attn.wkv(x)
        torch.testing.assert_close(joined[i], ref, atol=0, rtol=0)
        buffers = []
        for values in (ref, joined[i].contiguous()):
            buf = torch.zeros(2, 134, 584, device='cuda', dtype=torch.float8_e4m3fn)
            pack_window_tokens_fp8(values, buf, slots, positions)
            buffers.append(buf.view(torch.uint8))
        torch.testing.assert_close(*buffers, atol=0, rtol=0)
