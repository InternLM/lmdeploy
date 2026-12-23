"""Builder admission only; actual ParallelLMHead arithmetic has GPU
coverage."""
from math import lcm
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.mark.parametrize(
    'overrides,expected',
    [
        ({'tp': 2}, True),
        ({'tp': 3}, True),
        ({'tp': 4}, True),
        ({'tp': 5}, True),
        ({'tp': 8}, True),
        ({'tp': 1}, False),
        ({'tp': 16}, False),
        ({'bi': False}, False),
        ({'fp32': False}, False),
        ({'collective': False}, False),
        ({'tied': True}, False),
        ({'hidden': 4096}, False),
        ({'dp': 2}, False),
        ({'ep': 2}, False),
        ({'micro': True}, False),
        ({'vocab': 8192}, False),
        ({'vocab': 248321, 'tp': 3}, True),
    ],
)
def test_qwen_bi_vocab_head_admission(monkeypatch, overrides, expected):
    cuda_initialized = torch.cuda.is_initialized()
    from lmdeploy.pytorch.model_inputs import BuildModelContext, SpecModelBuildContext
    from lmdeploy.pytorch.models import qwen3_5_moe as mod
    from lmdeploy.pytorch.models.patch import build_model_context

    setting = dict(tp=4, dp=1, ep=1, bi=True, fp32=True, tied=False, micro=False, hidden=2048, vocab=248320)
    setting.update(overrides)
    calls = []

    class Head(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            calls.append(('parallel', args, kwargs))

    def fallback(self, *args, **kwargs):
        calls.append(('legacy', args, kwargs))
        return nn.Identity()

    config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=setting['hidden'], vocab_size=setting['vocab'],
                                                        num_hidden_layers=40, num_experts_per_tok=8))
    dist_config = SimpleNamespace(attn_tp=setting['tp'], dp=setting['dp'], ep=setting['ep'],
                                  enable_microbatch=setting['micro'])
    monkeypatch.setattr(mod, 'get_dist_manager', lambda: SimpleNamespace(current_config=lambda: dist_config))
    monkeypatch.setattr(mod, 'Qwen3_5MoeInputProcessor', lambda *a, **kw: object())
    monkeypatch.setattr(mod, 'Qwen3_5MoeModel', lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(mod, 'ParallelLMHead', Head)
    monkeypatch.setattr(mod.Qwen3_5MoeForConditionalGeneration, 'build_lm_head', fallback)
    spec = SpecModelBuildContext(target_logits_collective=setting.get('collective', True))
    context = BuildModelContext(spec_model_ctx=spec, enable_batch_invariant=setting['bi'], fp32_lm_head=setting['fp32'],
                                tie_word_embeddings=setting['tied'], num_spec_tokens=3,
                                enable_return_routed_experts=True)
    with build_model_context(context):
        model = mod.Qwen3_5MoeForConditionalGeneration(config, None, dtype=torch.bfloat16, device='cpu')
    assert len(calls) == 1
    kind, args, kwargs = calls[0]
    assert (kind == 'parallel') is expected
    if expected:
        assert args == (setting['vocab'], setting['hidden'])
        assert kwargs == dict(dtype=torch.float32, device='cpu', padding_size=lcm(64, setting['tp']))
    else:
        assert args == (setting['hidden'], setting['vocab'])
        assert kwargs == dict(bias=False, dtype=torch.bfloat16, device='cpu')
    assert model.routed_experts_shape == (40, 8) and model.is_spec_decoding and model.enable_return_routed_experts
    assert torch.cuda.is_initialized() == cuda_initialized


@pytest.mark.parametrize('target_tp,draft_tp,enabled,expected', [(4, 4, True, True), (4, 1, True, False),
                                                               (8, 4, True, False), (1, 1, True, True),
                                                               (4, 1, False, True)])
def test_spec_context_collective_target_logits(target_tp, draft_tp, enabled, expected):
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent.specdecode_config = SimpleNamespace(target_layer_ids=(1, 6), mask_token_id=77) if enabled else None
    agent.dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=target_tp))
    agent.draft_dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=draft_tp))
    result = agent.build_model_context()
    assert result.target_logits_collective is expected
    if enabled:
        assert result.target_aux_hidden_state_layers == (1, 6) and result.speculative_mask_token_id == 77
