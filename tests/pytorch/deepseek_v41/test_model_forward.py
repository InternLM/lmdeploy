# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise the target's complete token path with a small CPU checkpoint."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.deepseek_v41 import model as model_module
from lmdeploy.pytorch.models.deepseek_v41.draft import DeepseekV41DSparkModel
from lmdeploy.pytorch.models.patch import build_model_context


class _ZeroFFN(nn.Module):

    def __init__(self, config, **kwargs):
        super().__init__()

    def forward(self, x, image_mask=None):
        return torch.zeros_like(x)


def _config():
    outer = {'model_type': 'deepseek_v41', 'image_token_id': 42,
             'vision_config': {'hidden_size': 4}}
    text = dict(hidden_size=4, vocab_size=16, num_hidden_layers=2,
                num_attention_heads=2, head_dim=4, qk_rope_head_dim=2,
                q_lora_rank=4, o_groups=2, o_lora_rank=2,
                sliding_window=2, rms_norm_eps=1e-6,
                hc_mult=2, hc_sinkhorn_iters=2, hc_eps=1e-6,
                compress_ratios=[0, 0], kv_source_layer_ids=[],
                index_source_layer_ids=[], candidate_source_layer_id=-1,
                engram_layer_ids=[], engram_num_embeddings=[],
                num_nextn_predict_layers=0, dspark_block_size=0,
                dspark_target_layer_ids=[], rope_theta=10000,
                rope_scaling={'original_max_position_embeddings': 8,
                              'factor': 1, 'beta_fast': 32, 'beta_slow': 1},
                model_type='deepseek_v41_text')
    outer.update(model_type='deepseek_v41', image_token_id=15,
                 quantization_config=None, text_config=text)
    return SimpleNamespace(**outer)


@pytest.mark.parametrize('fp32_lm_head', [False, True])
@pytest.mark.parametrize('path', ['target', 'draft_logits', 'draft_base'])
@torch.no_grad()
def test_bf16_hidden_states_use_configured_head_dtype(monkeypatch, fp32_lm_head, path):
    monkeypatch.setattr(model_module, 'V41MoE', _ZeroFFN)
    monkeypatch.setattr(model_module, 'ViT', lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(model_module, 'Aligner', lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(model_module, 'build_vision_args', lambda config: None)
    config = _config()
    with build_model_context(BuildModelContext(fp32_lm_head=fp32_lm_head)):
        model = model_module.DeepseekV41ForCausalLM(config, None, dtype=torch.bfloat16, device='cpu')
    dtype = torch.float32 if fp32_lm_head else torch.bfloat16
    assert model.head.weight.dtype == dtype
    model.head.weight.copy_(torch.randn_like(model.head.weight))
    hidden = torch.randn(2, 3, config.text_config['hidden_size']).bfloat16()
    if path == 'target':
        projected = hidden.float() * torch.rsqrt(
            hidden.float().square().mean(-1, keepdim=True) + config.text_config['rms_norm_eps'])
        projected = projected.bfloat16()
        actual = model.get_logits(hidden)
    else:
        draft = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
        nn.Module.__init__(draft)
        draft.set_output_head(model.head)
        projected = hidden
        project = draft.get_logits if path == 'draft_logits' else draft.compute_base_logits
        actual = project(hidden)
    expected = torch.nn.functional.linear(projected.to(dtype), model.head.weight)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert hidden.dtype == torch.bfloat16


@torch.no_grad()
def test_target_forward_preserves_chunking(monkeypatch):
    monkeypatch.setattr(model_module, 'V41MoE', _ZeroFFN)
    monkeypatch.setattr(model_module, 'ViT', lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(model_module, 'Aligner', lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(model_module, 'build_vision_args', lambda config: None)
    config = _config()
    holder = SimpleNamespace(context=None)
    manager = SimpleNamespace(current_context=lambda: holder.context)
    model = model_module.DeepseekV41ForCausalLM(config, manager,
                                                 dtype=torch.float32, device='cpu')
    for param in model.parameters():
        param.fill_(0.01)
    requests = collect_block_cache_requests(model,
                                            BlockCacheRequestContext(BlockCacheGeometry(4, 4)))
    counts = {}
    for request in requests:
        counts[request.name] = counts.get(request.name, 0) + 1

    def run(chunks):
        caches = {request.name: torch.zeros(counts[request.name], 2, *request.shape)
                  for request in requests}
        outputs = []
        offset = 0
        for tokens in chunks:
            n = len(tokens)
            holder.context = SimpleNamespace(
                q_seqlens=torch.tensor([n]), block_caches=caches,
                block_offsets=torch.tensor([[0, 1]]),
                cache_config=SimpleNamespace(block_size=4),
                input_multimodals=None, engram_history_ids=None)
            result = model(torch.tensor([tokens]), torch.arange(offset, offset + n)[None],
                           state_ids=torch.tensor([0]))
            outputs.append(result['hidden_states'].squeeze(0))
            offset += n
        return torch.cat(outputs)

    torch.testing.assert_close(run([[1, 2, 3]]), run([[1, 2], [3]]),
                               atol=1e-5, rtol=1e-5)
