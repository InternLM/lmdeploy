# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise DSpark context materialization and block proposal end to end."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext
from lmdeploy.pytorch.model_inputs import BuildModelContext, ModelInputs
from lmdeploy.pytorch.models.deepseek_v41 import draft as draft_module
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.spec_decode.proposers.base import BaseSpecProposer
from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark


class _ZeroFFN(nn.Module):

    def __init__(self, config, **kwargs):
        super().__init__()

    def forward(self, x):
        return torch.zeros_like(x)


@pytest.mark.parametrize('dtype,fp32_lm_head', [(torch.float32, False), (torch.bfloat16, True)])
@torch.no_grad()
def test_dspark_forward_after_context_materialization(monkeypatch, dtype, fp32_lm_head):
    monkeypatch.setattr(draft_module, 'V41MoE', _ZeroFFN)
    config = SimpleNamespace(
        num_hidden_layers=2, target_layer_ids=[0], hidden_size=4,
        vocab_size=16, num_attention_heads=2, head_dim=4,
        qk_rope_head_dim=2, q_lora_rank=4, o_groups=2,
        o_lora_rank=2, sliding_window=2, rms_norm_eps=1e-6,
        hc_mult=2, hc_sinkhorn_iters=2, hc_eps=1e-6,
        dspark_n_routed_experts=2, dspark_num_experts_per_tok=1,
        dspark_draft_query_len=2, dspark_num_speculative_tokens=2,
        dspark_markov_rank=4, rope_theta=10000,
        quantization_config=None)
    holder = SimpleNamespace(context=None)
    manager = SimpleNamespace(current_context=lambda: holder.context)
    with build_model_context(BuildModelContext(fp32_lm_head=fp32_lm_head)):
        model = draft_module.DeepseekV41DSparkModel(config, manager, dtype=dtype, device='cpu')
        shared_head = model.build_lm_head(config.hidden_size, config.vocab_size, dtype=dtype, device='cpu')
    model.set_input_embeddings(nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype))
    model.set_output_head(shared_head)
    for param in model.parameters():
        param.fill_(0.01)
    requests = collect_block_cache_requests(model,
                                            BlockCacheRequestContext(BlockCacheGeometry(4, 4)))
    counts = {}
    for request in requests:
        counts[request.name] = counts.get(request.name, 0) + 1
    caches = {request.name: torch.zeros(counts[request.name], 2, *request.shape)
              for request in requests}
    holder.context = SimpleNamespace(
        q_seqlens=torch.tensor([3]), block_caches=caches,
        block_offsets=torch.tensor([[0, 1]]),
        cache_config=SimpleNamespace(block_size=4))
    model.precompute_and_store_context_kv(torch.ones(3, 4, dtype=dtype), torch.arange(3),
                                           None, None, 3)
    result = model(torch.tensor([[1, 2]]), torch.tensor([[3, 4]]))
    assert result['hidden_states'].shape == (1, 2, 4)
    assert result['draft_token_ids'].shape == (1, 2)
    assert result['draft_confidence'].shape == (1, 2)
    assert torch.isfinite(result['hidden_states']).all()


def test_bundled_dspark_uses_five_query_rows_for_five_proposals():
    config = SimpleNamespace(mask_token_id=15, target_layer_ids=(0,),
                             num_speculative_tokens=5, model_config=None,
                             dspark=SimpleNamespace(draft_query_len=5))
    proposer = DSpark(config, device='cpu')
    inputs = ModelInputs(input_ids=torch.tensor([[1]]), seq_length=torch.tensor([1]),
                         history_lengths=torch.tensor([4]),
                         block_offsets=torch.zeros((1, 2), dtype=torch.int32),
                         num_ignored_history=torch.zeros(1, dtype=torch.long),
                         is_decoding=False, max_q_seqlen=1, max_kv_seqlen=5,
                         sum_kv_seqlen=5)
    query = proposer._build_query_inputs(inputs, torch.tensor([1]), torch.tensor([2]))
    assert query.input_ids.tolist() == [[2, 15, 15, 15, 15]]
    assert query.target_position_ids.tolist() == [[5, 6, 7, 8, 9]]


def test_dspark_shares_projection_without_target_normalization(monkeypatch):
    class Target(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 4)
            self.norm = nn.LayerNorm(4)
            self.head = nn.Linear(4, 16, bias=False)

        def get_input_embeddings(self):
            return self.embed

        def get_logits(self, hidden):
            return self.head(self.norm(hidden))

    class Draft:
        supports_full_context_materialization = True
        has_own_output_head = False

        def set_input_embeddings(self, module):
            self.embed = module

        def set_output_head(self, module):
            self.head = module

    target, draft = Target(), Draft()
    monkeypatch.setattr(BaseSpecProposer, 'build_model',
                        lambda self, *args, **kwargs: setattr(self, 'model', draft))
    proposer = DSpark(SimpleNamespace(num_speculative_tokens=5), device='cpu')
    proposer.build_model(empty_init=True, target_model=target)
    assert draft.embed is target.embed
    assert draft.head is target.head
