# Copyright (c) OpenMMLab. All rights reserved.
import asyncio

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.models.glm_moe_dsa import DSATopKIndicesBuffer
from lmdeploy.pytorch.models.glm_moe_dsa_mtp import GlmMoeDsaMultiTokenPredictor
from lmdeploy.pytorch.spec_decode.proposers.base import BaseSpecProposer
from lmdeploy.pytorch.spec_decode.proposers.deepseek_mtp import DeepseekMTP
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs


class _GuidedHelper:

    async def prepare_bitmask(self, logits, processors):
        return None

    def apply_bitmask(self, logits, bitmask):
        raise AssertionError('no bitmask was returned')

    async def accept_draft_tokens(self, draft_token_ids, processors):
        return None


class _DummyDraft(nn.Module):

    uses_dsa_topk_buffer = True

    def __init__(self):
        super().__init__()
        self.compacted = None
        self.prepare_calls = 0

    def compact_topk_indices(self, row_indices):
        self.compacted = row_indices

    def prepare_hidden_states_for_logits(self, hidden_states):
        self.prepare_calls += 1
        return hidden_states + 10


class _DummyTarget(nn.Module):

    def get_logits(self, hidden_states):
        self.hidden_states = hidden_states
        logits = hidden_states.new_zeros(1, hidden_states.size(1), 8)
        logits[..., 5] = 1
        return logits


def test_proposer_reuses_topk_and_recycles_postnorm_hidden_states():
    proposer = object.__new__(DeepseekMTP)
    proposer.model = _DummyDraft()
    proposer.target_model = _DummyTarget()
    proposer.guided_helper = _GuidedHelper()
    hidden_states = torch.arange(12, dtype=torch.float32).view(1, 3, 4)
    outputs = dict(hidden_states=hidden_states, model_metas=[{'keep': 1}, {'keep': 2}])
    extra_inputs = ARSpecExtraInputs(last_token_indices=torch.tensor([2, 0]))

    draft_ids, model_metas, recurrent_hidden = asyncio.run(
        proposer.get_outputs(outputs, model_inputs=None, extra_inputs=extra_inputs))

    selected_hidden = hidden_states[:, [2, 0]]
    assert draft_ids.tolist() == [[5], [5]]
    assert torch.equal(recurrent_hidden, selected_hidden + 10)
    assert torch.equal(proposer.target_model.hidden_states, selected_hidden + 10)
    assert proposer.model.prepare_calls == 1
    assert proposer.model.compacted is extra_inputs.last_token_indices
    assert [meta['keep'] for meta in model_metas] == [1, 2]
    assert all(meta['skip_topk'] for meta in model_metas)


def test_proposer_binds_target_embedding_and_keeps_draft_topk_buffer(monkeypatch):

    class _Draft(nn.Module):

        uses_dsa_topk_buffer = True

        def __init__(self):
            super().__init__()
            self.embed_tokens = None
            self.topk_indices_buffer = DSATopKIndicesBuffer(topk=2)

        def set_input_embeddings(self, embed_tokens):
            self.embed_tokens = embed_tokens

        def get_input_embeddings(self):
            return self.embed_tokens

    class _Target(nn.Module):

        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(8, 4)
            self.model = nn.Module()
            self.model.topk_indices_buffer = DSATopKIndicesBuffer(topk=2)

        def get_input_embeddings(self):
            return self.embedding

    draft = _Draft()
    draft_topk_indices_buffer = draft.topk_indices_buffer
    target = _Target()
    proposer = object.__new__(DeepseekMTP)

    def build_model(self, empty_init, target_model=None, build_model_ctx=None):
        self.model = draft
        self.target_model = target_model

    monkeypatch.setattr(BaseSpecProposer, 'build_model', build_model)
    proposer.build_model(empty_init=True, target_model=target)

    assert draft.embed_tokens is target.embedding
    assert draft.topk_indices_buffer is draft_topk_indices_buffer
    assert draft.topk_indices_buffer is not target.model.topk_indices_buffer


@pytest.mark.parametrize(('uses_topk_buffer', 'supports_binding'),
                         [(False, True), (True, False)])
def test_proposer_skips_unsupported_target_embedding_binding(
        monkeypatch, uses_topk_buffer, supports_binding):

    class _Draft(nn.Module):

        uses_dsa_topk_buffer = uses_topk_buffer

    proposer = object.__new__(DeepseekMTP)
    draft = _Draft()
    if supports_binding:
        draft.set_input_embeddings = lambda _: pytest.fail(
            'disabled top-k sharing must not bind embeddings')

    def build_model(self, empty_init, target_model=None, build_model_ctx=None):
        self.model = draft
        self.target_model = target_model

    monkeypatch.setattr(BaseSpecProposer, 'build_model', build_model)
    proposer.build_model(empty_init=True, target_model=nn.Module())


def test_glm_mtp_prepares_postnorm_hidden_for_logits():

    class _SharedHead(nn.Module):

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, hidden_states):
            self.calls += 1
            return hidden_states + 10

    class _Layer(nn.Module):

        def __init__(self):
            super().__init__()
            self.shared_head = _SharedHead()

        def forward(self, input_ids, position_ids, previous_hidden_states, past_key_value, **kwargs):
            return previous_hidden_states + 3

    predictor = object.__new__(GlmMoeDsaMultiTokenPredictor)
    nn.Module.__init__(predictor)
    predictor.mtp_start_layer_idx = 5
    predictor.num_mtp_layers = 1
    predictor.layers = nn.ModuleDict({'5': _Layer()})
    previous_hidden = torch.zeros(1, 1, 4)

    raw_hidden = predictor(torch.zeros(1, 1, dtype=torch.long),
                           torch.zeros(1, 1, dtype=torch.long),
                           previous_hidden,
                           past_key_values=[[None]],
                           inputs_embeds=torch.zeros_like(previous_hidden))
    logits_hidden = predictor.prepare_hidden_states_for_logits(raw_hidden)

    expected = previous_hidden + 13
    assert torch.equal(logits_hidden, expected)
    assert predictor.layers['5'].shared_head.calls == 1


def test_topk_buffer_compaction_preserves_selected_order():
    buffer = DSATopKIndicesBuffer(topk=2)
    rows = torch.tensor([[0, 1], [10, 11], [20, 21]], dtype=torch.int32)
    buffer.write(rows)

    compacted = buffer.compact(torch.tensor([2, 0]))

    assert torch.equal(compacted, rows[[2, 0]])


def test_topk_buffer_does_not_reuse_stale_indices_for_dense_prefill():
    buffer = DSATopKIndicesBuffer(topk=2)
    rows = torch.tensor([[0, 1]], dtype=torch.int32)
    buffer.write(rows)

    buffer.write(None)

    assert buffer.read(num_tokens=1, device=rows.device) is None


def test_topk_capacity_is_updated_before_graph_key_and_never_shrinks(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.deepseek_mtp import DeepseekMTPModel
    from lmdeploy.pytorch.models.glm_moe_dsa_mtp import GlmMoeDsaMTPModel

    model = object.__new__(GlmMoeDsaMTPModel)
    nn.Module.__init__(model)
    model.topk_indices_buffer = DSATopKIndicesBuffer(2)
    model.uses_dsa_topk_buffer = True
    # Simulate startup reservation, an oversized prefill, then normal decode.
    model.topk_indices_buffer.ensure(8, torch.device('cpu'))
    old = model.topk_indices_buffer.indices
    monkeypatch.setattr(DeepseekMTPModel, 'prepare_inputs_for_generation',
                        lambda self, **kwargs: dict(input_ids=kwargs['context'].input_ids))
    context = SimpleNamespace(input_ids=torch.zeros(1, 9, dtype=torch.long), model_metas=None)
    inputs = model.prepare_inputs_for_generation([], context=context)
    assert model.get_cudagraph_extra_key(**inputs) == (9, False)
    assert model.topk_indices_buffer.indices.data_ptr() != old.data_ptr()
    new = model.topk_indices_buffer.indices
    context.input_ids = torch.zeros(1, 1, dtype=torch.long)
    context.model_metas = [dict(skip_topk=True)]
    inputs = model.prepare_inputs_for_generation([], context=context)
    assert model.get_cudagraph_extra_key(**inputs) == (9, True)
    assert model.topk_indices_buffer.indices is new
    # An invalid oversized reuse must not allocate uninitialized indices and
    # bypass the buffer's existing "seed before reuse" check.
    context.input_ids = torch.zeros(1, 10, dtype=torch.long)
    model.prepare_inputs_for_generation([], context=context)
    assert model.topk_indices_buffer.indices is new
    with pytest.raises(RuntimeError, match='before the shared buffer is populated'):
        model.topk_indices_buffer.read(10, torch.device('cpu'))


def test_topk_capacity_is_dp_global_and_monotonic(monkeypatch):
    from types import SimpleNamespace

    import lmdeploy.pytorch.models.glm_moe_dsa as dsa_mod

    class _CtxMgr:

        def __init__(self, context):
            self._context = context

        def current_context(self):
            return self._context

    context = SimpleNamespace(
        cache_config=SimpleNamespace(max_prefill_token_num=4),
        dp_meta=SimpleNamespace(dp_draft_num_tokens=[4, 11, 7]),
    )
    monkeypatch.setattr(dsa_mod, 'get_step_ctx_manager', lambda: _CtxMgr(context))

    # Local token counts differ, but the DP-gathered draft counts make the
    # capacity (and thus the NPUGraph key) identical on every rank.
    rank0 = DSATopKIndicesBuffer(topk=2)
    rank1 = DSATopKIndicesBuffer(topk=2)
    rank0.ensure(4, torch.device('cpu'))
    rank1.ensure(9, torch.device('cpu'))
    assert rank0.indices.size(0) == 11
    assert rank1.indices.size(0) == 11

    # A later, smaller step must not shrink the allocation.
    context.dp_meta = SimpleNamespace(dp_draft_num_tokens=[1, 1])
    rank0.ensure(1, torch.device('cpu'))
    assert rank0.indices.size(0) == 11


@pytest.mark.parametrize('model_metas', [None, [dict(skip_topk=True)]])
def test_disabled_topk_buffer_does_not_allocate_or_change_graph_key(monkeypatch, model_metas):
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.deepseek_mtp import DeepseekMTPModel
    from lmdeploy.pytorch.models.glm_moe_dsa_mtp import GlmMoeDsaMTPModel

    model = object.__new__(GlmMoeDsaMTPModel)
    nn.Module.__init__(model)
    model.topk_indices_buffer = DSATopKIndicesBuffer(2)
    model.uses_dsa_topk_buffer = False
    monkeypatch.setattr(DeepseekMTPModel, 'prepare_inputs_for_generation',
                        lambda self, **kwargs: dict(input_ids=kwargs['context'].input_ids))
    for num_tokens in [1, 9, 1]:
        context = SimpleNamespace(input_ids=torch.zeros(1, num_tokens, dtype=torch.long),
                                  model_metas=model_metas)
        inputs = model.prepare_inputs_for_generation([], context=context)
        assert inputs['skip_topk'] is False
        assert model.topk_indices_buffer.indices is None
        assert model.get_cudagraph_extra_key(**inputs) == (0, False)
