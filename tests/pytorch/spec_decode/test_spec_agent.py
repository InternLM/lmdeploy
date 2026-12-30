import asyncio
import inspect
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs
from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.proposers.base import (
    ProposalContext,
    ProposalMethod,
    ProposalWarmupCase,
    ProposalWarmupPlan,
)
from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

device = 'cuda' if torch.cuda.is_available() else 'cpu'


@pytest.mark.parametrize('key', ['ignored_layers', 'modules_to_not_convert'])
def test_mtp_normalizes_own_quant_exclusions(monkeypatch, key):
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.spec_decode.proposers import base
    from lmdeploy.pytorch.spec_decode.proposers.deepseek_mtp import DeepseekMTP

    layers = ['mtp.layers.0.self_attn.q_proj', 'mtp.layers.0.mlp.shared_expert.gate_proj']
    hf = SimpleNamespace(quantization_config={'quant_method': 'fp8', key: layers.copy()})
    draft = QuantizationConfig.from_config(hf)
    target = QuantizationConfig(quant_method='fp8', ignored_layers=['target.only'])
    ctx = BuildModelContext(quant_config=target)
    config = SimpleNamespace(custom_module_map=None, quant_config=draft)
    proposer = DeepseekMTP(SimpleNamespace(model='mtp', model_config=config, num_speculative_tokens=3))
    build = Mock(return_value=torch.nn.Module())
    monkeypatch.setattr(base, 'build_patched_model', build)
    for _ in range(2):
        proposer.build_model(empty_init=True, build_model_ctx=ctx)
        quant = build.call_args.kwargs['build_model_ctx'].quant_config
        assert quant.get_quant_method('mtp.layers.0.self_attn.qkv_proj') is None
        assert quant.get_quant_method('mtp.layers.0.mlp.shared_expert.gate_up_proj') is None
        assert quant.get_quant_method('target.only') == 'fp8'
        assert len(quant.ignored_layers) == 4
    assert ctx.quant_config is target and target.ignored_layers == ['target.only']
    assert draft.ignored_layers == layers and hf.quantization_config[key] == layers


@pytest.mark.parametrize('method,expected,owns_proposer', [
    (None, None, False),
    ('qwen3_5_mtp', ProposalMethod.AUTOREGRESSIVE, False),
    ('dflash', ProposalMethod.DIFFUSION, False),
    ('dspark', ProposalMethod.DIFFUSION, False),
    ('test_block_proposer', ProposalMethod.DIFFUSION, False),
    ('dspark', ProposalMethod.DIFFUSION, True),
])
def test_get_proposal_method_without_rank_local_dependency(monkeypatch, method, expected, owns_proposer):
    from lmdeploy.pytorch.spec_decode.proposers.base import SPEC_PROPOSERS

    # A new registered name inherits the protocol, without an algorithm allowlist.
    monkeypatch.setitem(SPEC_PROPOSERS.module_dict, 'test_block_proposer', DFlash)
    agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent.method = method
    agent.proposer = (SPEC_PROPOSERS.get(method).__new__(SPEC_PROPOSERS.get(method))
                      if owns_proposer and method is not None else None)
    assert agent.get_proposal_method() == expected


@pytest.mark.parametrize('policy', ['greedy', 'sampled', 'mixed', 'unrestricted'])
@pytest.mark.parametrize('proposal_mode', ['legacy', 'valid', 'missing', 'stale'])
@pytest.mark.parametrize('adaptive', [False, True])
def test_rejection_sampling_delegates_complete_logits(monkeypatch, proposal_mode, policy, adaptive):
    """The agent delegates routing and bonus sampling to RejectionSampler."""
    batch_size = 4 if adaptive else 2
    num_spec_tokens = 2
    num_positions = num_spec_tokens + 1
    vocab_size = 16
    expected_target_ids = torch.tensor([
        [3, 4, 5],
        [6, 7, 8],
    ]).repeat(batch_size // 2, 1)
    target_logits = torch.full(
        (batch_size * num_positions, vocab_size),
        -100.0,
    )
    target_logits.scatter_(
        1,
        expected_target_ids.flatten()[:, None],
        100.0,
    )
    draft_token_ids = expected_target_ids[:, :-1].clone()

    class _FakeLogitsProcessor:

        def __init__(self, *args, **kwargs):
            pass

        async def __call__(self, logits):
            return logits, None

        def sampling(self, logits):
            raise AssertionError('greedy fast path must not sample bonus separately')

    class _GuidedHelper:

        def cleanup_sessions(self, sessions):
            pass

        def get_processors(self, session_ctx, response_formats):
            return {}

        async def accept_rejection_sampled_tokens(self, *args, **kwargs):
            pass

    class _RecordingRejectionSampler:

        def __init__(self):
            self.target_logits = None

        def __call__(self, actual_target_logits, actual_draft_token_ids,
                     actual_sampling_inputs, draft_probs=None):
            if proposal_mode == 'valid' and policy != 'greedy':
                torch.testing.assert_close(draft_probs, expected_draft_probs)
            else:
                assert draft_probs is None
            self.target_logits = actual_target_logits
            assert torch.equal(actual_draft_token_ids, draft_token_ids)
            assert actual_sampling_inputs.batch_size == batch_size * num_positions
            target_token_ids = actual_target_logits.argmax(dim=-1)
            return (
                target_token_ids,
                target_token_ids.new_zeros(batch_size),
                target_token_ids[:, -1],
            )

    monkeypatch.setattr(
        'lmdeploy.pytorch.spec_decode.spec_agent.FusedLogitsProcessor',
        _FakeLogitsProcessor,
    )
    rejection_sampler = _RecordingRejectionSampler()
    agent = object.__new__(SpecModelAgent)
    agent.num_spec_tokens = num_spec_tokens
    agent.specdecode_config = SimpleNamespace(model_config=None)
    agent.misc_config = SimpleNamespace(logprobs_mode=None)
    agent.guided_helper = _GuidedHelper()
    agent.rejection_sampler = rejection_sampler
    model_inputs = ModelInputs(
        input_ids=torch.zeros(1, batch_size * num_positions, dtype=torch.long),
        seq_length=torch.full((batch_size, ), num_positions, dtype=torch.long),
        history_lengths=torch.zeros(batch_size, dtype=torch.long),
        block_offsets=torch.zeros(batch_size, 1, dtype=torch.long),
        num_ignored_history=torch.zeros(batch_size, dtype=torch.long),
        is_decoding=True,
        max_q_seqlen=num_positions,
        max_kv_seqlen=num_positions,
        sum_kv_seqlen=batch_size * num_positions,
    )
    extra_inputs = ARSpecExtraInputs(
        target_logits=target_logits,
        output_draft_token_ids=draft_token_ids,
        draft_confidence=SimpleNamespace() if adaptive else None,
    )
    sampling_inputs = SamplingInputs(max_top_k=1 if policy == 'greedy' else 4, batch_size=batch_size,
                                     top_k=torch.tensor([1 if policy != 'sampled' else 4,
                                                         1 if policy == 'greedy' else 4]).repeat(batch_size // 2),
                                     has_greedy=policy != 'sampled')
    if policy == 'unrestricted':
        sampling_inputs = SamplingInputs(max_top_k=0, batch_size=batch_size)
    if proposal_mode != 'legacy':
        from lmdeploy.pytorch.spec_decode.proposal import CandidateProposal
        agent.specdecode_config.model_config = SimpleNamespace(hf_config=SimpleNamespace(
            architectures=['DFlash2DraftModel']))
        if proposal_mode != 'missing':
            extra_inputs.proposal = CandidateProposal(
                draft_token_ids[:, :, None], torch.ones(batch_size, num_spec_tokens, 1),
                draft_token_ids, torch.zeros(batch_size, dtype=torch.long),
                torch.full((batch_size,), int(proposal_mode == 'stale')), torch.ones(batch_size, dtype=torch.bool))
            expected_draft_probs = extra_inputs.proposal.dense(vocab_size)
            extra_inputs.proposal.dense = Mock(wraps=extra_inputs.proposal.dense)
        if proposal_mode in ('missing', 'stale'):
            with pytest.raises(RuntimeError, match='missing|stale'):
                asyncio.run(agent._rejection_sampling(model_inputs, extra_inputs, sampling_inputs))
            return

    output = asyncio.run(
        agent._rejection_sampling(model_inputs, extra_inputs, sampling_inputs))

    assert torch.equal(
        rejection_sampler.target_logits,
        target_logits.view(batch_size, num_positions, vocab_size),
    )
    if proposal_mode == 'valid':
        if policy == 'greedy':
            extra_inputs.proposal.dense.assert_not_called()
        else:
            extra_inputs.proposal.dense.assert_called_once()
    assert output.proposal is None
    assert torch.equal(output.output_token_ids, expected_target_ids)
    assert torch.equal(output.next_token_ids, expected_target_ids[:, -1])


def _make_non_last_chunk_inputs(dp_meta=None):
    from lmdeploy.pytorch.model_inputs import ModelInputs
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    batch_size = 2
    inputs = ModelInputs(
        input_ids=torch.zeros((1, batch_size), dtype=torch.long),
        seq_length=torch.ones(batch_size, dtype=torch.long),
        history_lengths=torch.zeros(batch_size, dtype=torch.long),
        block_offsets=torch.zeros((batch_size, 1), dtype=torch.long),
        is_decoding=True,
        num_ignored_history=torch.zeros(batch_size, dtype=torch.long),
        max_q_seqlen=1,
        max_kv_seqlen=1,
        sum_kv_seqlen=batch_size,
        dp_meta=dp_meta,
        is_chunk=True,
        is_first_chunk=False,
        is_last_chunk=False,
    )
    extra_inputs = ARSpecExtraInputs(
        next_token_ids=torch.zeros(batch_size, dtype=torch.long),
        last_token_indices=torch.zeros(batch_size, dtype=torch.long),
        num_rejected_tokens=torch.zeros(batch_size, dtype=torch.long),
        output_token_ids=torch.zeros((batch_size, 1), dtype=torch.long),
    )
    return inputs, extra_inputs


class _DummyDraftModel:

    class Meta:
        padding_batch_size = None

    def __init__(self):
        self.meta = self.Meta()
        self.update_inputs_calls = 0
        self.update_inputs_dp_is_decoding = []

    def get_meta(self):
        return self.meta

    def update_inputs(self, inputs):
        self.update_inputs_calls += 1
        if inputs.dp_meta is not None:
            self.update_inputs_dp_is_decoding.append(inputs.dp_meta.dp_is_decoding)
        return inputs


class _DummyProposer:

    proposal_method = ProposalMethod.AUTOREGRESSIVE

    def __init__(self):
        self.get_outputs_calls = 0
        self.update_inputs_decoding_calls = 0
        self.model = _DummyDraftModel()

    async def get_outputs(self, outputs, inputs, extra_inputs=None, guided_processors=None):
        batch_size = inputs.seq_length.size(0)
        draft_token_ids = inputs.input_ids.new_full((batch_size, 1), self.get_outputs_calls)
        self.get_outputs_calls += 1
        return draft_token_ids, [{'call': self.get_outputs_calls}], inputs.target_hidden_states

    def update_inputs_decoding(self, inputs, extra_inputs, draft_token_ids, target_hidden_states, model_metas):
        self.update_inputs_decoding_calls += 1
        batch_size = inputs.seq_length.size(0)
        return inputs.clone(
            input_ids=draft_token_ids,
            seq_length=inputs.seq_length.new_ones(batch_size),
            history_lengths=inputs.history_lengths + inputs.seq_length,
            is_decoding=True,
            max_q_seqlen=1,
            max_kv_seqlen=inputs.max_kv_seqlen + 1,
            sum_kv_seqlen=inputs.sum_kv_seqlen + batch_size,
            target_hidden_states=target_hidden_states,
            model_metas=model_metas,
        )


def test_guided_serial_bitmask_updates_inference_tensor():
    """Serial guided masking can update logits produced under inference
    mode."""

    class _Processor:

        def fork(self):
            return _Processor()

    class _GuidedManager:

        def __init__(self):
            self.accepted = []
            self.seen_is_contiguous = []
            self.seen_is_inference = []
            self.seen_inference_mode = []

        def allocate_batched_bitmap(self, batch_size):
            return torch.zeros(batch_size, 1, dtype=torch.int32)

        def fill_bitmap(self, processor, guided_bitmask, index):
            return None

        def apply_batched_bitmap(self, logits, guided_bitmask):
            self.seen_is_contiguous.append(logits.is_contiguous())
            self.seen_is_inference.append(logits.is_inference())
            self.seen_inference_mode.append(torch.is_inference_mode_enabled())
            logits[:, 0] = -123.0

        def is_terminated(self, processor):
            return False

        def accept_token(self, processor, token):
            self.accepted.append(token)

    manager = _GuidedManager()
    helper = GuidedSpecHelper(manager)
    batch_size = 2
    num_spec_tokens = 2
    num_expand = num_spec_tokens + 1
    vocab_size = 4
    with torch.inference_mode():
        scores_3d = torch.zeros(batch_size, num_expand, vocab_size)

    asyncio.run(
        helper.apply_serial_bitmask(
            scores_3d,
            processors={0: _Processor(), 1: _Processor()},
            draft_token_ids=torch.tensor([[10, 11], [20, 21]], dtype=torch.long),
            num_spec_tokens=num_spec_tokens,
        ))

    torch.testing.assert_close(scores_3d[:, :, 0], torch.full((batch_size, num_expand), -123.0))
    assert manager.seen_is_contiguous == [False, False, False]
    assert manager.seen_is_inference == [True, True, True]
    assert manager.seen_inference_mode == [True, True, True]
    assert manager.accepted == [10, 20, 11, 21]

def test_prepare_inputs_from_main_dp_chunk_uses_lookahead_without_changing_lengths():
    """Target and MTP finish the same prefix on every DP rank."""
    from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    agent = object.__new__(SpecModelAgent)
    agent.proposer = _DummyProposer()

    model_inputs = ModelInputs(
        input_ids=torch.tensor([[10, 11, 12, 13]], dtype=torch.long),
        seq_length=torch.tensor([4], dtype=torch.long),
        history_lengths=torch.tensor([0], dtype=torch.long),
        block_offsets=torch.zeros((1, 1), dtype=torch.long),
        is_decoding=False,
        num_ignored_history=torch.zeros(1, dtype=torch.long),
        max_q_seqlen=4,
        max_kv_seqlen=4,
        sum_kv_seqlen=4,
        dp_meta=DPMeta(dp_batches=[1, 32], dp_is_decoding=False),
        is_chunk=True,
        is_first_chunk=True,
        is_last_chunk=False,
        prefill_next_token_ids=torch.tensor([14]),
    )
    target_hidden_states = torch.arange(4 * 2, dtype=torch.float32).view(1, 4, 2)
    extra_inputs = ARSpecExtraInputs(
        next_token_ids=torch.tensor([0], dtype=torch.long),
        last_token_indices=torch.tensor([3], dtype=torch.long),
        target_hidden_states=target_hidden_states,
    )

    draft_inputs, draft_extra_inputs = agent._prepare_inputs_from_main(model_inputs, extra_inputs)

    torch.testing.assert_close(draft_inputs.input_ids, torch.tensor([[11, 12, 13, 14]], dtype=torch.long))
    torch.testing.assert_close(draft_inputs.seq_length, torch.tensor([4], dtype=torch.long))
    assert draft_inputs.max_q_seqlen == 4
    assert draft_inputs.max_kv_seqlen == 4
    assert draft_inputs.sum_kv_seqlen == 4
    torch.testing.assert_close(draft_extra_inputs.last_token_indices, torch.tensor([3], dtype=torch.long))
    assert draft_extra_inputs.last_token_indices.max().item() < draft_inputs.input_ids.size(1)
    torch.testing.assert_close(draft_inputs.target_hidden_states, target_hidden_states)
    assert draft_inputs.dp_meta is model_inputs.dp_meta
    assert agent.proposer.model.update_inputs_calls == 1


def test_shift_packed_prefill_inputs_without_host_sync(monkeypatch):
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    input_ids = torch.tensor([[10, 11, 12, 20, 30, 31]])
    seq_length = torch.tensor([3, 1, 2])
    next_token_ids = torch.tensor([13, 21, 32])
    with monkeypatch.context() as patch:
        patch.setattr(
            torch.Tensor,
            'tolist',
            lambda self: pytest.fail('unexpected Tensor.tolist'),
        )
        shifted = SpecModelAgent._shift_packed_prefill_inputs(
            input_ids,
            seq_length,
            next_token_ids,
        )

    torch.testing.assert_close(
        shifted,
        torch.tensor([[11, 12, 13, 21, 31, 32]]),
    )


def test_shift_packed_prefill_embeddings_with_replacement_indices():
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    input_embeds = torch.tensor([[[10., 100.], [11., 110.], [12., 120.],
                                  [20., 200.], [21., 210.]]])
    seq_length = torch.tensor([3, 2])
    next_token_embeds = torch.tensor([[13., 130.], [22., 220.]])
    replacement_indices = torch.tensor([1, 3])

    shifted = SpecModelAgent._shift_packed_prefill_inputs(
        input_embeds,
        seq_length,
        next_token_embeds,
        replacement_indices=replacement_indices,
    )

    torch.testing.assert_close(
        shifted,
        torch.tensor([[[11., 110.], [13., 130.], [12., 120.],
                       [22., 220.], [21., 210.]]]),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_shift_packed_prefill_inputs_cuda_graph_replays():
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    input_ids = torch.tensor(
        [[10, 11, 12, 20, 21]],
        device='cuda',
    )
    seq_length = torch.tensor([3, 2], device='cuda')
    next_token_ids = torch.tensor([13, 22], device='cuda')
    replacement_indices = torch.tensor([1, 3], device='cuda')
    SpecModelAgent._shift_packed_prefill_inputs(
        input_ids,
        seq_length,
        next_token_ids,
        replacement_indices=replacement_indices,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        shifted = SpecModelAgent._shift_packed_prefill_inputs(
            input_ids,
            seq_length,
            next_token_ids,
            replacement_indices=replacement_indices,
        )

    input_ids.copy_(torch.tensor([[30, 31, 32, 40, 41]], device='cuda'))
    next_token_ids.copy_(torch.tensor([33, 42], device='cuda'))
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(
        shifted,
        torch.tensor([[31, 33, 32, 42, 41]], device='cuda'),
    )


def test_prepare_inputs_from_main_last_chunk_keeps_long_context_kv_metadata():
    """Last chunks keep aggregate KV metadata aligned after input rewriting."""
    from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    agent = object.__new__(SpecModelAgent)
    agent.proposer = _DummyProposer()

    long_kv_seqlen = 94218
    model_inputs = ModelInputs(
        input_ids=torch.tensor([[20, 21, 22]], dtype=torch.long),
        seq_length=torch.tensor([3], dtype=torch.long),
        history_lengths=torch.tensor([long_kv_seqlen - 3], dtype=torch.long),
        block_offsets=torch.zeros((1, 1), dtype=torch.long),
        is_decoding=False,
        num_ignored_history=torch.zeros(1, dtype=torch.long),
        max_q_seqlen=3,
        max_kv_seqlen=long_kv_seqlen,
        sum_kv_seqlen=long_kv_seqlen,
        dp_meta=DPMeta(dp_batches=[1, 32], dp_is_decoding=False),
        is_chunk=True,
        is_first_chunk=False,
        is_last_chunk=True,
    )
    target_hidden_states = torch.arange(3 * 2, dtype=torch.float32).view(1, 3, 2)
    extra_inputs = ARSpecExtraInputs(
        next_token_ids=torch.tensor([23], dtype=torch.long),
        last_token_indices=torch.tensor([2], dtype=torch.long),
        target_hidden_states=target_hidden_states,
    )

    draft_inputs, draft_extra_inputs = agent._prepare_inputs_from_main(model_inputs, extra_inputs)

    torch.testing.assert_close(draft_inputs.input_ids, torch.tensor([[21, 22, 23]], dtype=torch.long))
    torch.testing.assert_close(draft_inputs.seq_length, torch.tensor([3], dtype=torch.long))
    assert draft_inputs.max_q_seqlen == 3
    assert draft_inputs.max_kv_seqlen == long_kv_seqlen
    assert draft_inputs.sum_kv_seqlen == long_kv_seqlen
    torch.testing.assert_close(draft_inputs.history_lengths, torch.tensor([long_kv_seqlen - 3], dtype=torch.long))
    torch.testing.assert_close(draft_inputs.seq_length + draft_inputs.history_lengths,
                               torch.tensor([long_kv_seqlen], dtype=torch.long))
    assert draft_inputs.sum_kv_seqlen == int((draft_inputs.seq_length + draft_inputs.history_lengths).sum())
    assert draft_inputs.max_kv_seqlen == int((draft_inputs.seq_length + draft_inputs.history_lengths).max())
    torch.testing.assert_close(draft_extra_inputs.last_token_indices, torch.tensor([2], dtype=torch.long))
    assert draft_extra_inputs.last_token_indices.max().item() < draft_inputs.input_ids.size(1)
    torch.testing.assert_close(draft_inputs.target_hidden_states,
                               target_hidden_states)
    assert draft_inputs.dp_meta is model_inputs.dp_meta
    assert agent.proposer.model.update_inputs_calls == 1


def test_spec_model_agent_method_when_enabled():
    """Enabled SpecModelAgent should expose the configured spec method."""
    from lmdeploy.pytorch.config import DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.distributed import DistContext
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    specdecode_config = SpecDecodeConfig(model='draft-model', method='mtp', num_speculative_tokens=3)
    agent = object.__new__(SpecModelAgent)
    BaseSpecModelAgent.__init__(
        agent,
        specdecode_config=specdecode_config,
        backend_config=None,
        inputs_strategy=None,
        agent_strategy=None,
        misc_config=None,
        dist_ctx=DistContext.build(dist_config=DistConfig()),
        device='cpu',
    )

    assert agent.is_enabled()
    assert agent.method == specdecode_config.method


@pytest.mark.parametrize('backend', ['auto', 'nccl'])
def test_qwen35_mtp_reuses_main_dist_context(monkeypatch, backend):
    """Qwen3.5 MTP mirrors the target topology, so it should share groups."""
    from lmdeploy.pytorch.config import DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.distributed import DistContext
    from lmdeploy.pytorch.spec_decode import base as base_mod

    dist_config = DistConfig(dp=2, ep=2, communication_backend=backend)
    dist_ctx = DistContext(rank=1, dp_rank=1, dist_config=dist_config, ep_gpu_group=object())
    specdecode_config = SpecDecodeConfig(model='draft-model',
                                         method='qwen3_5_mtp',
                                         dist_config=DistConfig(dp=2, ep=2),
                                         num_speculative_tokens=3)

    def fail_build(*args, **kwargs):
        raise AssertionError('qwen3_5_mtp should not build a separate draft DistContext')

    monkeypatch.setattr(base_mod.DistContext, 'build', staticmethod(fail_build))

    assert base_mod._build_draft_dist_ctx(dist_ctx, specdecode_config) is dist_ctx
    assert specdecode_config.dist_config.communication_backend == backend


@pytest.mark.parametrize('backend', ['auto', 'nccl'])
def test_non_qwen35_mtp_builds_draft_dist_context(monkeypatch, backend):
    """Other speculative methods keep their separate draft distribution
    path."""
    from lmdeploy.pytorch.config import DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.distributed import DistContext
    from lmdeploy.pytorch.spec_decode import base as base_mod

    main_dist_config = DistConfig(dp=2, ep=2, communication_backend=backend)
    draft_dist_config = DistConfig()
    dist_ctx = DistContext(rank=1, dp_rank=1, dist_config=main_dist_config)
    specdecode_config = SpecDecodeConfig(model='draft-model',
                                         method='mtp',
                                         dist_config=draft_dist_config,
                                         num_speculative_tokens=3)
    draft_dist_ctx = DistContext(rank=1, dist_config=draft_dist_config)
    build_calls = []

    def fake_build(*, rank, dist_config):
        build_calls.append((rank, dist_config))
        return draft_dist_ctx

    monkeypatch.setattr(base_mod.DistContext, 'build', staticmethod(fake_build))

    assert base_mod._build_draft_dist_ctx(dist_ctx, specdecode_config) is draft_dist_ctx
    assert build_calls == [(dist_ctx.rank, draft_dist_config)]
    assert draft_dist_config.communication_backend == backend


@pytest.mark.parametrize('pd_prefill', [False, True])
def test_only_nonfinal_local_chunks_skip_draft_generation(pd_prefill, monkeypatch):
    """DP=1 non-last chunks should keep the local shortcut."""
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    inputs, extra_inputs = _make_non_last_chunk_inputs()

    agent = object.__new__(SpecModelAgent)
    agent.cache_config = SimpleNamespace(role=EngineRole.Hybrid)
    if pd_prefill:
        agent.cache_config.role = EngineRole.Prefill
        inputs.dp_meta = DPMeta(dp_batches=[2, 2])
        inputs.is_last_chunk = True
    monkeypatch.setattr(DPMeta, 'build', staticmethod(lambda *args: DPMeta(dp_batches=[2, 2])))
    agent.num_spec_tokens = 3
    agent.rank = 0
    agent.proposer = _DummyProposer()
    agent.guided_helper = GuidedSpecHelper()
    forward_calls = 0

    def _forward_impl(_inputs):
        nonlocal forward_calls
        forward_calls += 1
        return {'call': forward_calls}

    agent._forward_impl = _forward_impl

    output = asyncio.run(agent._async_autoregressive_model_forward(inputs, extra_inputs, sampling_inputs=None))

    expected = (torch.tensor([[0, 1, 2], [0, 1, 2]]) if pd_prefill else
                torch.zeros((2, 3), dtype=torch.long))
    torch.testing.assert_close(output.output_draft_token_ids, expected)
    assert forward_calls == (3 if pd_prefill else 1)
    assert agent.proposer.get_outputs_calls == (3 if pd_prefill else 0)
    assert agent.proposer.update_inputs_decoding_calls == int(pd_prefill)


def test_async_model_forward_dp_non_last_chunk_pads_block_offsets(monkeypatch):
    """DP non-last chunks should pad block offsets for draft decodes."""
    import lmdeploy.pytorch.spec_decode.spec_agent as spec_agent_mod
    from lmdeploy.pytorch.model_inputs import DPMeta
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    monkeypatch.setattr(spec_agent_mod.DPMeta, 'build', staticmethod(lambda seqlen, num_tokens: DPMeta()))
    inputs, extra_inputs = _make_non_last_chunk_inputs(dp_meta=DPMeta(dp_batches=[2, 2]))

    agent = object.__new__(SpecModelAgent)
    agent.num_spec_tokens = 3
    agent.rank = 0
    agent.proposer = _DummyProposer()
    agent.guided_helper = GuidedSpecHelper()
    agent.cache_config = SimpleNamespace(kernel_block_size=1, num_reserved_gpu_blocks=1, role=EngineRole.Hybrid)
    forward_calls = 0
    forwarded_inputs = []

    def _forward_impl(_inputs):
        nonlocal forward_calls
        forward_calls += 1
        forwarded_inputs.append(_inputs)
        return {'call': forward_calls}

    agent._forward_impl = _forward_impl

    output = asyncio.run(agent._async_autoregressive_model_forward(inputs, extra_inputs, sampling_inputs=None))

    expected = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long)
    torch.testing.assert_close(output.output_draft_token_ids, expected)
    assert forward_calls == agent.num_spec_tokens
    assert agent.proposer.get_outputs_calls == agent.num_spec_tokens
    assert agent.proposer.update_inputs_decoding_calls == 1
    assert agent.proposer.model.update_inputs_calls == agent.num_spec_tokens - 1
    assert forwarded_inputs[0] is inputs
    assert [inp.block_offsets.size(1) for inp in forwarded_inputs] == [1, 2, 2]
    torch.testing.assert_close(forwarded_inputs[1].block_offsets[:, 1], torch.zeros(2, dtype=torch.long))
    torch.testing.assert_close(forwarded_inputs[2].block_offsets[:, 1], torch.zeros(2, dtype=torch.long))
    assert all(not inp.is_dummy for inp in forwarded_inputs)
    assert all(inp.is_decoding for inp in forwarded_inputs[1:])


@pytest.mark.parametrize('num_spec_tokens', [1, 3, 5])
@pytest.mark.parametrize('local_decode,global_decode,is_chunk,is_dummy', [
    pytest.param(True, False, False, False, id='mixed-decode-rank'),
    pytest.param(False, False, False, False, id='prefill-rank'),
    pytest.param(True, True, False, False, id='all-decode'),
    pytest.param(False, False, True, False, id='nonfinal-chunk'),
    pytest.param(False, False, False, True, id='dummy-rank'),
])
def test_async_model_forward_transitions_dp_global_phase_in_draft_loop(
        monkeypatch, num_spec_tokens, local_decode, global_decode, is_chunk, is_dummy):
    """Only the first draft inherits the target phase, without mutating it."""
    import lmdeploy.pytorch.spec_decode.spec_agent as spec_agent_mod

    def build_meta(seqlen, batches):
        return DPMeta(dp_batches=list(batches))

    monkeypatch.setattr(spec_agent_mod.DPMeta, 'build', staticmethod(build_meta))
    target_meta = DPMeta(dp_batches=[2, 3], dp_is_decoding=global_decode)
    inputs, extra_inputs = _make_non_last_chunk_inputs(dp_meta=target_meta)
    inputs.is_chunk = is_chunk
    inputs.is_dummy = is_dummy
    inputs.is_decoding = local_decode
    agent = object.__new__(SpecModelAgent)
    agent.cache_config = SimpleNamespace(role=EngineRole.Hybrid)
    agent.num_spec_tokens = num_spec_tokens
    agent.rank = 0
    agent.proposer = _DummyProposer()
    agent.guided_helper = GuidedSpecHelper()
    forwarded = []

    def forward(inputs):
        forwarded.append((inputs.is_decoding, inputs.global_is_decoding(), inputs.dp_meta))
        return {}

    agent._forward_impl = forward
    asyncio.run(agent._async_autoregressive_model_forward(inputs, extra_inputs, sampling_inputs=None))

    assert [(local, glob) for local, glob, _ in forwarded] == [
        (local_decode, global_decode), *[(True, True)] * (num_spec_tokens - 1)]
    assert inputs.dp_meta is target_meta
    assert target_meta.dp_is_decoding is global_decode
    assert target_meta.dp_batches == [2, 3]
    for _, _, meta in forwarded[1:]:
        assert meta is not target_meta
        assert meta.dp_batches == target_meta.dp_batches
    assert agent.proposer.model.update_inputs_dp_is_decoding == [True] * (num_spec_tokens - 1)
    if num_spec_tokens > 1:
        assert agent.proposer.model.get_meta().padding_batch_size == 3


def test_spec_model_agent_warmup_adds_dp_meta_for_draft_capture(monkeypatch):
    """Draft warmup must mark decode graph captures as DP-global decode."""
    import lmdeploy.pytorch.spec_decode.spec_agent as spec_agent_mod
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup
    from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    class DummyInputsStrategy:

        def make_dummy(self,
                       batch_size: int,
                       is_decoding: bool,
                       device: str = 'cpu',
                       vocab_size: int = 1,
                       max_q_seqlen: int = 1,
                       target_hidden_size: int = None,
                       target_dtype: torch.dtype = torch.float32,
                       meta=None):
            input_ids = torch.zeros((1, batch_size * max_q_seqlen), dtype=torch.long)
            seq_length = torch.full((batch_size, ), max_q_seqlen, dtype=torch.long)
            inputs = ModelInputs(input_ids=input_ids,
                                 seq_length=seq_length,
                                 history_lengths=torch.zeros(batch_size, dtype=torch.long),
                                 block_offsets=torch.zeros((batch_size, 1), dtype=torch.long),
                                 is_decoding=is_decoding,
                                 num_ignored_history=torch.zeros(batch_size, dtype=torch.long),
                                 max_q_seqlen=max_q_seqlen,
                                 max_kv_seqlen=max_q_seqlen,
                                 sum_kv_seqlen=batch_size * max_q_seqlen)
            if target_hidden_size is not None:
                inputs.target_hidden_states = torch.zeros((1, batch_size * max_q_seqlen, target_hidden_size),
                                                          dtype=target_dtype)
            return inputs

    class DummyDraftModel:

        def get_capture_batch_sizes(self):
            return [2]

    class DummyProposer:

        def __init__(self):
            self.model = DummyDraftModel()

        def get_target_hidden_size(self, target_model_config):
            return 4

    build_calls = []

    def fake_dp_meta_build(seqlen, num_tokens):
        build_calls.append((seqlen, list(num_tokens)))
        return DPMeta(tp_sizes=[seqlen], moe_tp_sizes=[seqlen])

    monkeypatch.setattr(spec_agent_mod.DPMeta, 'build', staticmethod(fake_dp_meta_build))

    dist_config = DistConfig(dp=2, ep=2)
    cpu_group = object()
    draft_dist_ctx = DistContext(rank=0,
                                 dp_rank=0,
                                 dist_config=dist_config,
                                 cpu_group=cpu_group,
                                 attn_tp_group=DistGroup(rank=0),
                                 mlp_tp_group=DistGroup(rank=0),
                                 moe_tp_group=DistGroup(rank=0),
                                 tp_group=DistGroup(rank=0))
    barrier_calls = []
    sync_calls = []
    monkeypatch.setattr(spec_agent_mod.dist, 'barrier', lambda group=None: barrier_calls.append(group))
    monkeypatch.setattr(spec_agent_mod.torch.cuda, 'synchronize', lambda: sync_calls.append(True))

    agent = object.__new__(SpecModelAgent)
    agent.draft_dist_ctx = draft_dist_ctx
    agent.inputs_strategy = DummyInputsStrategy()
    agent.proposer = DummyProposer()
    agent.model_config = SimpleNamespace(vocab_size=11, dtype=torch.float32, hidden_size=8)
    agent.num_spec_tokens = 3
    agent.make_dummy_meta = None

    forwarded = []

    def forward_impl(inputs):
        forwarded.append({
            'num_tokens': inputs.input_ids.numel(),
            'batch_size': inputs.seq_length.numel(),
            'is_decoding': inputs.is_decoding,
            'dp_batches': inputs.dp_meta.dp_batches,
            'dp_is_decoding': inputs.dp_meta.dp_is_decoding,
            'global_is_decoding': inputs.global_is_decoding(),
        })

    agent._forward_impl = forward_impl

    agent.packed_verification = None
    agent.warmup(max_batches=4, target_model_config=SimpleNamespace())

    assert barrier_calls == [cpu_group]
    assert len(sync_calls) == 3
    assert build_calls == [(4, [4, 4]), (8, [8, 8]), (2, [2, 2])]
    assert forwarded == [
        {
            'num_tokens': 4,
            'batch_size': 4,
            'is_decoding': False,
            'dp_batches': [4, 4],
            'dp_is_decoding': False,
            'global_is_decoding': False,
        },
        {
            'num_tokens': 8,
            'batch_size': 2,
            'is_decoding': True,
            'dp_batches': [2, 2],
            'dp_is_decoding': True,
            'global_is_decoding': True,
        },
        {
            'num_tokens': 2,
            'batch_size': 2,
            'is_decoding': True,
            'dp_batches': [2, 2],
            'dp_is_decoding': True,
            'global_is_decoding': True,
        },
    ]


@pytest.mark.parametrize('role', [EngineRole.Prefill, EngineRole.Decode, EngineRole.Hybrid])
@pytest.mark.parametrize('adaptive', [False, True])
def test_dflash2_pd_only_verifiers_reserve_dense_scratch(monkeypatch, role, adaptive):
    from lmdeploy.pytorch.config import CacheConfig, DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.spec_decode import spec_agent

    dist = DistConfig()
    cache = CacheConfig(2, 64, 0, 8, role=role)
    spec = SpecDecodeConfig('draft', 'dflash', cache_config=cache, num_speculative_tokens=7,
                            model_config=SimpleNamespace(vocab_size=16), dist_config=dist,
                            enable_adaptive_verification=adaptive)
    proposer = Mock()
    monkeypatch.setattr(spec_agent, 'build_specdecode_proposer', lambda *a, **kw: proposer)
    monkeypatch.setattr(spec_agent, 'RejectionSampler', Mock())
    monkeypatch.setattr('lmdeploy.pytorch.distributed.get_tp_world_rank', lambda _: (1, 0))
    agent = SpecModelAgent(spec, Mock(eager_mode=True), Mock(), Mock(), Mock(),
                           SimpleNamespace(rank=0, dist_config=dist), device='cpu')
    agent.draft_context = nullcontext
    agent.build_model(empty_init=False)
    assert (agent.packed_verification is not None) == (adaptive and role != EngineRole.Prefill)
    assert agent.specdecode_config.enable_adaptive_verification == adaptive
    if role == EngineRole.Prefill:
        assert agent._draft_probs_scratch is None
    else:
        assert agent._draft_probs_scratch.shape == (2, 7, 16)


def test_dflash_diffusion_warmup_materializes_context_and_captures_only_block_queries(monkeypatch):
    """DFlash warmup must not capture its dead prefill or q_len=1 graphs."""

    class DummyInputsStrategy:

        def __init__(self):
            self.calls = []

        def make_dummy(self,
                       batch_size,
                       is_decoding,
                       device='cpu',
                       vocab_size=1,
                       max_q_seqlen=1,
                       target_hidden_size=None,
                       target_dtype=torch.float32,
                       meta=None):
            self.calls.append((batch_size, is_decoding, max_q_seqlen, target_hidden_size))
            num_tokens = batch_size * max_q_seqlen
            return ModelInputs(
                input_ids=torch.zeros((1, num_tokens), dtype=torch.long),
                seq_length=torch.full((batch_size, ), max_q_seqlen, dtype=torch.long),
                history_lengths=torch.zeros(batch_size, dtype=torch.long),
                block_offsets=torch.zeros((batch_size, 1), dtype=torch.long),
                is_decoding=is_decoding,
                num_ignored_history=torch.zeros(batch_size, dtype=torch.long),
                max_q_seqlen=max_q_seqlen,
                max_kv_seqlen=max_q_seqlen,
                sum_kv_seqlen=num_tokens,
                target_hidden_states=torch.zeros((1, num_tokens, target_hidden_size), dtype=target_dtype),
                target_position_ids=torch.zeros((1, num_tokens), dtype=torch.long),
            )

    class DummyGraphModel:

        def get_capture_batch_sizes(self):
            return [2, 4]

    proposer = _make_dflash_proposer()
    proposer.model = DummyGraphModel()
    materialized = []
    monkeypatch.setattr(proposer, '_materialize_context',
                        lambda inputs, hidden, cache: materialized.append(
                            (inputs.is_decoding, inputs.seq_length.numel(), inputs.max_q_seqlen,
                             tuple(hidden.shape), cache)))

    inputs_strategy = DummyInputsStrategy()
    forward_graph_keys = []
    sync_calls = []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: sync_calls.append(True))

    agent = object.__new__(SpecModelAgent)
    agent.draft_dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(dp=1))
    agent.draft_context = lambda: nullcontext()
    agent.inputs_strategy = inputs_strategy
    agent.proposer = proposer
    agent.cache_engine = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=8, max_prefill_token_num=10))
    agent.model_config = SimpleNamespace(vocab_size=11, dtype=torch.float32, hidden_size=4)
    agent.num_spec_tokens = 3
    agent.make_dummy_meta = None
    dp_meta_calls = []
    build_dp_meta = agent._build_warmup_dp_meta

    def record_build_dp_meta(inputs):
        dp_meta_calls.append((inputs.seq_length.numel(), inputs.max_q_seqlen))
        build_dp_meta(inputs)

    agent._build_warmup_dp_meta = record_build_dp_meta
    agent._forward_impl = lambda inputs: forward_graph_keys.append(
        (inputs.seq_length.numel(), inputs.max_q_seqlen, inputs.dp_meta)) or {}

    agent.packed_verification = None
    agent.warmup(max_batches=4, target_model_config=SimpleNamespace(hidden_size=4))

    assert inputs_strategy.calls == [(1, False, 8, 8), (4, True, 4, 8), (2, True, 4, 8)]
    assert [(is_decoding, batches, q_len, shape) for is_decoding, batches, q_len, shape, _ in materialized] == [
        (False, 1, 8, (8, 8)),
        (False, 4, 4, (16, 8)),
        (False, 2, 4, (8, 8)),
    ]
    assert all(cache is agent.cache_engine for *_, cache in materialized)
    assert dp_meta_calls == [(1, 8), (4, 4), (2, 4)]
    assert forward_graph_keys == [(4, 4, None), (2, 4, None)]
    assert len(sync_calls) == 3
    assert 'synchronize' not in inspect.getsource(DFlash.prepare_warmup_forward)


def test_proposal_warmup_plan_is_immutable_and_shape_only():
    case = ProposalWarmupCase(batch_size=4, is_decoding=True, max_q_seqlen=16, target_hidden_size=1024)
    plan = ProposalWarmupPlan(cases=(case, ))

    assert tuple(ProposalWarmupCase.__dataclass_fields__) == (
        'batch_size', 'is_decoding', 'max_q_seqlen', 'target_hidden_size')
    assert tuple(ProposalWarmupPlan.__dataclass_fields__) == ('cases', )
    with pytest.raises(FrozenInstanceError):
        case.batch_size = 2
    with pytest.raises(FrozenInstanceError):
        plan.cases = ()


def _make_dflash_proposer():
    return DFlash(
        SimpleNamespace(
            enable_adaptive_verification=False, mask_token_id=99,
            target_layer_ids=(1, 5),
            num_speculative_tokens=3,
            model_config=None,
        ),
        device='cpu',
    )


@pytest.mark.parametrize('method', ['dflash', 'dspark'])
def test_block_draft_rejects_guided_before_scheduling(method):
    from unittest.mock import Mock

    from lmdeploy.messages import ResponseType
    from lmdeploy.pytorch.engine.engine import Engine

    engine = SimpleNamespace(specdecode_config=SimpleNamespace(method=method), scheduler=Mock(),
                             _is_dflash2=lambda: False,
                             _response=Mock(), _add_message=Mock())
    requests = [SimpleNamespace(resp=i, data=dict(session_id=i, sampling_param=SimpleNamespace(response_format=fmt)))
                for i, fmt in enumerate([None, {'type': 'json_schema'}, {'type': 'text'}])]
    Engine._on_add_message(engine, requests)
    engine._add_message.assert_called_once_with([requests[0], requests[2]])
    assert engine._response.call_args.args == (1, ResponseType.NOT_SUPPORTED)


def test_dflash_proposer_hook_materializes_non_last_chunk_without_drafting(monkeypatch):
    inputs, extra_inputs = _make_non_last_chunk_inputs()
    extra_inputs.target_inputs_embeds = torch.randn(1, 2, 4)

    agent = object.__new__(SpecModelAgent)
    agent.packed_verification = None
    agent.num_spec_tokens = 3
    agent.rank = 0
    agent.guided_helper = GuidedSpecHelper()
    agent.proposer = _make_dflash_proposer()
    agent.proposer.guided_helper = agent.guided_helper
    agent.cache_engine = object()
    agent.draft_context = lambda: nullcontext()
    captured = {
        'materialize_context_calls': 0,
        'propose_block_calls': 0,
    }

    def materialize_context(model_inputs, extra_inputs, cache_engine):
        captured['materialize_context_calls'] += 1
        assert cache_engine is agent.cache_engine

    async def propose_block(model_inputs, extra_inputs, cache_engine, guided_processors=None):
        captured['propose_block_calls'] += 1
        return model_inputs.input_ids.new_full((model_inputs.seq_length.size(0), 3), 9)

    monkeypatch.setattr(agent.proposer, 'materialize_context', materialize_context)
    monkeypatch.setattr(agent.proposer, 'propose_block', propose_block)

    output = asyncio.run(agent.async_model_forward(inputs, extra_inputs, sampling_inputs=None))

    torch.testing.assert_close(output.output_draft_token_ids, torch.zeros((2, 3), dtype=torch.long))
    assert captured['materialize_context_calls'] == 1
    assert captured['propose_block_calls'] == 0
    assert output.next_token_ids is extra_inputs.next_token_ids
    assert output.target_inputs_embeds is None


def test_dflash_proposer_api_uses_explicit_context_not_spec_agent():
    proposer = _make_dflash_proposer()

    assert proposer.proposal_method == ProposalMethod.DIFFUSION
    assert not hasattr(proposer, 'input_mode')
    assert not hasattr(proposer, 'proposal_mode')
    assert tuple(ProposalContext.__dataclass_fields__) == ('cache_engine', )


def test_dflash_proposer_requires_explicit_proposal_context():
    proposer = _make_dflash_proposer()

    with pytest.raises(RuntimeError, match='requires ProposalContext'):
        asyncio.run(proposer.propose(None, None, None))


def _model_inputs(input_ids,
                  *,
                  is_decoding=False,
                  is_chunk=False,
                  is_first_chunk=False,
                  is_last_chunk=False,
                  dp_meta=None):
    input_ids = torch.tensor([input_ids])
    seq_length = torch.tensor([input_ids.size(1)])
    history_lengths = torch.tensor([0])
    max_q_seqlen = input_ids.size(1)
    return ModelInputs(
        input_ids=input_ids,
        seq_length=seq_length,
        history_lengths=history_lengths,
        block_offsets=torch.zeros(1, 1, dtype=torch.int32),
        is_decoding=is_decoding,
        num_ignored_history=torch.zeros(1, dtype=torch.long),
        max_q_seqlen=max_q_seqlen,
        max_kv_seqlen=max_q_seqlen,
        sum_kv_seqlen=max_q_seqlen,
        is_chunk=is_chunk,
        is_first_chunk=is_first_chunk,
        is_last_chunk=is_last_chunk,
        dp_meta=dp_meta,
    )


def _extra(hidden_values):
    hidden_states = torch.tensor([hidden_values], dtype=torch.float32)
    return ARSpecExtraInputs(
        target_hidden_states=hidden_states,
        next_token_ids=torch.tensor([99]),
        last_token_indices=torch.tensor([hidden_states.size(1) - 1]),
    )


@pytest.mark.parametrize('interleaved_decode', [False, True])
def test_chunked_mtp_inputs_match_full_prefill_with_interleaved_requests(interleaved_decode):
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.proposer = _DummyProposer()
    agent.proposer.embed_input_ids = lambda ids: ids.float()[..., None].expand(-1, 2)
    full = _model_inputs([10, 11, 12, 13, 14, 15])
    full.mrope_pos_ids = torch.arange(18).reshape(3, 6)
    extra = _extra([[i, i + 10] for i in range(6)])
    extra.target_position_ids = torch.arange(6)[None]
    extra.target_inputs_embeds = agent.proposer.embed_input_ids(full.input_ids[0])[None]
    expected, _ = agent._prepare_inputs_from_main(full, extra)

    chunks = []
    for start, end in ((0, 1), (1, 4), (4, 6)):
        chunk = _model_inputs(full.input_ids[0, start:end].tolist(), is_chunk=True,
                              is_first_chunk=start == 0, is_last_chunk=end == 6)
        chunk.history_lengths.fill_(start)
        chunk.max_kv_seqlen = chunk.sum_kv_seqlen = end
        chunk.mrope_pos_ids = full.mrope_pos_ids[:, start:end]
        if end < 6:
            chunk.prefill_next_token_ids = full.input_ids[0, end:end + 1]
        chunk_extra = extra.clone(
            target_hidden_states=extra.target_hidden_states[:, start:end],
            target_position_ids=extra.target_position_ids[:, start:end],
            target_inputs_embeds=extra.target_inputs_embeds[:, start:end],
            last_token_indices=torch.tensor([end - start - 1]),
        )
        draft, _ = agent._prepare_inputs_from_main(chunk, chunk_extra)
        assert draft.seq_length.item() == end - start
        assert draft.history_lengths.item() == start
        assert draft.max_kv_seqlen == draft.sum_kv_seqlen == end
        chunks.append(draft)
        # Interleaved prefill/decode, including DP-local decode during global
        # prefill, cannot affect another request's next chunk.
        other = _model_inputs([90, 91, 92], is_decoding=interleaved_decode,
                              dp_meta=DPMeta(dp_batches=[1, 1], dp_is_decoding=False))
        agent._prepare_inputs_from_main(other, _extra([[9, 90], [8, 80], [7, 70]]))

    for field in ('input_ids', 'target_hidden_states', 'target_position_ids',
                  'target_inputs_embeds', 'mrope_pos_ids'):
        torch.testing.assert_close(torch.cat([getattr(chunk, field) for chunk in chunks], dim=1),
                                   getattr(expected, field))


class _CausalPrefillReference(torch.nn.Module):
    """Small CPU attention with persistent KV, independent of chunk
    planning."""

    def __init__(self):
        super().__init__()
        weights = torch.sin(torch.arange(128 * 4, dtype=torch.float64).reshape(128, 4) / 7)
        self.embeddings = torch.nn.Embedding.from_pretrained(weights)
        self.kv = weights.new_empty(1, 0, 4)

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, inputs_embeds, **kwargs):
        history = self.kv.size(1)
        self.kv = torch.cat((self.kv, inputs_embeds), dim=1)
        mask = torch.arange(self.kv.size(1))[None] <= history + torch.arange(inputs_embeds.size(1))[:, None]
        return torch.nn.functional.scaled_dot_product_attention(inputs_embeds, self.kv, self.kv, attn_mask=mask)


@pytest.mark.parametrize('store_enabled', [False, True])
@pytest.mark.parametrize(('spans', 'history'), [
    ([(4, 8)], 0),
    ([(4, 8)], 4),
    ([(4, 8)], 8),
    ([(4, 6), (6, 8)], 0),
    ([(3, 5), (6, 8)], 0),
])
def test_multimodal_mtp_chunks_match_full_prefill_kv_and_outputs(store_enabled, spans, history):
    from lmdeploy.messages import KVTransferConfig
    from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, LongContextChunker
    from lmdeploy.pytorch.messages import SequenceMeta
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5Model
    from lmdeploy.pytorch.multimodal.data_type import MultiModalData
    from lmdeploy.pytorch.paging.scheduler import Scheduler
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    class Visual(torch.nn.Module):
        spatial_merge_size = 1
        encoded_tokens = 0

        def forward(self, pixel_values, **kwargs):
            self.encoded_tokens += pixel_values.size(0)
            return pixel_values

    # Exercise Qwen3.5's actual visual-embedding merge with an identity vision
    # encoder and small CPU attention references for the target and draft.
    target = Qwen3_5Model.__new__(Qwen3_5Model)
    torch.nn.Module.__init__(target)
    target.language_model = _CausalPrefillReference()
    target.visual = Visual()
    draft_model = _CausalPrefillReference()
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.proposer = SimpleNamespace(embed_input_ids=target.get_input_embeddings())
    multimodals = {'image': [MultiModalData(
        torch.arange((end - start) * 4, dtype=torch.float64).reshape(-1, 4) / 17 + start,
        start, end) for start, end in spans]}

    def prepare_draft(inputs, images):
        start = inputs.history_lengths.item()
        positions = torch.arange(start, start + inputs.input_ids.numel())[None]
        mask = torch.zeros_like(inputs.input_ids, dtype=torch.bool)
        for image in images:
            mask[:, image.start - start:image.end - start] = True
        hidden, embeddings, _ = target(
            input_ids=inputs.input_ids, position_ids=positions, past_key_values=[],
            attn_metadata=None, state_ids=None, return_input_embeds=True,
            pixel_values=torch.cat([image.data for image in images]) if images else None,
            vis_cu_seqlens=None, vis_pos_emb=(torch.empty(0), torch.empty(0)),
            multimodal_mask=mask, grid_thw=torch.tensor([[1, 1, image.end - image.start] for image in images]))
        extra = ARSpecExtraInputs(target_hidden_states=hidden, target_inputs_embeds=embeddings,
                                  target_position_ids=positions, next_token_ids=torch.tensor([99]),
                                  last_token_indices=inputs.seq_length.cumsum(0) - 1)
        return agent._prepare_inputs_from_main(inputs, extra)[0]

    full_inputs = _model_inputs(list(range(10, 23)))
    full_draft = prepare_draft(full_inputs, multimodals['image'])
    full_outputs = draft_model(full_draft.target_hidden_states + full_draft.target_inputs_embeds)
    full_target_kv, full_draft_kv = target.language_model.kv, draft_model.kv
    # A cache hit resumes from an exact prefix without any hidden-state carry.
    target.language_model.kv = full_target_kv[:, :history].clone()
    draft_model.kv = full_draft_kv[:, :history].clone()
    target.visual.encoded_tokens = 0

    cache = CacheConfig(max_batches=1, block_size=4, num_cpu_blocks=0, num_gpu_blocks=16,
                        max_prefill_token_num=5, num_state_caches=4, mooncake_state_save_slots=1,
                        states_shapes=[((2,), torch.float32)] if store_enabled else [],
                        prefill_save_alignment=4,
                        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector',
                                                           kv_role='kv_producer') if store_enabled else None)
    scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=32), cache,
                          seq_meta=SequenceMeta(4, strategy=ARSpecSequenceStrategy()))
    seq = scheduler.add_session(0).add_sequence(full_inputs.input_ids[0], multimodals=multimodals)
    seq.set_step(history)
    seq.prefix_cache.match_start_step = 0
    assert scheduler.schedule(is_prefill=True).running == [seq]
    scheduler.activate_seqs([seq])
    chunker = LongContextChunker(5)
    chunker.set_seq(seq)
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(is_ssm=store_enabled, use_mrope=False)
    maker.scheduler = scheduler
    maker.executor = SimpleNamespace(device_type='cuda')
    maker.adapter_manager = SimpleNamespace(num_adapters=lambda: 1)
    maker.kernel_blocks_per_kv = 1
    outputs = []
    while seq.num_token_ids:
        start = seq.num_history_ids
        size, images = chunker.next_chunk_size()
        last = chunker.is_last_chunk()
        assert size > 0
        assert scheduler._prefill_scheduler._next_long_context_chunk_end(seq) == start + size
        assert scheduler.reserve_long_context_chunk(seq, size, is_last_chunk=last)
        inputs = maker.create_model_inputs_long_context(seq, size, images)
        inputs.is_first_chunk, inputs.is_last_chunk = start == history, last
        draft = prepare_draft(inputs, (images or {}).get('image', []))
        end = start + size
        assert draft.history_lengths.item() == start
        assert draft.seq_length.item() == size
        for field in ('input_ids', 'target_hidden_states', 'target_inputs_embeds', 'target_position_ids'):
            torch.testing.assert_close(getattr(draft, field), getattr(full_draft, field)[:, start:end])
        outputs.append(draft_model(draft.target_hidden_states + draft.target_inputs_embeds))
        torch.testing.assert_close(target.language_model.kv, full_target_kv[:, :end])
        torch.testing.assert_close(draft_model.kv, full_draft_kv[:, :end])
        chunker.update_step(inputs)
        seq.set_step(end)

    actual = torch.cat(outputs, dim=1)
    torch.testing.assert_close(actual, full_outputs[:, history:])
    logits = actual @ target.get_input_embeddings().weight.T
    expected_logits = full_outputs[:, history:] @ target.get_input_embeddings().weight.T
    torch.testing.assert_close(logits, expected_logits)
    assert torch.equal(logits.argmax(-1), expected_logits.argmax(-1))
    assert target.visual.encoded_tokens == sum(end - start for start, end in spans if start >= history)
    scheduler.shutdown()


def test_mtp_chunk_uses_known_successor_and_final_prefill_uses_sample():
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.proposer = _DummyProposer()
    inputs = _model_inputs([10, 11, 12])
    inputs.is_chunk = True
    inputs.is_last_chunk = False
    inputs.prefill_next_token_ids = torch.tensor([13])
    extra = _extra([[1, 2], [3, 4], [5, 6]])
    extra.next_token_ids = torch.tensor([99])
    draft, _ = agent._prepare_inputs_from_main(inputs, extra)
    assert draft.input_ids.tolist() == [[11, 12, 13]]
    assert extra.next_token_ids.tolist() == [99]
    inputs.is_last_chunk = True
    inputs.prefill_next_token_ids = None
    draft, _ = agent._prepare_inputs_from_main(inputs, extra)
    assert draft.input_ids.tolist() == [[11, 12, 99]]
