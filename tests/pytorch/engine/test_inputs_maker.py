# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.paging.block_trie.checkpoint_lifecycle import CheckpointCopyPlan

import lmdeploy.pytorch.engine.engine_loop as engine_loop_module
import lmdeploy.pytorch.engine.inputs_maker as inputs_maker_module
from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
from lmdeploy.pytorch.engine.engine_loop import EngineLoop, EngineLoopConfig, RunableEventAsync
from lmdeploy.pytorch.engine.inputs_maker import (
    InputsMakerAsync,
    InputsMakerConfig,
    LongContextChunker,
    _make_state_checkpoint_copy_plan,
    fill_logits_indices,
)
from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
from lmdeploy.pytorch.kv_connector import KVConnectorOutput
from lmdeploy.pytorch.kv_connector.mooncake.store.data import (
    MooncakeStoreConnectorMetadata,
    MooncakeStoreSaveRequest,
    MooncakeStoreStateSave,
)
from lmdeploy.pytorch.long_context import get_long_context_chunk_limit, plan_long_context_chunk
from lmdeploy.pytorch.messages import (
    MessageStatus,
    SequenceMeta,
    StateCheckpointRestore,
    StateCheckpointSaveReservation,
)


def _logprob_seq(history, input_start, input_end, logprob_start, all_ids):
    return SimpleNamespace(num_history_ids=history,
                           input_start_pos=input_start,
                           input_end_pos=input_end,
                           logprob_start_pos=logprob_start,
                           all_ids=all_ids)


def test_logits_indices_keep_batch_alignment_and_exact_targets():
    disabled = _logprob_seq(2, 0, 5, -1, list(range(5)))
    enabled = _logprob_seq(10, 8, 15, 11, list(range(20)))
    empty = _logprob_seq(20, 17, 20, 20, list(range(24)))

    model_inputs = fill_logits_indices(SimpleNamespace(), [disabled, enabled, empty], [3, 5, 0])
    assert model_inputs.logits_indices.tolist() == [4, 5, 6]
    assert model_inputs.seq_logit_length.tolist() == [0, 3, 0]


def test_logits_indices_shift_cross_chunk_target_to_next_chunk():
    first = _logprob_seq(0, 0, 10, 2, list(range(12)))
    model_inputs = fill_logits_indices(SimpleNamespace(), [first], [4])
    assert model_inputs.logits_indices.tolist() == [2, 3]
    assert model_inputs.seq_logit_length.tolist() == [1]

    middle = _logprob_seq(4, 0, 10, 2, list(range(12)))
    model_inputs = fill_logits_indices(SimpleNamespace(), [middle], [4])
    assert model_inputs.logits_indices.tolist() == [0, 1, 2, 3]
    assert model_inputs.seq_logit_length.tolist() == [4]

    # Final chunks exclude the last input hidden, which is reserved for
    # generated/control-token sampling, but include the carried previous row.
    final = _logprob_seq(8, 0, 10, 2, list(range(12)))
    model_inputs = fill_logits_indices(SimpleNamespace(), [final], [2])
    assert model_inputs.logits_indices.tolist() == [0]
    assert model_inputs.seq_logit_length.tolist() == [2]


@dataclass
class _DummyMultiModal:
    start: int
    end: int


class _DummySeq:

    prefill_input_shift = 0

    def __init__(self,
                 history_ids: int,
                 token_ids: int,
                 all_multimodals: dict,
                 input_multimodals: dict,
                 match_start_step: int = -1):
        self.num_history_ids = history_ids
        self.num_token_ids = token_ids
        self._seq_meta = SequenceMeta(block_size=64)
        self.kv_token_limit = None
        self.history_multimodals = SimpleNamespace(multimodals=all_multimodals)
        self.history_embeddings = []
        self._input_multimodals = input_multimodals
        self.prefix_cache = SimpleNamespace(match_start_step=match_start_step)
        self.kv_token_limit = None
        self.return_logits = False
        self.return_routed_experts = False
        self.return_ce_loss = False
        self.status = MessageStatus.RUNNING
        self.sampling_param = SimpleNamespace(max_new_tokens=512)

    def set_step(self, step: int):
        self.num_history_ids = step

    def get_input_multimodals(self):
        return self._input_multimodals

    def get_chunk_limit_multimodals(self):
        match_start = self.prefix_cache.match_start_step
        if match_start >= 0 and self.num_history_ids > match_start:
            end = self.num_history_ids + self.num_token_ids
            return {
                key: [mm for mm in value if match_start <= mm.start and mm.end <= end]
                for key, value in self.history_multimodals.multimodals.items()
            }
        return self.get_input_multimodals()


def _state_seq(logical_state: int, restore_state: int = -1):
    restore = StateCheckpointRestore()
    if restore_state >= 0:
        checkpoint = SimpleNamespace(step=0, frozen_block_id=-1)
        restore.select(restore_state, SimpleNamespace(state_checkpoint=checkpoint))
    return SimpleNamespace(logical_state=logical_state,
                           logical_blocks=np.empty((0, ), dtype=np.int64),
                           prefix_cache=SimpleNamespace(restore=restore,
                                                        pending_save=StateCheckpointSaveReservation()))


class _CopyPlanScheduler:

    def __init__(self, mapping=None):
        self.mapping = mapping
        self.calls = []

    def resolve_gpu_block_offsets(self, logical_block_ids):
        logical_block_ids = np.asarray(logical_block_ids)
        self.calls.append(logical_block_ids.copy())
        if self.mapping is None:
            return logical_block_ids.copy()
        return np.asarray([self.mapping[int(block_id)] for block_id in logical_block_ids])


def _copy_plan_maker(scheduler):
    maker = object.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.scheduler = scheduler
    return maker


def test_make_kv_prefix_cache_copy_plan_resolves_paging_ids_and_preserves_pairs():
    scheduler = _CopyPlanScheduler({10: 4, 20: 1, 21: 3, 11: 0, 22: 5})
    maker = _copy_plan_maker(scheduler)

    copy_plan = maker._make_kv_prefix_cache_copy_plan([(10, 20), (10, 21), (11, 22)])

    assert torch.equal(copy_plan, torch.tensor([[4, 4, 0], [1, 3, 5]]))
    assert np.array_equal(scheduler.calls[0], np.array([10, 20, 10, 21, 11, 22]))


@pytest.mark.parametrize(
    ('logical_pairs', 'error'),
    [
        pytest.param([(0, 2), (1, 2)], 'destinations must be unique', id='duplicate-dst'),
        pytest.param([(0, 1), (1, 2)], 'must not overlap', id='overlap'),
    ],
)
def test_make_kv_prefix_cache_copy_plan_rejects_invalid_relationships(logical_pairs, error):
    maker = _copy_plan_maker(_CopyPlanScheduler())

    with pytest.raises(ValueError, match=error):
        maker._make_kv_prefix_cache_copy_plan(logical_pairs)


class _FakeScheduler:

    def __init__(self, running, waiting=None, num_ready=0, num_running=0):
        self.running = running
        self.waiting = waiting or []
        self._num_ready = num_ready
        self._num_running = num_running
        self.kv_connector = None
        self.connector_meta_calls = []

    def has_kv_connector(self):
        return self.kv_connector is not None

    def resume_completed_migrations(self):
        pass

    def schedule_pd_decode(self):
        return []

    def schedule(self,
                 is_prefill: bool,
                 prealloc_size: int,
                 allow_long_prefill: bool = True,
                 prefer_long_prefill: bool = False):
        self.allow_long_prefill = allow_long_prefill
        self.prefer_long_prefill = prefer_long_prefill
        return SimpleNamespace(running=self.running, swap_in_map={}, swap_out_map={})

    def reserve_long_context_chunk(self, seq, chunk_size: int, prealloc_size: int = 0, is_last_chunk: bool = False):
        seq.kv_token_limit = None if is_last_chunk else seq.num_history_ids + chunk_size
        return True

    def has_waiting(self):
        return len(self.waiting) > 0

    def has_waiting_long_prefill(self):
        return False

    def num_ready(self):
        return self._num_ready

    def num_running(self):
        return self._num_running

    def build_connector_meta(
        self,
        running,
        connector_token_lens=(),
        connector_state_ids=(),
    ):
        self.connector_meta_calls.append(tuple(connector_token_lens))
        return None


class _FakeEngineStrategy:

    def get_prealloc_size(self, is_prefill: bool):
        return 0


class _FakeSamplingStrategy:

    def make_sampling_inputs(self, running):
        return None


class _FakeModelAgentStrategy:

    def make_extra_inputs(self, running, inputs):
        return None

    def make_stopping_criteria(self, running):
        return None


def _make_inputs_maker_config():
    return InputsMakerConfig(max_batches=1,
                             max_prefill_token_num=512,
                             role=EngineRole.Decode,
                             block_size=16,
                             kernel_block_size=16,
                             window_size=-1,
                             enable_prefix_caching=False,
                             prefix_cache_decode_state_interval=0)


@pytest.mark.parametrize(('history', 'end', 'budget', 'span', 'expected'), [
    (0, 63, 32768, None, 63),
    (0, 8191, 32768, None, 8191),
    (0, 8192, 32768, None, 8192),
    (0, 8193, 32768, None, 8192),
    (0, 20000, 32768, None, 16384),
    (16384, 20000, 32768, None, 20000),
    (0, 20000, 4096, None, 4096),
    (4096, 20000, 4096, None, 8192),
    (8191, 9000, 32768, None, 8192),
    (0, 20000, 32768, (16000, 18000), 8192),
    (8192, 20000, 32768, (16000, 18000), 20000),
    (0, 20000, 4096, (0, 17000), 17000),
])
def test_mooncake_prefill_uses_last_safe_aligned_boundary(history, end, budget, span, expected):
    multimodals = {'image': [_DummyMultiModal(*span)]} if span else {}
    seq = _DummySeq(history, end - history, multimodals, multimodals)
    seq._seq_meta.prefill_save_alignment = 8192
    chunker = LongContextChunker(budget)
    plan = plan_long_context_chunk(seq, get_long_context_chunk_limit(seq, budget))

    assert plan.chunk_end == expected
    assert plan.is_last_chunk == (expected == end)
    assert chunker.is_long_context(seq) == (expected != end)
    chunker.set_seq(seq)
    assert chunker.next_chunk_size()[0] == expected - history
    assert chunker.is_last_chunk() == plan.is_last_chunk
    for spans in (plan.multimodals or {}).values():
        assert all(data.end <= expected for data in spans)


@pytest.mark.parametrize(('spans', 'budget', 'alignment', 'ends'), [
    ([(2, 4)], 3, 0, [1, 4, 6]),
    ([(2, 4)], 2, 0, [1, 4, 6]),
    ([(0, 2)], 2, 0, [2, 4, 6]),
    ([(2, 4), (4, 6)], 3, 0, [1, 6, 8]),
    ([(2, 4), (5, 7)], 3, 0, [1, 4, 7, 9]),
    ([(1, 3), (3, 5)], 1, 0, [5, 7]),
    ([(2, 6)], 2, 0, [1, 6]),
    ([(8, 12)], 10, 8, [7, 16, 20]),
    ([(16, 24)], 20, 8, [8, 24, 32]),
])
def test_shifted_prefill_keeps_multimodal_embeddings_in_their_chunk(spans, budget, alignment, ends):
    multimodals = {'image': [_DummyMultiModal(*span) for span in spans]}
    seq = _DummySeq(0, ends[-1], multimodals, multimodals)
    seq.prefill_input_shift = 1
    seq._seq_meta.prefill_save_alignment = alignment
    chunker = LongContextChunker(budget)
    chunker.set_seq(seq)

    for expected_end in ends:
        plan = plan_long_context_chunk(seq, chunker.max_prefill_num)
        assert seq.num_history_ids < plan.chunk_end == expected_end
        assert plan.is_last_chunk == (expected_end == ends[-1])
        assert chunker.is_last_chunk() == plan.is_last_chunk
        assert chunker.next_chunk_size()[0] == plan.chunk_size
        assert all(not start <= expected_end < end for start, end in spans)
        seq.set_step(expected_end)
        seq.num_token_ids = ends[-1] - expected_end
        seq._input_multimodals = {'image': [mm for mm in multimodals['image'] if mm.start >= expected_end]}
        chunker.multimodals = seq._input_multimodals


def test_block_only_store_omits_runtime_state_ids():
    seq = _DummySeq(0, 16, {}, {})
    maker = _make_policy_maker(seq)
    maker.config.is_ssm = True
    maker.long_context_chunker.clear()
    maker.scheduler = _FakeScheduler([seq])
    maker.scheduler.cache_config = SimpleNamespace(has_store_checkpoints=False)
    maker.scheduler.kv_connector = object()
    inputs = _fake_model_inputs()
    inputs.state_offsets = torch.tensor([1])
    inputs.seq_length = torch.tensor([16])
    maker.create_model_inputs = lambda seqs, is_prefill: inputs
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker._prepare_prefill_cache_inputs = lambda seqs: None
    maker.scheduler.build_connector_meta = Mock(return_value=None)
    maker._make_forward_inputs(prefill=True)
    kwargs = maker.scheduler.build_connector_meta.call_args.kwargs
    assert kwargs['connector_token_lens'] == (16,)
    assert kwargs['connector_state_ids'] == ()


@pytest.mark.parametrize('local_copy', [None, ((1,), (3,))])
def test_store_state_copy_is_attached_to_actual_prefill_without_apc(local_copy):
    seq = _DummySeq(0, 16, {}, {})
    maker = _make_policy_maker(seq)
    maker.config.is_ssm = True
    maker.long_context_chunker.clear()
    maker.scheduler = _FakeScheduler([seq])
    maker.scheduler.cache_config = SimpleNamespace(has_store_checkpoints=True)
    maker.scheduler.kv_connector = object()
    inputs = _fake_model_inputs()
    inputs.history_lengths = torch.tensor([0])
    inputs.seq_length = torch.tensor([16])
    inputs.state_offsets = torch.tensor([1])
    maker.create_model_inputs = lambda seqs, is_prefill: inputs
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker._prepare_prefill_cache_inputs = lambda seqs: CacheCheckpointInputs(state_save_plan=local_copy)
    request = MooncakeStoreSaveRequest(7, 0, 0, (2,), (12,), (bytes(32),),
                                      state=MooncakeStoreStateSave(1, 4, 16))

    def build_meta(running, connector_token_lens, connector_state_ids):
        assert connector_token_lens == (16,)
        assert connector_state_ids == (1,)
        return MooncakeStoreConnectorMetadata(save_requests=(request,))

    maker.scheduler.build_connector_meta = build_meta
    payload = maker._make_forward_inputs(prefill=True)
    expected = ((1,), (4,)) if local_copy is None else ((1, 1), (3, 4))
    assert payload['cache_inputs'].state_save_plan == expected


def _fake_model_inputs(is_chunk: bool = False):
    return SimpleNamespace(is_decoding=False,
                           is_dummy=False,
                           is_chunk=is_chunk,
                           is_first_chunk=False,
                           is_last_chunk=False,
                           is_chunk_multimodal=False,
                           history_lengths=torch.tensor([0]),
                           seq_length=torch.tensor([1]))


def test_engine_loop_keeps_state_save_pinned_until_output_boundary():
    events = []

    class _StateCheckpoints:
        pinned = False

        def finish_forward_dispatch(self, seqs, *, has_save_plan):
            events.append(('finish_dispatch', has_save_plan))
            assert has_save_plan
            self.pinned = True

        def unpin_saves(self, seqs):
            events.append(('unpin_saves', self.pinned))
            self.pinned = False

    class _InputsMaker:

        def __init__(self, state_checkpoints):
            self.state_checkpoints = state_checkpoints

        def update_running_seqs(self, running, model_inputs):
            events.append('update_running')

        async def prefetch_next_inputs(self):
            events.append(('prefetch', self.state_checkpoints.pinned))
            return None, None

    class _Executor:

        def __init__(self, state_checkpoints):
            self.state_checkpoints = state_checkpoints

        async def get_output_async(self):
            events.append(('get_output', self.state_checkpoints.pinned))
            return None

    state_checkpoints = _StateCheckpoints()
    loop = EngineLoop.__new__(EngineLoop)
    loop.config = EngineLoopConfig(role=EngineRole.Hybrid)
    loop.scheduler = SimpleNamespace(
        resume_completed_migrations=lambda: None,
        prefetch_kv_lookups=lambda: events.append(('lookup', state_checkpoints.pinned)))
    loop.state_checkpoints = state_checkpoints
    loop.inputs_maker = _InputsMaker(state_checkpoints)
    loop.executor = _Executor(state_checkpoints)
    loop._sleep_requested = False
    model_inputs = SimpleNamespace(ssm_prefill_meta=None)
    cache_inputs = CacheCheckpointInputs(state_save_plan=((0, ), (1, )))
    forward_inputs = dict(inputs=model_inputs, delta=None, cache_inputs=cache_inputs)

    forward_inputs, next_running = asyncio.run(loop._main_loop_get_outputs([object()], forward_inputs))

    assert forward_inputs is None
    assert next_running is None
    assert events == [
        'update_running',
        ('finish_dispatch', True),
        ('prefetch', True),
        ('lookup', True),
        ('get_output', True),
        ('unpin_saves', True),
    ]
    assert not state_checkpoints.pinned


def test_new_inputs_start_lookup_before_waking_model_scheduling():
    events = []
    loop = EngineLoop.__new__(EngineLoop)
    loop.stop_event = asyncio.Event()

    async def receive():
        events.append('receive')
        loop.stop_event.set()

    loop.req_manager = SimpleNamespace(step=receive)
    loop.scheduler = SimpleNamespace(prefetch_kv_lookups=lambda: events.append('lookup'))
    loop.has_runable_event = SimpleNamespace(set=lambda: events.append('wake'))
    asyncio.run(loop.preprocess_loop())
    assert events == ['receive', 'lookup', 'wake']


def test_engine_loop_routes_connector_only_output_without_model_postprocess():
    seen = []

    class _Scheduler:

        def update_connector_output(self, output):
            seen.append(output)

        def release_completed_prefill_reservations(self, running):
            raise AssertionError('connector-only output has no completed model prefill')

    def fail_model_postprocess(*args, **kwargs):
        raise AssertionError('connector-only output must skip model postprocess')

    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = _Scheduler()
    loop._make_infer_outputs = fail_model_postprocess
    connector_output = KVConnectorOutput(finished_receiving={11})

    loop._finish_forward_output(
        BatchedOutputs.connector_only(connector_output),
        running=[],
        model_inputs=None,
        delta=None,
    )

    assert seen == [connector_output]


def test_engine_loop_skips_prefetch_when_sleep_requested_but_unpins_state_save():
    events = []

    class _StateCheckpoints:
        pinned = False

        def finish_forward_dispatch(self, seqs, *, has_save_plan):
            events.append(('finish_dispatch', has_save_plan))
            self.pinned = True

        def unpin_saves(self, seqs):
            events.append(('unpin_saves', self.pinned))
            self.pinned = False

    class _InputsMaker:

        def update_running_seqs(self, running, model_inputs):
            events.append('update_running')

        async def prefetch_next_inputs(self):
            raise AssertionError('sleep drain must not prefetch more work')

    class _Executor:

        async def get_output_async(self):
            events.append('get_output')
            return None

    state_checkpoints = _StateCheckpoints()
    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = SimpleNamespace(resume_completed_migrations=lambda: None)
    loop.state_checkpoints = state_checkpoints
    loop.inputs_maker = _InputsMaker()
    loop.executor = _Executor()
    loop._sleep_requested = True
    loop.config = EngineLoopConfig(role=EngineRole.Hybrid)
    model_inputs = SimpleNamespace(ssm_prefill_meta=None)
    cache_inputs = CacheCheckpointInputs(state_save_plan=((0, ), (1, )))
    forward_inputs = dict(inputs=model_inputs, delta=None, cache_inputs=cache_inputs)

    forward_inputs, next_running = asyncio.run(loop._main_loop_get_outputs([object()], forward_inputs))

    assert forward_inputs is None
    assert next_running is None
    assert events == [
        'update_running',
        ('finish_dispatch', True),
        'get_output',
        ('unpin_saves', True),
    ]
    assert not state_checkpoints.pinned


def test_engine_loop_treats_pending_long_context_chunk_as_runnable():
    events = []

    class _Scheduler:

        def has_unfinished(self):
            return False

    class _InputsMaker:

        def has_pending_long_context_chunk(self):
            return True

        async def send_next_inputs(self):
            events.append('send_next_inputs')
            return 'forward_inputs', ['long-seq']

    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = _Scheduler()
    loop.inputs_maker = _InputsMaker()
    loop.config = EngineLoopConfig(role=EngineRole.Hybrid)
    loop.has_runable_event = RunableEventAsync(loop.scheduler, loop.inputs_maker.has_pending_long_context_chunk)
    loop._sleep_requested = False

    result = asyncio.run(asyncio.wait_for(loop._main_loop_try_send_next_inputs(), timeout=1.0))

    assert result == ('forward_inputs', ['long-seq'])
    assert events == ['send_next_inputs']


@pytest.mark.parametrize(
    ('method_name', 'enable_empty'),
    [
        ('send_next_inputs', False),
        ('prefetch_next_inputs', True),
    ],
)
def test_inputs_maker_resumes_completed_migrations_before_selecting_work(method_name, enable_empty):
    events = []

    class _Scheduler:

        def resume_completed_migrations(self):
            events.append('resume_migrations')

        def tick(self):
            events.append('tick')

    class _Executor:

        async def forward_async(self, forward_inputs):
            events.append('forward_async')

    def do_prefill():
        events.append('select_work')
        return True

    def make_forward_inputs(prefill, enable_empty=False):
        events.append(('make_forward_inputs', prefill, enable_empty))
        return dict(running=['seq'], inputs=None, delta=None)

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(enable_decode_checkpoints=False)
    maker.compact_state_manager = None
    maker.scheduler = _Scheduler()
    maker.executor = _Executor()
    maker.do_prefill = do_prefill
    maker._make_forward_inputs = make_forward_inputs

    result = asyncio.run(getattr(maker, method_name)())

    assert result == ({'inputs': None, 'delta': None}, ['seq'])
    assert events == [
        'resume_migrations',
        'select_work',
        ('make_forward_inputs', True, enable_empty),
        'forward_async',
        'tick',
    ]


@pytest.mark.parametrize('second', ['pd', 'ordinary', 'logits', 'logprobs'])
def test_pd_prefill_marks_final_forward_for_export(second):
    from unittest.mock import AsyncMock, Mock

    from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
    from lmdeploy.pytorch.paging.scheduler import Scheduler
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

    cache = CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=8, num_cpu_blocks=0)
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=32), cache,
                          SequenceMeta(4, strategy=ARSequenceStrategy()))
    seqs = [scheduler.add_session(i).add_sequence(np.arange(8)) for i in range(2)]
    for seq in seqs:
        seq.pd_prompt_tokens = np.arange(8)
    if second == 'ordinary':
        seqs[1].pd_prompt_tokens = None
    elif second == 'logits':
        seqs[1].sampling_param.out_logits = True
    elif second == 'logprobs':
        seqs[1].sampling_param.num_logprobs = 1
    inputs = SimpleNamespace(is_dummy=False, is_decoding=False, is_chunk=False)
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(enable_decode_checkpoints=False)
    maker.scheduler = scheduler
    maker.executor = SimpleNamespace(forward_async=AsyncMock())
    maker.do_prefill = lambda: True
    maker._make_forward_inputs = Mock(return_value=dict(
        running=seqs, inputs=inputs, delta=None, cache_inputs=None))
    asyncio.run(maker.send_next_inputs())
    assert maker.forward_inputs['cache_inputs'].pd_export


def test_inputs_maker_attaches_decode_snapshot_to_normal_forward():
    seq = object()
    plan = torch.tensor([[0], [64], [1], [2]])
    cache_inputs = CacheCheckpointInputs(state_save_plan=((3,), (4,)))
    delta = SimpleNamespace(max_q_seqlen=4)
    sent = []

    def prepare(running, inputs, actual_delta, *, access_id):
        assert running == [seq] and inputs is None and actual_delta is delta
        assert access_id is None
        return 7, plan

    async def forward(payload):
        sent.append(payload)

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(enable_decode_checkpoints=True)
    maker.scheduler = SimpleNamespace(resume_completed_migrations=lambda: None, tick=lambda: None,
                                      decode_checkpoints=SimpleNamespace(prepare=prepare))
    maker.executor = SimpleNamespace(forward_async=forward)
    maker.do_prefill = lambda: False
    maker._make_forward_inputs = lambda *args: dict(running=[seq], inputs=None, delta=delta, cache_inputs=cache_inputs)
    payload, running = asyncio.run(maker.prefetch_next_inputs())
    assert len(sent) == 1 and sent[0] is payload and running == [seq]
    assert payload['cache_inputs'].decode_save_plan is plan
    assert payload['cache_inputs'].decode_save_id == 7
    assert payload['cache_inputs'].state_save_plan is cache_inputs.state_save_plan


def test_migration_loop_schedules_and_processes_ready_batch():
    events = []
    migration_ready = [object()]

    class _Scheduler:

        def schedule_migration(self):
            events.append('schedule')
            return migration_ready

        def has_migration_waiting(self):
            raise AssertionError('a ready migration batch must be processed')

    class _MigrationEvent:

        def clear(self):
            events.append('clear')

    async def _process_ready(actual):
        events.append(('process', actual))
        loop.stop_event.set()

    loop = EngineLoop.__new__(EngineLoop)
    loop.stop_event = asyncio.Event()
    loop._sleep_requested = False
    loop.scheduler = _Scheduler()
    loop.migration_event = _MigrationEvent()
    loop._migration_loop_process_ready = _process_ready

    asyncio.run(loop.migration_loop())

    assert events == ['schedule', 'clear', ('process', migration_ready)]


def test_engine_loop_uses_short_yield_only_for_pending_lookup(monkeypatch):
    sleeps = []

    class _Scheduler:
        def __init__(self):
            self.reads = 0
            self.last_schedule_had_pending_lookup = True
            self.migration_waiting = []
            self.num_waiting = lambda: 2
            self.num_ready = lambda: 0
            self.num_remote_loading = lambda: 1
            self.num_running = lambda: 0

        @property
        def schedule_metrics(self):
            self.reads += 1
            return SimpleNamespace(cache_usage=0.5)

    async def record_sleep(delay):
        sleeps.append(delay)

    async def record_wait(awaitable, *, timeout):
        awaitable.close()
        sleeps.append(timeout)

    scheduler = _Scheduler()
    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = scheduler
    loop.has_runable_event = SimpleNamespace(has_unfinished=lambda: True)
    loop._prefill_stall = None
    scheduler.pd_coordinator = SimpleNamespace(exports_released=asyncio.Event())
    monkeypatch.setattr(engine_loop_module.asyncio, 'sleep', record_sleep)
    monkeypatch.setattr(engine_loop_module.asyncio, 'wait_for', record_wait)
    monkeypatch.setattr(engine_loop_module.logger, 'isEnabledFor', lambda level: False)

    asyncio.run(loop._wait_for_schedulable_prefill())
    assert sleeps == [0.001]
    assert scheduler.reads == 0

    scheduler.last_schedule_had_pending_lookup = False
    asyncio.run(loop._wait_for_schedulable_prefill())
    assert sleeps == [0.001, 0.1]
    assert scheduler.reads == 0  # No expensive diagnostics during transient pressure.
    loop.has_runable_event = SimpleNamespace(has_unfinished=lambda: False)
    asyncio.run(loop._wait_for_schedulable_prefill())
    assert sleeps == [0.001, 0.1]


def test_engine_loop_reset_runtime_state_delegates_to_inputs_maker():
    events = []

    class _InputsMaker:

        def reset_runtime_state(self):
            events.append('reset_inputs_maker')

    loop = EngineLoop.__new__(EngineLoop)
    loop.inputs_maker = _InputsMaker()

    loop.reset_runtime_state()

    assert events == ['reset_inputs_maker']


def _make_policy_maker(long_seq, decode_seq=None):
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = False
    maker.scheduler = _FakeScheduler([])
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.long_context_chunker.set_seq(long_seq)
    maker.running_seqs = [] if decode_seq is None else [decode_seq]
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker._last_forward_kind = None
    maker._short_prefill_turns_since_long_chunk = 0
    maker._short_prefill_turns_per_long_chunk = 3
    return maker


def test_inputs_maker_reads_opt_ttft_short_turns_env(monkeypatch):
    monkeypatch.setattr(inputs_maker_module._envs, 'opt_ttft_short_turns', 5)
    scheduler = SimpleNamespace()
    config = _make_inputs_maker_config()

    maker = InputsMakerAsync(
        executor=SimpleNamespace(device_type='cpu'),
        scheduler=scheduler,
        state_checkpoints=SimpleNamespace(),
        adapter_manager=SimpleNamespace(),
        engine_strategy=_FakeEngineStrategy(),
        sampling_strategy=_FakeSamplingStrategy(),
        model_agent_strategy=_FakeModelAgentStrategy(),
        config=config,
    )

    assert maker._short_prefill_turns_per_long_chunk == 5


def test_inputs_maker_clamps_opt_ttft_short_turns_to_one(monkeypatch):
    monkeypatch.setattr(inputs_maker_module._envs, 'opt_ttft_short_turns', 0)
    scheduler = SimpleNamespace()
    config = _make_inputs_maker_config()

    maker = InputsMakerAsync(
        executor=SimpleNamespace(device_type='cpu'),
        scheduler=scheduler,
        state_checkpoints=SimpleNamespace(),
        adapter_manager=SimpleNamespace(),
        engine_strategy=_FakeEngineStrategy(),
        sampling_strategy=_FakeSamplingStrategy(),
        model_agent_strategy=_FakeModelAgentStrategy(),
        config=config,
    )

    assert maker._short_prefill_turns_per_long_chunk == 1


def test_inputs_maker_reset_runtime_state_discards_request_local_state():
    scheduler = SimpleNamespace()
    config = _make_inputs_maker_config()
    maker = InputsMakerAsync(
        executor=SimpleNamespace(device_type='cpu'),
        scheduler=scheduler,
        state_checkpoints=SimpleNamespace(),
        adapter_manager=SimpleNamespace(),
        engine_strategy=_FakeEngineStrategy(),
        sampling_strategy=_FakeSamplingStrategy(),
        model_agent_strategy=_FakeModelAgentStrategy(),
        config=config,
    )
    seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    maker.long_context_chunker.set_seq(seq)
    maker._decode_count = 7
    maker._decode_turn_pending = True
    maker._deferred_prefill_rounds = 3
    maker._next_dp_round = 42
    maker._last_forward_kind = 'long_context_chunk'
    maker._short_prefill_turns_since_long_chunk = 2
    maker.next_is_prefill = False
    maker.forward_inputs = {'inputs': object()}
    maker.running_seqs = [object()]
    maker.to_evict_seqs = [object()]

    maker.reset_runtime_state()

    assert maker._decode_count == 0
    assert not maker._decode_turn_pending
    assert maker._deferred_prefill_rounds == 0
    assert maker._next_dp_round is None
    maker.observe_dp_round(51)
    assert maker._next_dp_round == 52
    assert maker._last_forward_kind is None
    assert maker._short_prefill_turns_since_long_chunk == 0
    assert maker.next_is_prefill is True
    assert maker.forward_inputs is None
    assert maker.running_seqs == []
    assert maker.to_evict_seqs == []
    assert not maker.long_context_chunker.enabled()


def test_long_context_chunker_uses_cached_multimodal_size_for_chunk_limit():
    image = _DummyMultiModal(start=512, end=5888)
    seq = _DummySeq(
        history_ids=5888,
        token_ids=1056,
        all_multimodals={'image': [image]},
        input_multimodals={},
        match_start_step=0,
    )

    chunker = LongContextChunker(max_prefill_token_num=512)
    assert chunker.is_long_context(seq)

    chunker.set_seq(seq)

    assert chunker.max_prefill_num == 5376
    assert chunker.is_last_chunk()
    chunk_size, multimodals = chunker.next_chunk_size()
    assert chunk_size == 1056
    assert multimodals is None


def test_long_context_chunker_only_tracks_remaining_multimodals():
    cached_image = _DummyMultiModal(start=512, end=5888)
    remaining_image = _DummyMultiModal(start=6400, end=7424)
    seq = _DummySeq(
        history_ids=5888,
        token_ids=2000,
        all_multimodals={'image': [cached_image, remaining_image]},
        input_multimodals={'image': [remaining_image]},
        match_start_step=0,
    )

    chunker = LongContextChunker(max_prefill_token_num=512)
    chunker.set_seq(seq)
    chunk_size, multimodals = chunker.next_chunk_size()

    assert chunker.max_prefill_num == 5376
    assert chunk_size == 2000
    assert multimodals == {'image': [remaining_image]}


def test_single_forward_multimodal_long_context_stays_normal_prefill_for_spec_decoding():
    image = _DummyMultiModal(start=0, end=1024)
    seq = _DummySeq(
        history_ids=0,
        token_ids=1024,
        all_multimodals={'image': [image]},
        input_multimodals={'image': [image]},
    )
    model_inputs = SimpleNamespace(is_decoding=False,
                                   is_chunk=False,
                                   is_first_chunk=False,
                                   is_last_chunk=False,
                                   is_chunk_multimodal=False)
    cache_inputs = CacheCheckpointInputs(state_save_plan=((1, ), (2, )))
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = True
    maker.scheduler = _FakeScheduler([seq])
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker.create_model_inputs = lambda seqs, is_prefill: model_inputs
    maker._prepare_prefill_cache_inputs = lambda seqs, save_steps=None: cache_inputs
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])

    forward_inputs = maker._make_forward_inputs(prefill=True)

    assert forward_inputs['inputs'] is model_inputs
    assert forward_inputs['cache_inputs'] is cache_inputs
    assert not model_inputs.is_chunk
    assert not model_inputs.is_first_chunk
    assert not model_inputs.is_last_chunk
    assert not model_inputs.is_chunk_multimodal


def test_prefill_passes_actual_computed_token_boundaries_to_kv_connector():
    seq = _DummySeq(
        history_ids=4,
        token_ids=4,
        all_multimodals={},
        input_multimodals={},
    )
    model_inputs = SimpleNamespace(
        is_decoding=False,
        is_dummy=False,
        is_chunk=False,
        is_first_chunk=False,
        is_last_chunk=False,
        is_chunk_multimodal=False,
        history_lengths=torch.tensor([4]),
        seq_length=torch.tensor([4]),
        logits_indices=None,
        seq_logit_length=None,
    )
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = False
    maker.scheduler = _FakeScheduler([seq])
    maker.scheduler.kv_connector = object()
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker.create_model_inputs = lambda seqs, is_prefill: model_inputs
    maker._prepare_prefill_cache_inputs = lambda seqs: None
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])

    maker._make_forward_inputs(prefill=True)

    assert maker.scheduler.connector_meta_calls == [(8, )]


@pytest.mark.parametrize(
    ('is_chunk', 'is_last_chunk', 'expected'),
    [
        pytest.param(False, False, (24, ), id='regular-prefill'),
        pytest.param(True, False, (24, ), id='non-final-chunk'),
        pytest.param(True, True, (24, ), id='final-chunk'),
    ],
)
def test_spec_decoding_connector_boundary_uses_common_chunk_length(
        is_chunk, is_last_chunk, expected):
    seq = _DummySeq(
        history_ids=8,
        token_ids=16,
        all_multimodals={},
        input_multimodals={},
    )
    model_inputs = SimpleNamespace(
        is_decoding=False,
        is_dummy=False,
        is_chunk=is_chunk,
        is_first_chunk=is_chunk and not is_last_chunk,
        is_last_chunk=is_last_chunk,
        is_chunk_multimodal=False,
        history_lengths=torch.tensor([8]),
        seq_length=torch.tensor([16]),
        logits_indices=None,
        seq_logit_length=None,
    )
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = True
    maker.scheduler = _FakeScheduler([seq])
    maker.scheduler.kv_connector = object()
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker.create_model_inputs = lambda seqs, is_prefill: model_inputs
    maker._prepare_prefill_cache_inputs = lambda seqs: None
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])

    maker._make_forward_inputs(prefill=True)

    assert maker.scheduler.connector_meta_calls == [expected]


def test_long_context_inputs_carry_next_prompt_token_for_mtp():
    seq = SimpleNamespace(token_ids=np.arange(8, 17), num_history_ids=8, num_ignored_history=0,
                          model_meta=None, logprob_start_pos=-1, logical_state=3,
                          prefill_input_shift=1,
                          mrope_pos_ids=np.arange(27).reshape(9, 3))
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(is_ssm=True, use_mrope=True)
    maker.spec_decoding = True
    maker.scheduler = SimpleNamespace(get_block_tables=lambda seqs: [np.array([2, 3, 4])])
    maker.executor = SimpleNamespace(device_type='cuda')
    maker.adapter_manager = SimpleNamespace(num_adapters=lambda: 1)
    maker.kernel_blocks_per_kv = 1

    inputs = maker.create_model_inputs_long_context(seq, 4).to_device('cpu')

    assert inputs.input_ids.tolist() == [[8, 9, 10, 11]]
    assert inputs.prefill_next_token_ids.tolist() == [12]
    assert inputs.seq_length.tolist() == [4]
    assert inputs.history_lengths.tolist() == [8]
    assert inputs.state_offsets.tolist() == [3]
    assert inputs.mrope_pos_ids.tolist() == seq.mrope_pos_ids[:4].T.tolist()


def test_spec_decoding_input_logprobs_do_not_save_stale_mtp_rows():
    seq = _DummySeq(
        history_ids=8,
        token_ids=16,
        all_multimodals={},
        input_multimodals={},
    )
    model_inputs = SimpleNamespace(
        is_decoding=False,
        is_dummy=False,
        is_chunk=False,
        is_first_chunk=False,
        is_last_chunk=False,
        is_chunk_multimodal=False,
        history_lengths=torch.tensor([8]),
        seq_length=torch.tensor([16]),
        logits_indices=torch.tensor([0]),
        seq_logit_length=torch.tensor([1]),
    )
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = True
    maker.scheduler = _FakeScheduler([seq])
    maker.scheduler.kv_connector = object()
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker.create_model_inputs = lambda seqs, is_prefill: model_inputs
    maker._prepare_prefill_cache_inputs = lambda seqs: None
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])

    maker._make_forward_inputs(prefill=True)

    assert maker.scheduler.connector_meta_calls == [()]


def test_spec_decoding_text_turn_ignores_previous_multimodal_chunk_limit():
    previous_image = _DummyMultiModal(start=512, end=5888)
    seq = _DummySeq(
        history_ids=5888,
        token_ids=1056,
        all_multimodals={'image': [previous_image]},
        input_multimodals={},
    )
    seq.kv_token_limit = seq.num_history_ids + 512
    model_inputs = SimpleNamespace(is_decoding=False,
                                   is_chunk=False,
                                   is_first_chunk=False,
                                   is_last_chunk=False,
                                   is_chunk_multimodal=False)
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = True
    maker.scheduler = _FakeScheduler([seq])
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker.create_model_inputs_long_context = lambda seq, chunk_size, multimodals: model_inputs

    forward_inputs = maker._make_forward_inputs(prefill=True)

    assert forward_inputs['inputs'] is model_inputs
    assert model_inputs.is_first_chunk
    assert not model_inputs.is_chunk_multimodal


def test_prefix_resumed_long_context_suffix_starts_new_chunk_chain():
    seq = _DummySeq(
        history_ids=1024,
        token_ids=2000,
        all_multimodals={},
        input_multimodals={},
        match_start_step=0,
    )
    seq.kv_token_limit = seq.num_history_ids + 512
    model_inputs = SimpleNamespace(is_decoding=False,
                                   is_chunk=False,
                                   is_first_chunk=False,
                                   is_last_chunk=False,
                                   is_chunk_multimodal=False)
    cache_inputs = CacheCheckpointInputs(state_save_plan=((1, ), (2, )))
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = False
    maker.scheduler = _FakeScheduler([seq])
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    captured = {}

    def _create_model_inputs_long_context(seq_arg, chunk_size, multimodals):
        captured['seq'] = seq_arg
        captured['chunk_size'] = chunk_size
        captured['multimodals'] = multimodals
        return model_inputs

    def _prepare_prefill_cache_inputs(seqs, save_steps=None):
        captured['cache_seqs'] = seqs
        captured['save_steps'] = save_steps
        return cache_inputs

    maker.create_model_inputs_long_context = _create_model_inputs_long_context
    maker._prepare_prefill_cache_inputs = _prepare_prefill_cache_inputs

    forward_inputs = maker._make_forward_inputs(prefill=True)

    assert forward_inputs['inputs'] is model_inputs
    assert forward_inputs['cache_inputs'] is cache_inputs
    assert captured == {
        'seq': seq,
        'chunk_size': 512,
        'multimodals': None,
        'cache_seqs': [seq],
        'save_steps': (1536, ),
    }
    assert model_inputs.is_first_chunk
    assert not model_inputs.is_last_chunk
    assert not model_inputs.is_chunk_multimodal


def test_long_context_final_chunk_preserves_multimodal_flag_for_spec_decoding():
    image = _DummyMultiModal(start=0, end=1024)
    seq = _DummySeq(
        history_ids=512,
        token_ids=512,
        all_multimodals={'image': [image]},
        input_multimodals={},
    )

    model_inputs = SimpleNamespace(is_decoding=False,
                                   is_chunk=False,
                                   is_first_chunk=False,
                                   is_last_chunk=False,
                                   is_chunk_multimodal=False)
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = True
    maker.scheduler = _FakeScheduler([])
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    seq.status = MessageStatus.RUNNING
    maker.long_context_chunker.seq = seq
    maker.long_context_chunker.has_multimodal = True
    maker.long_context_chunker.max_prefill_num = 512
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker.create_model_inputs = lambda seqs, is_prefill: model_inputs
    maker.create_model_inputs_delta_valid_only = lambda: (None, [seq], [])

    forward_inputs = maker._make_forward_inputs(prefill=True)

    assert forward_inputs['inputs'] is model_inputs
    assert model_inputs.is_chunk
    assert not model_inputs.is_first_chunk
    assert model_inputs.is_last_chunk
    assert model_inputs.is_chunk_multimodal
    assert not maker.long_context_chunker.enabled()


def test_long_context_chunk_defers_to_decode_after_chunk_forward():
    long_seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    decode_seq = _DummySeq(history_ids=0, token_ids=1, all_multimodals={}, input_multimodals={})
    delta = SimpleNamespace(is_decoding=True)
    maker = _make_policy_maker(long_seq, decode_seq)
    maker._last_forward_kind = 'long_context_chunk'
    maker.create_model_inputs_delta = lambda: (delta, [decode_seq], [])
    maker.create_model_inputs_long_context = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('long chunk should wait behind decode'))

    forward_inputs = maker._make_forward_inputs(prefill=False)

    assert forward_inputs['inputs'] is None
    assert forward_inputs['delta'] is delta
    assert forward_inputs['cache_inputs'] is None
    assert maker.to_evict_seqs == []


def test_long_context_chunk_runs_after_decode_forward():
    long_seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    decode_seq = _DummySeq(history_ids=0, token_ids=1, all_multimodals={}, input_multimodals={})
    model_inputs = SimpleNamespace(is_decoding=False,
                                   is_chunk=True,
                                   is_first_chunk=False,
                                   is_last_chunk=False,
                                   is_chunk_multimodal=False)
    maker = _make_policy_maker(long_seq, decode_seq)
    maker._last_forward_kind = 'decode'
    maker.engine_strategy = SimpleNamespace(get_prealloc_size=lambda is_prefill: 99)
    reserve_calls = []

    def _reserve_long_context_chunk(seq, chunk_size, prealloc_size=0, is_last_chunk=False):
        reserve_calls.append((seq, chunk_size, prealloc_size, is_last_chunk))
        return True

    maker.scheduler.reserve_long_context_chunk = _reserve_long_context_chunk
    maker.create_model_inputs_delta = lambda: (_ for _ in ()).throw(AssertionError('decode should not repeat'))
    maker.create_model_inputs_long_context = lambda seq, chunk_size, multimodals: model_inputs

    forward_inputs = maker._make_forward_inputs(prefill=False)

    assert forward_inputs['inputs'] is model_inputs
    assert forward_inputs['delta'] is None
    assert not model_inputs.is_first_chunk
    assert not model_inputs.is_last_chunk
    assert reserve_calls == [(long_seq, 512, 0, False)]


def test_abandoned_long_context_chunk_is_dropped_without_cleanup_forward():
    long_seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    maker = _make_policy_maker(long_seq)
    long_seq.status = MessageStatus.STOPPED
    maker.create_model_inputs_delta = lambda: (_ for _ in ()).throw(AssertionError('decode should not run'))
    maker.create_model_inputs_long_context = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('abandoned chunk should not continue'))

    forward_inputs = maker._make_forward_inputs(prefill=False)

    assert forward_inputs is None
    assert not maker.long_context_chunker.enabled()


def test_deferred_long_context_chunk_runs_when_decode_has_no_valid_seqs():
    long_seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    decode_seq = _DummySeq(history_ids=0, token_ids=1, all_multimodals={}, input_multimodals={})
    model_inputs = SimpleNamespace(is_decoding=False,
                                   is_chunk=True,
                                   is_first_chunk=False,
                                   is_last_chunk=False,
                                   is_chunk_multimodal=False)
    maker = _make_policy_maker(long_seq, decode_seq)
    maker._decode_count = 3
    maker._last_forward_kind = 'long_context_chunk'
    maker.create_model_inputs_delta = lambda: (None, [], [decode_seq])
    maker.create_model_inputs_long_context = lambda seq, chunk_size, multimodals: model_inputs

    forward_inputs = maker._make_forward_inputs(prefill=False)

    assert forward_inputs['inputs'] is model_inputs
    assert forward_inputs['delta'] is None
    assert maker.to_evict_seqs == [decode_seq]
    assert maker._decode_count == 0


def test_long_context_chunk_falls_back_to_decode_when_chunk_reservation_fails():
    long_seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    decode_seq = _DummySeq(history_ids=0, token_ids=1, all_multimodals={}, input_multimodals={})
    delta = SimpleNamespace(is_decoding=True)
    maker = _make_policy_maker(long_seq, decode_seq)
    maker._last_forward_kind = 'decode'
    maker.scheduler.reserve_long_context_chunk = lambda *args, **kwargs: False
    maker.create_model_inputs_delta = lambda: (delta, [decode_seq], [])
    maker.create_model_inputs_long_context = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('chunk inputs should not be created without KV reservation'))

    forward_inputs = maker._make_forward_inputs(prefill=False)

    assert forward_inputs['inputs'] is None
    assert forward_inputs['delta'] is delta


def test_last_long_context_chunk_waits_for_prefill_turn_with_decode_ready():
    long_seq = _DummySeq(history_ids=512, token_ids=256, all_multimodals={}, input_multimodals={})
    decode_seq = _DummySeq(history_ids=0, token_ids=1, all_multimodals={}, input_multimodals={})
    delta = SimpleNamespace(is_decoding=True)
    maker = _make_policy_maker(long_seq, decode_seq)
    maker._last_forward_kind = 'long_context_chunk'
    maker.create_model_inputs_delta = lambda: (delta, [decode_seq], [])

    forward_inputs = maker._make_forward_inputs(prefill=False)

    assert forward_inputs['inputs'] is None
    assert forward_inputs['delta'] is delta
    assert maker.long_context_chunker.enabled()


def test_active_long_context_chunk_round_robin_does_not_starve_with_waiting_short_prefills():
    long_seq = _DummySeq(history_ids=0, token_ids=2048, all_multimodals={}, input_multimodals={})
    short_seqs = [
        _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={}) for _ in range(4)
    ]
    short_batches = [[seq] for seq in short_seqs]
    chunk_inputs = _fake_model_inputs(is_chunk=True)

    class _RoundRobinScheduler(_FakeScheduler):

        def __init__(self):
            super().__init__([], waiting=[object()])
            self.schedule_calls = 0

        def schedule(self,
                     is_prefill: bool,
                     prealloc_size: int,
                     allow_long_prefill: bool = True,
                     prefer_long_prefill: bool = False):
            assert not allow_long_prefill
            assert not prefer_long_prefill
            self.schedule_calls += 1
            running = short_batches.pop(0)
            return SimpleNamespace(running=running, swap_in_map={}, swap_out_map={})

        def has_waiting(self):
            return len(short_batches) > 0

    maker = _make_policy_maker(long_seq)
    maker.scheduler = _RoundRobinScheduler()
    maker._last_forward_kind = 'long_context_chunk'
    maker.create_model_inputs_delta = lambda: (_ for _ in ()).throw(AssertionError('decode should not run'))
    maker.create_model_inputs = lambda seqs, is_prefill: _fake_model_inputs()
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker.create_model_inputs_long_context = lambda seq, chunk_size, multimodals: chunk_inputs

    first = maker._make_forward_inputs(prefill=True)
    maker._last_forward_kind = 'prefill'
    second = maker._make_forward_inputs(prefill=True)
    maker._last_forward_kind = 'prefill'
    third = maker._make_forward_inputs(prefill=True)
    maker._last_forward_kind = 'prefill'
    fourth = maker._make_forward_inputs(prefill=True)

    assert first['running'] == [short_seqs[0]]
    assert not first['inputs'].is_chunk
    assert second['running'] == [short_seqs[1]]
    assert not second['inputs'].is_chunk
    assert third['running'] == [short_seqs[2]]
    assert not third['inputs'].is_chunk
    assert fourth['running'] == [long_seq]
    assert fourth['inputs'] is chunk_inputs
    assert fourth['inputs'].is_chunk
    assert not fourth['inputs'].is_last_chunk
    assert maker.scheduler.schedule_calls == 3


def test_active_long_context_chunk_obeys_short_prefill_quota_after_decode_turn():
    long_seq = _DummySeq(history_ids=0, token_ids=2048, all_multimodals={}, input_multimodals={})
    short_seq = _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={})
    calls = []

    class _ShortPrefillScheduler(_FakeScheduler):

        def __init__(self):
            super().__init__([], waiting=[short_seq])

        def schedule(self,
                     is_prefill: bool,
                     prealloc_size: int,
                     allow_long_prefill: bool = True,
                     prefer_long_prefill: bool = False):
            calls.append((allow_long_prefill, prefer_long_prefill))
            assert not allow_long_prefill
            assert not prefer_long_prefill
            return SimpleNamespace(running=[short_seq], swap_in_map={}, swap_out_map={})

        def has_waiting(self):
            return True

    maker = _make_policy_maker(long_seq)
    maker.scheduler = _ShortPrefillScheduler()
    maker._last_forward_kind = 'decode'
    maker.create_model_inputs = lambda seqs, is_prefill: _fake_model_inputs()
    maker.create_model_inputs_delta = lambda: (_ for _ in ()).throw(AssertionError('decode should not run'))
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker.create_model_inputs_long_context = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('long chunk should wait behind short prefill quota'))

    forward_inputs = maker._make_forward_inputs(prefill=False)

    assert forward_inputs['running'] == [short_seq]
    assert not forward_inputs['inputs'].is_chunk
    assert forward_inputs['delta'] is None
    assert maker._short_prefill_turns_since_long_chunk == 1
    assert calls == [(False, False)]


def test_active_long_context_chunk_does_not_start_another_waiting_long_prefill():
    active_long_seq = _DummySeq(history_ids=0, token_ids=2048, all_multimodals={}, input_multimodals={})
    waiting_long_seq = _DummySeq(history_ids=0, token_ids=2048, all_multimodals={}, input_multimodals={})
    waiting_long_seq.status = MessageStatus.WAITING
    short_seqs = [
        _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={}) for _ in range(3)
    ]
    short_batches = [[seq] for seq in short_seqs]
    chunk_inputs = _fake_model_inputs(is_chunk=True)
    calls = []

    class _ActiveLongScheduler(_FakeScheduler):

        def __init__(self):
            super().__init__([], waiting=[waiting_long_seq])

        def schedule(self,
                     is_prefill: bool,
                     prealloc_size: int,
                     allow_long_prefill: bool = True,
                     prefer_long_prefill: bool = False):
            calls.append((allow_long_prefill, prefer_long_prefill))
            assert not allow_long_prefill
            assert not prefer_long_prefill
            return SimpleNamespace(running=short_batches.pop(0), swap_in_map={}, swap_out_map={})

        def has_waiting(self):
            return True

        def has_waiting_long_prefill(self):
            return True

    maker = _make_policy_maker(active_long_seq)
    maker.scheduler = _ActiveLongScheduler()
    maker._last_forward_kind = 'long_context_chunk'
    maker.create_model_inputs_delta = lambda: (_ for _ in ()).throw(AssertionError('decode should not run'))
    maker.create_model_inputs = lambda seqs, is_prefill: _fake_model_inputs()
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker.create_model_inputs_long_context = lambda seq, chunk_size, multimodals: chunk_inputs

    first = maker._make_forward_inputs(prefill=True)
    maker._last_forward_kind = 'prefill'
    second = maker._make_forward_inputs(prefill=True)
    maker._last_forward_kind = 'prefill'
    third = maker._make_forward_inputs(prefill=True)
    maker._last_forward_kind = 'prefill'
    fourth = maker._make_forward_inputs(prefill=True)

    assert first['running'] == [short_seqs[0]]
    assert second['running'] == [short_seqs[1]]
    assert third['running'] == [short_seqs[2]]
    assert fourth['running'] == [active_long_seq]
    assert fourth['inputs'] is chunk_inputs
    assert fourth['inputs'].is_chunk
    assert not fourth['inputs'].is_last_chunk
    assert waiting_long_seq.status == MessageStatus.WAITING
    assert calls == [(False, False), (False, False), (False, False)]


def test_active_long_context_chunk_reservation_failure_blocks_short_prefill_and_drains_decode():
    active_long_seq = _DummySeq(history_ids=0, token_ids=2048, all_multimodals={}, input_multimodals={})
    decode_seq = _DummySeq(history_ids=0, token_ids=1, all_multimodals={}, input_multimodals={})
    short_seq = _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={})
    delta = SimpleNamespace(is_decoding=True)
    calls = []

    class _ReserveFailScheduler(_FakeScheduler):

        def __init__(self):
            super().__init__([], waiting=[short_seq])

        def reserve_long_context_chunk(self,
                                       seq,
                                       chunk_size: int,
                                       prealloc_size: int = 0,
                                       is_last_chunk: bool = False):
            return False

        def schedule(self,
                     is_prefill: bool,
                     prealloc_size: int,
                     allow_long_prefill: bool = True,
                     prefer_long_prefill: bool = False):
            calls.append((allow_long_prefill, prefer_long_prefill))
            raise AssertionError('short prefill should wait while active long chunk is KV-blocked')

        def has_waiting(self):
            return True

    maker = _make_policy_maker(active_long_seq, decode_seq)
    maker.scheduler = _ReserveFailScheduler()
    maker._last_forward_kind = 'prefill'
    maker._short_prefill_turns_since_long_chunk = maker._short_prefill_turns_per_long_chunk
    maker.create_model_inputs = lambda seqs, is_prefill: (_ for _ in ()).throw(
        AssertionError('short prefill should not run'))
    maker.create_model_inputs_delta = lambda: (delta, [decode_seq], [])
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker.create_model_inputs_long_context = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('chunk inputs should not be created without KV reservation'))

    forward_inputs = maker._make_forward_inputs(prefill=True)

    assert forward_inputs['inputs'] is None
    assert forward_inputs['delta'] is delta
    assert forward_inputs['running'] == [decode_seq]
    assert maker.long_context_chunker.enabled()
    assert maker.long_context_chunker.next_step == 0
    assert calls == []


def test_active_long_context_chunk_reservation_failure_blocks_short_prefill_without_decode():
    active_long_seq = _DummySeq(history_ids=0, token_ids=2048, all_multimodals={}, input_multimodals={})
    short_seq = _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={})
    calls = []

    class _ReserveFailScheduler(_FakeScheduler):

        def __init__(self):
            super().__init__([], waiting=[short_seq])

        def reserve_long_context_chunk(self,
                                       seq,
                                       chunk_size: int,
                                       prealloc_size: int = 0,
                                       is_last_chunk: bool = False):
            return False

        def schedule(self,
                     is_prefill: bool,
                     prealloc_size: int,
                     allow_long_prefill: bool = True,
                     prefer_long_prefill: bool = False):
            calls.append((allow_long_prefill, prefer_long_prefill))
            raise AssertionError('short prefill should wait while active long chunk is KV-blocked')

        def has_waiting(self):
            return True

    maker = _make_policy_maker(active_long_seq)
    maker.scheduler = _ReserveFailScheduler()
    maker._last_forward_kind = 'prefill'
    maker._short_prefill_turns_since_long_chunk = maker._short_prefill_turns_per_long_chunk
    maker.create_model_inputs = lambda seqs, is_prefill: (_ for _ in ()).throw(
        AssertionError('short prefill should not run'))
    maker.create_model_inputs_delta = lambda: (_ for _ in ()).throw(AssertionError('decode should not run'))
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker.create_model_inputs_long_context = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('chunk inputs should not be created without KV reservation'))

    forward_inputs = maker._make_forward_inputs(prefill=True)

    assert forward_inputs is None
    assert maker.long_context_chunker.enabled()
    assert maker.long_context_chunker.next_step == 0
    assert calls == []


def test_waiting_long_context_first_chunk_gets_round_robin_turn_after_short_prefills():
    long_seq = _DummySeq(history_ids=0, token_ids=2048, all_multimodals={}, input_multimodals={})
    short_seqs = [
        _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={}) for _ in range(3)
    ]
    chunk_inputs = _fake_model_inputs(is_chunk=True)
    calls = []

    class _RoundRobinScheduler(_FakeScheduler):

        def __init__(self):
            super().__init__([], waiting=[object()])

        def schedule(self,
                     is_prefill: bool,
                     prealloc_size: int,
                     allow_long_prefill: bool = True,
                     prefer_long_prefill: bool = False):
            calls.append((allow_long_prefill, prefer_long_prefill))
            if prefer_long_prefill:
                long_seq.kv_token_limit = 512
                return SimpleNamespace(running=[long_seq], swap_in_map={}, swap_out_map={})
            running = [short_seqs[len(calls) - 1]]
            return SimpleNamespace(running=running, swap_in_map={}, swap_out_map={})

        def has_waiting(self):
            return True

        def has_waiting_long_prefill(self):
            return True

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = False
    maker.scheduler = _RoundRobinScheduler()
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker._last_forward_kind = None
    maker._short_prefill_turns_since_long_chunk = 0
    maker._short_prefill_turns_per_long_chunk = 3
    maker.create_model_inputs = lambda seqs, is_prefill: _fake_model_inputs()
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker.create_model_inputs_long_context = lambda seq, chunk_size, multimodals: chunk_inputs

    first = maker._make_forward_inputs(prefill=True)
    second = maker._make_forward_inputs(prefill=True)
    third = maker._make_forward_inputs(prefill=True)
    fourth = maker._make_forward_inputs(prefill=True)

    assert first['running'] == [short_seqs[0]]
    assert not first['inputs'].is_chunk
    assert second['running'] == [short_seqs[1]]
    assert not second['inputs'].is_chunk
    assert third['running'] == [short_seqs[2]]
    assert not third['inputs'].is_chunk
    assert fourth['running'] == [long_seq]
    assert fourth['inputs'] is chunk_inputs
    assert fourth['inputs'].is_first_chunk
    assert calls == [(False, False), (False, False), (False, False), (True, True)]


def test_waiting_long_context_admission_failure_falls_back_to_short_prefill():
    long_seq = _DummySeq(history_ids=0, token_ids=2048, all_multimodals={}, input_multimodals={})
    short_seq = _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={})
    calls = []

    class _WaitingLongFailScheduler(_FakeScheduler):

        def __init__(self):
            super().__init__([], waiting=[long_seq, short_seq])

        def schedule(self,
                     is_prefill: bool,
                     prealloc_size: int,
                     allow_long_prefill: bool = True,
                     prefer_long_prefill: bool = False):
            calls.append((allow_long_prefill, prefer_long_prefill))
            if prefer_long_prefill:
                return SimpleNamespace(running=[], swap_in_map={}, swap_out_map={})
            assert not allow_long_prefill
            return SimpleNamespace(running=[short_seq], swap_in_map={}, swap_out_map={})

        def has_waiting(self):
            return True

        def has_waiting_long_prefill(self):
            return True

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode, is_ssm=False)
    maker.spec_decoding = False
    maker.scheduler = _WaitingLongFailScheduler()
    maker.engine_strategy = _FakeEngineStrategy()
    maker.sampling_strategy = _FakeSamplingStrategy()
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.running_seqs = []
    maker.to_evict_seqs = []
    maker._decode_count = 0
    maker._last_forward_kind = None
    maker._short_prefill_turns_since_long_chunk = 3
    maker._short_prefill_turns_per_long_chunk = 3
    maker.create_model_inputs = lambda seqs, is_prefill: _fake_model_inputs()
    maker.create_model_inputs_delta = lambda: (_ for _ in ()).throw(AssertionError('decode should not run'))
    maker.create_model_inputs_delta_valid_only = lambda: (None, [], [])
    maker.create_model_inputs_long_context = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('long prefill should not create chunk inputs after admission failure'))

    forward_inputs = maker._make_forward_inputs(prefill=True)

    assert forward_inputs['running'] == [short_seq]
    assert not forward_inputs['inputs'].is_chunk
    assert forward_inputs['delta'] is None
    assert calls == [(True, True), (False, False)]


@pytest.mark.parametrize('role', list(EngineRole))
@pytest.mark.parametrize('length', [511, 512, 513, 1106])
def test_chunk_history_advances_for_all_roles_without_decoding_on_prefill(role, length):
    from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
    from lmdeploy.pytorch.messages import SequenceMeta
    from lmdeploy.pytorch.paging import Scheduler
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

    scheduler = Scheduler(
        SchedulerConfig(max_batches=4, max_session_len=4096, max_request_output_len=2048),
        CacheConfig(max_batches=4, block_size=16, num_cpu_blocks=0, num_gpu_blocks=256),
        SequenceMeta(16, strategy=ARSequenceStrategy()))
    seq = scheduler.add_session(0).add_sequence(list(range(length)), preserve_cache=True)
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(role=role)
    maker.running_seqs = []
    maker.long_context_chunker = LongContextChunker(512)
    chunker = maker.long_context_chunker
    chunker.set_seq(seq)
    for expected in range(512, length, 512):
        assert not chunker.is_last_chunk()
        size, _ = chunker.next_chunk_size()
        maker.update_running_seqs([seq], SimpleNamespace(is_chunk=True, max_q_seqlen=size))
        assert seq.num_history_ids == expected
        assert maker.running_seqs == []
    assert chunker.is_last_chunk()
    # The input builder clears the chunker before submitting the final chunk.
    chunker.clear()
    maker.update_running_seqs([seq], SimpleNamespace(is_chunk=True))
    assert maker.running_seqs == ([] if role == EngineRole.Prefill else [seq])


def test_normal_prefill_can_update_running_while_long_chunker_is_active():
    long_seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    short_seq = _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={})
    model_inputs = _fake_model_inputs()
    maker = _make_policy_maker(long_seq)

    maker.update_running_seqs([short_seq], model_inputs)

    assert maker.running_seqs == [short_seq]
    assert maker.long_context_chunker.enabled()
    assert maker.long_context_chunker.next_step == 0


def test_pd_prefill_advances_long_chunks_without_entering_decode():
    seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    maker = _make_policy_maker(seq)
    maker.config.role = EngineRole.Prefill
    maker.update_running_seqs([seq], SimpleNamespace(is_chunk=True, max_q_seqlen=512))
    assert seq.num_history_ids == 512
    assert maker.running_seqs == []
    maker.update_running_seqs([seq], _fake_model_inputs())
    assert maker.running_seqs == []


def test_scoring_prefill_never_enters_decode_running_set():
    seq = _DummySeq(history_ids=0,
                    token_ids=16,
                    all_multimodals={},
                    input_multimodals={})
    seq.sampling_param.max_new_tokens = 0
    model_inputs = _fake_model_inputs()
    model_inputs.logits_indices = torch.tensor([0])
    maker = _make_policy_maker(seq)

    maker.update_running_seqs([seq], model_inputs)

    assert maker.running_seqs == []


def test_prefill_running_update_filters_by_decode_need_not_logits_metadata():
    long_seq = _DummySeq(history_ids=0, token_ids=1024, all_multimodals={}, input_multimodals={})
    scoring_seq = _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={})
    decode_seq = _DummySeq(history_ids=0, token_ids=16, all_multimodals={}, input_multimodals={})
    scoring_seq.sampling_param.max_new_tokens = 0
    decode_seq.sampling_param.max_new_tokens = 3
    model_inputs = _fake_model_inputs()
    model_inputs.logits_indices = torch.tensor([0])
    maker = _make_policy_maker(long_seq)

    maker.update_running_seqs([scoring_seq, decode_seq], model_inputs)

    assert maker.running_seqs == [decode_seq]


def test_last_long_context_chunk_runs_as_prefill_on_prefill_turn():
    image = _DummyMultiModal(start=600, end=700)
    long_seq = _DummySeq(history_ids=512,
                         token_ids=256,
                         all_multimodals={'image': [image]},
                         input_multimodals={'image': [image]})
    decode_seq = _DummySeq(history_ids=0, token_ids=1, all_multimodals={}, input_multimodals={})
    model_inputs = SimpleNamespace(is_decoding=False,
                                   is_chunk=False,
                                   is_first_chunk=False,
                                   is_last_chunk=False,
                                   is_chunk_multimodal=False)
    maker = _make_policy_maker(long_seq, decode_seq)
    maker._last_forward_kind = 'long_context_chunk'
    maker.engine_strategy = SimpleNamespace(get_prealloc_size=lambda is_prefill: 7)
    reserve_calls = []

    def _reserve_long_context_chunk(seq, chunk_size, prealloc_size=0, is_last_chunk=False):
        reserve_calls.append((seq, chunk_size, prealloc_size, is_last_chunk))
        return True

    maker.scheduler.reserve_long_context_chunk = _reserve_long_context_chunk
    maker.create_model_inputs = lambda seqs, is_prefill: model_inputs
    maker.create_model_inputs_delta_valid_only = lambda: (None, [decode_seq], [])

    forward_inputs = maker._make_forward_inputs(prefill=True)

    assert forward_inputs['inputs'] is model_inputs
    assert model_inputs.is_chunk
    assert model_inputs.is_last_chunk
    assert model_inputs.is_chunk_multimodal
    assert not maker.long_context_chunker.enabled()
    assert reserve_calls == [(long_seq, 256, 7, True)]


def test_do_prefill_default_forces_pending_last_chunk_prefill():
    long_seq = _DummySeq(history_ids=512, token_ids=256, all_multimodals={}, input_multimodals={})
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(role=EngineRole.Decode,
                                   max_prefill_token_num=512,
                                   max_batches=1,
                                   prefill_interval=100)
    maker.scheduler = _FakeScheduler([], num_ready=1, num_running=1)
    maker.long_context_chunker = LongContextChunker(max_prefill_token_num=512)
    maker.long_context_chunker.set_seq(long_seq)
    maker._decode_count = 0

    assert maker.do_prefill_default()


def test_state_checkpoint_copy_plan_is_compact():
    plan = _make_state_checkpoint_copy_plan(((11, 4), (13, 6)))

    assert plan == ((11, 13), (4, 6))
    assert _make_state_checkpoint_copy_plan(()) is None


@pytest.mark.parametrize('scoring', [False, True])
def test_prepare_prefill_cache_inputs_groups_state_restore_and_save_plans(scoring):
    messages = [_state_seq(4, 11), _state_seq(5)]
    for seq in messages:
        seq.logprob_start_pos = 0 if scoring else -1
    events = []

    class _StateCheckpoints:

        def prepare_restore_batch(self, seqs):
            events.append('pin_restores')
            for seq in seqs:
                if seq.prefix_cache.restore.is_selected:
                    seq.prefix_cache.restore.pinned = True
            return CheckpointCopyPlan(state_pairs=((11, 4), ))

        def reserve_prefill_save_batch(self, seqs, steps=None):
            assert not scoring, 'Scoring skips MTP and must not reserve a hybrid checkpoint.'
            assert steps is None
            return CheckpointCopyPlan(state_pairs=((4, 21), ))

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(is_ssm=True, enable_prefix_caching=True)
    maker.state_checkpoints = _StateCheckpoints()
    maker.spec_decoding = True

    cache_inputs = maker._prepare_prefill_cache_inputs(messages)

    assert events == ['pin_restores']
    assert cache_inputs.state_restore_plan == ((11, ), (4, ))
    assert cache_inputs.state_save_plan == (None if scoring else ((4, ), (21, )))


def test_prepare_prefill_cache_inputs_uses_explicit_chunk_end_step():
    seq = _state_seq(4, 11)
    seq.num_history_ids = 128
    reserve_steps = []

    class _StateCheckpoints:

        def prepare_restore_batch(self, seqs):
            return CheckpointCopyPlan(state_pairs=((11, 4), ))

        def reserve_prefill_save_batch(self, seqs, steps=None):
            reserve_steps.extend(steps)
            return CheckpointCopyPlan(state_pairs=((4, 21), ))

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(is_ssm=True, enable_prefix_caching=True)
    maker.state_checkpoints = _StateCheckpoints()
    maker.spec_decoding = False

    cache_inputs = maker._prepare_prefill_cache_inputs([seq], save_steps=(160, ))

    assert reserve_steps == [160]
    assert cache_inputs.state_restore_plan == ((11, ), (4, ))
    assert cache_inputs.state_save_plan == ((4, ), (21, ))


def test_prepare_prefill_cache_inputs_groups_partial_kv_restore_and_save_plans():
    messages = [_state_seq(4, 11), _state_seq(5, 12)]

    class _StateCheckpoints:

        def prepare_restore_batch(self, seqs):
            return CheckpointCopyPlan(
                state_pairs=((11, 4), (12, 5)),
                kv_block_pairs=((70, 20), (70, 21)),
            )

        def reserve_prefill_save_batch(self, seqs, steps=None):
            return CheckpointCopyPlan(
                state_pairs=((4, 21), (5, 22)),
                kv_block_pairs=((20, 80), (21, 81)),
            )

    scheduler = _CopyPlanScheduler()
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(is_ssm=True, enable_prefix_caching=True, block_size=16)
    maker.scheduler = scheduler
    maker.state_checkpoints = _StateCheckpoints()
    maker.spec_decoding = False

    cache_inputs = maker._prepare_prefill_cache_inputs(messages)

    assert torch.equal(cache_inputs.kv_restore_plan, torch.tensor([[70, 70], [20, 21]]))
    assert torch.equal(cache_inputs.kv_save_plan, torch.tensor([[20, 21], [80, 81]]))
    assert cache_inputs.state_restore_plan == ((11, 12), (4, 5))
    assert cache_inputs.state_save_plan == ((4, 5), (21, 22))
    assert np.array_equal(scheduler.calls[0], np.array([70, 20, 70, 21]))
    assert np.array_equal(scheduler.calls[1], np.array([20, 80, 21, 81]))


def test_prepare_prefill_cache_inputs_rejects_mismatched_save_steps():
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(is_ssm=True, enable_prefix_caching=True)

    with pytest.raises(ValueError, match='one entry per prefill sequence'):
        maker._prepare_prefill_cache_inputs([_state_seq(4, 11)], save_steps=())


@pytest.mark.parametrize('replay', [False, True])
@pytest.mark.parametrize('spec', [False, True])
def test_legacy_decode_saves_use_accepted_output_coordinator(replay, spec):
    valid_seqs = [_state_seq(4), _state_seq(5)]

    class _StateCheckpoints:

        def reserve_decode_save_batch(self, seqs, interval):
            raise AssertionError('Legacy save reservation must use the accepted-output coordinator')

    cache_config = SimpleNamespace(
        max_batches=8,
        max_prefill_token_num=512,
        role=EngineRole.Hybrid,
        block_size=64,
        kernel_block_size=64,
        window_size=-1,
        states_shapes=[((1, ), torch.float32)],
        enable_prefix_caching=True,
        prefix_cache_decode_state_interval=16,
        enable_decode_checkpoints=True,
    )
    engine = SimpleNamespace(
        cache_config=cache_config,
        model_config=SimpleNamespace(use_mrope=False,
                                     enable_replayssm=replay),
        engine_config=SimpleNamespace(prefill_interval=None),
        specdecode_config=None,
        dist_config=SimpleNamespace(dp=1),
        misc_config=SimpleNamespace(enable_chunked_prefill=False),
    )
    config = InputsMakerConfig.from_engine(engine)
    assert config.enable_replayssm == replay

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = config
    maker.state_checkpoints = _StateCheckpoints()
    maker.spec_decoding = spec
    delta = SimpleNamespace(max_q_seqlen=1)

    # Legacy row copies now belong to the accepted-output coordinator, not this direct compact path.
    assert config.enable_decode_checkpoints
    assert maker._make_decode_cache_inputs(valid_seqs, delta) is None


@pytest.mark.parametrize(
    ('is_ssm', 'enabled', 'interval', 'spec_decoding', 'max_q_seqlen'),
    [
        (False, True, 16, False, 1),
        (True, False, 16, False, 1),
        (True, True, 0, False, 1),
        (True, True, 16, True, 1),
        (True, True, 16, False, 2),
    ],
)
def test_make_decode_cache_inputs_respects_feature_gates(is_ssm, enabled, interval, spec_decoding,
                                                         max_q_seqlen):

    class _StateCheckpoints:

        def reserve_decode_save_batch(self, seqs, interval):
            raise AssertionError('disabled decode checkpoint path must not reserve state')

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.config = SimpleNamespace(is_ssm=is_ssm,
                                   enable_prefix_caching=enabled,
                                   prefix_cache_decode_state_interval=interval)
    maker.state_checkpoints = _StateCheckpoints()
    maker.spec_decoding = spec_decoding
    delta = SimpleNamespace(max_q_seqlen=max_q_seqlen)

    assert maker._make_decode_cache_inputs([_state_seq(4)], delta) is None


@pytest.mark.parametrize('max_q_seqlen', [1, 4])  # standard decode, then spec/MTP
def test_create_model_inputs_delta_valid_only_matches_one_decode_advance(max_q_seqlen):
    # Regression for #4024. The delta is built from the (stale) scheduler seqs
    # at the current state, then applied after the model-agent's StepInputs has
    # advanced one decode step. So delta.max/sum_kv_seqlen must equal the base
    # kv (num_all_ids of the valid seqs) advanced by EXACTLY one decode step --
    # the invariant the engine uses in ModelInputs.step (model_inputs.py) and
    # get_model_inputs_next_decoding (strategies/ar/model_inputs.py):
    #     max_kv_seqlen += max_q_seqlen
    #     sum_kv_seqlen += num_valid_seqs * max_q_seqlen
    # Parametrizing max_q_seqlen proves the offset is one max_q_seqlen, not the
    # old double (num_all_ids + 2 * max_q_seqlen) nor zero (num_all_ids alone).
    num_all_ids = [100, 250]  # valid seqs' kv at the (stale) build state
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.engine_strategy = SimpleNamespace(get_num_decode_tokens=lambda: max_q_seqlen)
    maker.running_seqs = [
        SimpleNamespace(status=MessageStatus.RUNNING, num_all_ids=num_all_ids[0]),
        SimpleNamespace(status=MessageStatus.RUNNING, num_all_ids=num_all_ids[1]),
        SimpleNamespace(status=MessageStatus.STOPPED, num_all_ids=70),  # dropped
    ]

    output, valid_seqs, invalid_seqs = maker.create_model_inputs_delta_valid_only()

    assert [seq.num_all_ids for seq in valid_seqs] == num_all_ids
    assert len(invalid_seqs) == 1
    # base kv at the (stale) build state + one canonical decode advance
    assert output.max_kv_seqlen == max(num_all_ids) + max_q_seqlen
    assert output.sum_kv_seqlen == sum(num_all_ids) + len(valid_seqs) * max_q_seqlen


def test_normal_prefill_rejects_nonfinal_chunk_before_building_inputs():
    from lmdeploy.pytorch.engine.inputs_maker import _ForwardInputsTask

    task = object.__new__(_ForwardInputsTask)
    with pytest.raises(AssertionError, match='Non-final chunks must use exclusive chunk inputs'):
        task._build_prefill_inputs([SimpleNamespace(kv_token_limit=64)])


@pytest.mark.parametrize('with_peer', [False, True])
def test_resumed_chunked_prefill_reindexes_old_decode_row_before_reactivation(with_peer):
    from lmdeploy.pytorch.engine.inputs_maker import _ForwardInputsTask

    seq = _DummySeq(0, 900, {}, {})
    seq.status = MessageStatus.READY  # Admission has not reactivated the new turn yet.
    seq.kv_token_limit = 512
    peer = SimpleNamespace(status=MessageStatus.RUNNING, num_all_ids=40)
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = _make_inputs_maker_config()
    maker.scheduler = _FakeScheduler([seq])
    maker.engine_strategy = SimpleNamespace(get_prealloc_size=lambda _: 0, get_num_decode_tokens=lambda: 4)
    maker.model_agent_strategy = _FakeModelAgentStrategy()
    maker.long_context_chunker = LongContextChunker(512)
    maker.running_seqs = [seq, peer] if with_peer else [seq]
    maker.create_model_inputs_long_context = lambda *args: SimpleNamespace(is_chunk=True, max_q_seqlen=512)
    maker.create_model_inputs = lambda *args: _fake_model_inputs()
    maker._prepare_prefill_cache_inputs = lambda *args, **kwargs: None
    task = _ForwardInputsTask(maker, prefill=True, enable_empty=False)

    first = task._schedule_prefill()
    # The worker must drop the old row too; host-side de-duplication is insufficient.
    assert first.delta is not None
    assert first.delta.indice_cpu.tolist() == ([1] if with_peer else [])
    assert maker.running_seqs == ([peer] if with_peer else [])

    seq.status = MessageStatus.RUNNING
    maker.update_running_seqs([seq], first.inputs)
    seq.num_token_ids = 900 - seq.num_history_ids
    final = task._build_active_chunk()
    maker.update_running_seqs([seq], final.inputs)
    assert maker.running_seqs == ([peer, seq] if with_peer else [seq])
@pytest.mark.parametrize('history,end,budget,span,shift,expected_e,expected_c', [
    (0, 200, 200, (120, 180), 0, 200, 192),
    (0, 200, 200, (180, 200), 0, 200, 128),
    (0, 150, 150, (128, 140), 1, 150, 64),
    (0, 200, 160, (128, 180), 1, 127, 64),
    (8, 200, 192, (128, 180), 1, 192, 192),
])
def test_compact_checkpoint_export_keeps_multimodal_and_shifted_dependencies_whole(
        history, end, budget, span, shift, expected_e, expected_c):
    multimodals = {'image': [_DummyMultiModal(*span)]}
    seq = _DummySeq(history, end - history, multimodals, multimodals)
    seq.input_end_pos = end
    seq.prefill_input_shift = shift
    seq._seq_meta.enable_prefix_caching = True
    seq._seq_meta.prefill_save_alignment = 64
    seq._seq_meta.compact_prefill_checkpoint_stride = 64
    plan = plan_long_context_chunk(seq, budget)
    assert (plan.chunk_end, plan.checkpoint_step) == (expected_e, expected_c)
    assert not span[0] - shift < plan.chunk_end < span[1]
    assert not span[0] - shift < plan.checkpoint_step < span[1]
    assert all(data.end <= plan.chunk_end for spans in (plan.multimodals or {}).values() for data in spans)


def test_interleaved_turn_preserves_decode_and_releases_idle_budget():
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(role=EngineRole.Hybrid, interleaved_prefill_tokens=256,
                                   max_prefill_token_num=512, prefill_interval=16, max_batches=32)
    seq = SimpleNamespace(status=MessageStatus.RUNNING)
    maker.running_seqs = [seq]
    maker.scheduler = SimpleNamespace(has_waiting=lambda: True, waiting=[SimpleNamespace(num_token_ids=512)])
    maker.long_context_chunker = LongContextChunker(512)
    maker._decode_count = 0
    maker._decode_turn_pending = True
    assert maker.busy_prefill_budget() == 256
    assert not maker.do_prefill_default()
    maker._decode_turn_pending = False
    assert maker.do_prefill_default()
    seq.status = MessageStatus.STOPPED
    maker._decode_turn_pending = True
    assert maker.busy_prefill_budget() is None
    assert maker.do_prefill_default()


def test_busy_dp_admission_uses_shared_phase_and_bounds_local_deferral():
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(role=EngineRole.Hybrid, interleaved_prefill_tokens=256,
                                   max_prefill_token_num=512, dp_prefill_period=4)
    seq = SimpleNamespace(status=MessageStatus.RUNNING)
    maker.running_seqs = [seq]
    maker._deferred_prefill_rounds = 1
    maker._decode_turn_pending = True  # An aligned DP turn overrides local protection.
    for step, expected_protection in [(7, True), (8, False), (9, True)]:
        maker._next_dp_round = step
        assert maker.protect_decode_turn() == expected_protection
    maker._deferred_prefill_rounds = 4
    assert not maker.protect_decode_turn()
    maker._deferred_prefill_rounds = 0
    seq.status = MessageStatus.STOPPED
    assert not maker.protect_decode_turn()


def test_interleaved_accounting_tracks_submitted_work_and_worker_feedback():
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(dp_prefill_period=2)
    maker.scheduler = SimpleNamespace(has_waiting=lambda: True)
    maker._decode_count = 0
    maker._decode_turn_pending = False
    maker._deferred_prefill_rounds = 0
    maker.observe_dp_round(41, [object()])
    assert maker._next_dp_round == 43
    maker._last_forward_kind = 'long_context_chunk'
    maker._record_interleaved_dispatch(SimpleNamespace(is_dummy=False))
    assert (maker._decode_turn_pending, maker._next_dp_round) == (True, 44)
    maker._last_forward_kind = 'decode'
    maker._record_interleaved_dispatch(SimpleNamespace(is_dummy=True))
    assert (maker._decode_turn_pending, maker._next_dp_round) == (True, None)
    maker._last_forward_kind = None
    maker._record_interleaved_dispatch(None)  # connector-only poll
    assert (maker._decode_turn_pending, maker._next_dp_round) == (True, None)
    assert maker._decode_count == 0
    maker.observe_dp_round(43)
    maker._last_forward_kind = 'decode'
    maker._record_interleaved_dispatch(None)  # real decode delta
    assert (maker._decode_turn_pending, maker._deferred_prefill_rounds, maker._next_dp_round) == (False, 1, 45)
    assert maker._decode_count == 1
    maker.observe_dp_round(48)
    assert maker._next_dp_round == 49


@pytest.mark.parametrize('peer_did_work', [False, True])
def test_dp_feedback_across_prefetched_poll_and_idle_peer(peer_did_work):
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.update_running_seqs = Mock()
    loop = EngineLoop.__new__(EngineLoop)
    loop.config = SimpleNamespace(role=EngineRole.Hybrid)
    loop.inputs_maker = maker
    loop.scheduler = Mock()
    loop.state_checkpoints = Mock()
    loop.executor = Mock()
    row = SimpleNamespace(ssm_checkpoint_state_ids=None)
    real = dict(inputs=None, delta=row, cache_inputs=None)
    poll = dict(inputs=None, delta=None, cache_inputs=None)
    poll_round = 40 + int(peer_did_work)
    loop._prefetch_next_inputs = AsyncMock(side_effect=[(poll, []), (real, [row]), (None, None)])
    loop.executor.get_output_async = AsyncMock(side_effect=[
        BatchedOutputs(None, None, dp_schedule_round=r) for r in (40, poll_round, 46)
    ])
    current = asyncio.run(loop._main_loop_get_outputs([row], real))
    assert maker._next_dp_round is None
    current = asyncio.run(loop._main_loop_get_outputs(current[1], current[0]))
    assert maker._next_dp_round == poll_round + 2
    asyncio.run(loop._main_loop_get_outputs(current[1], current[0]))
    assert maker._next_dp_round == 47

    loop.has_runable_event = SimpleNamespace(has_unfinished=lambda: False, wait=AsyncMock())
    loop._prefill_stall = (1.0, 5.0)
    loop._sleep_requested = False
    maker.send_next_inputs = AsyncMock(return_value=(None, None))
    asyncio.run(loop._main_loop_try_send_next_inputs())
    assert maker._next_dp_round is None
    assert loop._prefill_stall is None


def test_do_prefill_default_ssm_prefix_cache_prevents_decode_starvation():
    def _make_maker(*, is_ssm: bool, enable_pc: bool, num_running: int, num_ready: int = 0,
                    num_waiting: int = 1, max_batches: int = 64, prefill_interval: int = 16,
                    waiting_tokens: int = 65536, spec_decoding: bool = False,
                    internal_stride: int = 64):
        maker = InputsMakerAsync.__new__(InputsMakerAsync)
        maker.compact_state_manager = None
        maker.spec_decoding = spec_decoding
        maker.config = SimpleNamespace(
            role=EngineRole.Hybrid,
            max_prefill_token_num=8192,
            max_batches=max_batches,
            prefill_interval=prefill_interval,
            is_ssm=is_ssm,
            enable_prefix_caching=enable_pc,
            internal_prefill_checkpoint_stride=internal_stride,
            interleaved_prefill_tokens=0,
        )
        maker.scheduler = _FakeScheduler(
            [],
            waiting=[SimpleNamespace(num_token_ids=waiting_tokens) for _ in range(num_waiting)],
            num_ready=num_ready,
            num_running=num_running,
        )
        maker.long_context_chunker = LongContextChunker(max_prefill_token_num=8192)
        maker._decode_count = 0
        return maker

    # 1. Idle server and low-batch ramp-up (num_active < min(16, max_batches * 0.5)) admit immediately.
    assert _make_maker(is_ssm=True, enable_pc=True, num_running=0).do_prefill_default() is True
    assert _make_maker(is_ssm=True, enable_pc=True, num_running=15, max_batches=64).do_prefill_default() is True
    assert _make_maker(is_ssm=True, enable_pc=True, num_running=3, max_batches=8).do_prefill_default() is True

    # 2. Burst waiting queue (num_waiting >= max(8, int(max_batches * 0.25))) drains immediately even at high C.
    burst_64 = _make_maker(is_ssm=True, enable_pc=True, num_running=32, num_waiting=16, max_batches=64)
    assert burst_64.do_prefill_default() is True
    burst_16 = _make_maker(is_ssm=True, enable_pc=True, num_running=16, num_waiting=8, max_batches=16)
    assert burst_16.do_prefill_default() is True

    # 3. Steady-state AR (num_active >= min(16, max_batches*0.5), num_waiting < burst) waits full prefill_interval,
    #    ignoring huge raw pre-trie waiting token_count.
    steady_ar = _make_maker(is_ssm=True, enable_pc=True, num_running=16, num_waiting=15, max_batches=64,
                            prefill_interval=6, spec_decoding=False)
    for expected_count in range(1, 7):
        assert steady_ar.do_prefill_default() is False
        assert steady_ar._decode_count == expected_count
    assert steady_ar.do_prefill_default() is True

    # 4. Steady-state speculative decoding uses spec-aware eff_interval = max(2, prefill_interval // 4).
    steady_spec = _make_maker(is_ssm=True, enable_pc=True, num_running=32, num_waiting=4, max_batches=64,
                              prefill_interval=16, spec_decoding=True)
    for expected_count in range(1, 5):
        assert steady_spec.do_prefill_default() is False
        assert steady_spec._decode_count == expected_count
    assert steady_spec.do_prefill_default() is True

    # Floor at 2 when prefill_interval // 4 < 2.
    steady_spec_floor = _make_maker(is_ssm=True, enable_pc=True, num_running=32, num_waiting=4, max_batches=64,
                                    prefill_interval=4, spec_decoding=True)
    for expected_count in range(1, 3):
        assert steady_spec_floor.do_prefill_default() is False
        assert steady_spec_floor._decode_count == expected_count
    assert steady_spec_floor.do_prefill_default() is True

    # Small max_batches (8 -> threshold 4) protects decode once num_active >= 4.
    small_batch = _make_maker(is_ssm=True, enable_pc=True, num_running=4, num_waiting=1, max_batches=8,
                              prefill_interval=4, spec_decoding=False)
    assert small_batch.do_prefill_default() is False

    # 5. Non-V4.1 SSM (internal_prefill_checkpoint_stride=0) or prefix-caching OFF preserves legacy behavior.
    assert _make_maker(is_ssm=True, enable_pc=True, num_running=32, internal_stride=0).do_prefill_default() is True
    assert _make_maker(is_ssm=False, enable_pc=True, num_running=32, internal_stride=0).do_prefill_default() is True
    assert _make_maker(is_ssm=True, enable_pc=False, num_running=32, internal_stride=64).do_prefill_default() is True

    # 6. InputsMakerConfig.from_engine plumbs cache_config.internal_prefill_checkpoint_stride.
    fake_engine = SimpleNamespace(
        specdecode_config=None,
        cache_config=SimpleNamespace(
            max_batches=64,
            max_prefill_token_num=8192,
            role=EngineRole.Hybrid,
            block_size=64,
            kernel_block_size=64,
            window_size=-1,
            enable_prefix_caching=True,
            prefix_cache_decode_state_interval=0,
            states_shapes=[(1, 2)],
            enable_decode_checkpoints=False,
            requires_single_prefill=False,
            internal_prefill_checkpoint_stride=64,
        ),
        model_config=SimpleNamespace(use_mrope=False, enable_replayssm=False),
        dist_config=SimpleNamespace(dp=1),
        misc_config=SimpleNamespace(enable_chunked_prefill=False),
        engine_config=SimpleNamespace(prefill_interval=16),
    )
    cfg_v41 = InputsMakerConfig.from_engine(fake_engine)
    assert cfg_v41.internal_prefill_checkpoint_stride == 64
    delattr(fake_engine.cache_config, 'internal_prefill_checkpoint_stride')
    cfg_other = InputsMakerConfig.from_engine(fake_engine)
    assert cfg_other.internal_prefill_checkpoint_stride == 0


def test_prepare_prefill_cache_inputs_emits_internal_save_plan_and_tensors():
    seq_int = _state_seq(1)
    seq_int._seq_meta = SequenceMeta(block_size=64, enable_prefix_caching=True, internal_prefill_checkpoint_stride=64)
    seq_int.prefix_cache.pending_save.reserve(101, 256, SimpleNamespace())
    seq_int.logprob_start_pos = -1

    seq_none = _state_seq(2)
    seq_none._seq_meta = SequenceMeta(block_size=64, enable_prefix_caching=True, internal_prefill_checkpoint_stride=64)
    seq_none.logprob_start_pos = -1

    seq_exact = _state_seq(3)
    seq_exact._seq_meta = SequenceMeta(block_size=64, enable_prefix_caching=True, internal_prefill_checkpoint_stride=64)
    seq_exact.prefix_cache.pending_save.reserve(103, 128, SimpleNamespace())
    seq_exact.logprob_start_pos = -1

    class _FakeStateCkpts:
        def prepare_restore_batch(self, msgs):
            return CheckpointCopyPlan()

        def reserve_prefill_save_batch(self, msgs, steps=None):
            return CheckpointCopyPlan(state_pairs=((1, 101), (3, 103)))

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.compact_state_manager = None
    maker.spec_decoding = False
    maker.config = SimpleNamespace(is_ssm=True, enable_prefix_caching=True)
    maker.state_checkpoints = _FakeStateCkpts()
    maker.scheduler = SimpleNamespace(cache_config=SimpleNamespace(num_store_state_caches=0))

    mi = SimpleNamespace(
        seq_length=torch.tensor([300, 40, 128], dtype=torch.long),
        history_lengths=torch.tensor([0, 0, 0], dtype=torch.long),
        state_save_dst_slots=None,
        state_save_offsets=None,
    )
    ci = maker._prepare_prefill_cache_inputs([seq_int, seq_none, seq_exact], save_steps=(256, 0, 128), model_inputs=mi)
    assert ci is not None
    assert ci.state_save_plan == ((1, 3), (101, 103))
    assert ci.state_save_end_offsets == (44, 0)
    assert mi.state_save_dst_slots.tolist() == [101, -1, -1]
    assert mi.state_save_offsets.tolist() == [256, 0, 0]

    # Exact-end-only batches leave internal save tensors and state_save_end_offsets as None.
    mi_exact = SimpleNamespace(
        seq_length=torch.tensor([128], dtype=torch.long),
        history_lengths=torch.tensor([0], dtype=torch.long),
        state_save_dst_slots=None,
        state_save_offsets=None,
    )
    maker.state_checkpoints.reserve_prefill_save_batch = lambda msgs, steps=None: CheckpointCopyPlan(
        state_pairs=((3, 103),)
    )
    ci_exact = maker._prepare_prefill_cache_inputs([seq_exact], save_steps=(128,), model_inputs=mi_exact)
    assert ci_exact.state_save_plan == ((3,), (103,))
    assert ci_exact.state_save_end_offsets is None
    assert mi_exact.state_save_dst_slots is None and mi_exact.state_save_offsets is None

    # Opus P2-2: mismatch between pending internal saves and state_save_plan length must raise loudly.
    maker.state_checkpoints.reserve_prefill_save_batch = lambda msgs, steps=None: CheckpointCopyPlan(
        state_pairs=((1, 101),)
    )
    mi_mismatch = SimpleNamespace(
        seq_length=torch.tensor([300, 40, 128], dtype=torch.long),
        history_lengths=torch.tensor([0, 0, 0], dtype=torch.long),
        state_save_dst_slots=None,
        state_save_offsets=None,
    )
    with pytest.raises(ValueError, match='plan length mismatch'):
        maker._prepare_prefill_cache_inputs([seq_int, seq_none, seq_exact], save_steps=(256, 0, 128),
                                            model_inputs=mi_mismatch)


def test_internal_prefill_checkpoint_max_tail_configures_long_context_cut():
    """Neon P2-3: SequenceMeta.internal_prefill_checkpoint_max_tail replaces hardcoded 128."""

    def _mk_seq(num_tokens: int, *, alignment: int, stride: int, max_tail: int | None = None):
        seq = _DummySeq(0, num_tokens, {}, {})
        seq.input_end_pos = num_tokens
        seq.is_prefix_cache_boundary_safe = lambda _step: True
        seq._seq_meta.enable_prefix_caching = True
        seq._seq_meta.prefill_save_alignment = alignment
        seq._seq_meta.internal_prefill_checkpoint_stride = stride
        if max_tail is not None:
            seq._seq_meta.internal_prefill_checkpoint_max_tail = max_tail
        return seq

    # Prompt length 320 with alignment=64 -> save boundary step=256, tail=64.
    seq_default = _mk_seq(320, alignment=64, stride=64)
    assert seq_default._seq_meta.internal_prefill_checkpoint_max_tail == 128
    assert get_long_context_chunk_limit(seq_default, 1024) == 1024
    plan_default = plan_long_context_chunk(seq_default, get_long_context_chunk_limit(seq_default, 1024))
    assert plan_default.chunk_end == 320 and plan_default.checkpoint_step == 256

    # Tightening max_tail to 64 forces a legacy cut at step=256 because tail (64) is not < 64.
    seq_tight = _mk_seq(320, alignment=64, stride=64, max_tail=64)
    assert get_long_context_chunk_limit(seq_tight, 1024) == 256
    plan_tight = plan_long_context_chunk(seq_tight, get_long_context_chunk_limit(seq_tight, 1024))
    assert plan_tight.chunk_end == 256 and plan_tight.checkpoint_step == 256

    # Expanding max_tail to 256 permits a 192-token tail past step=256 (end=448, alignment=256).
    seq_wide = _mk_seq(448, alignment=256, stride=64, max_tail=256)
    assert get_long_context_chunk_limit(seq_wide, 1024) == 1024
    plan_wide = plan_long_context_chunk(seq_wide, get_long_context_chunk_limit(seq_wide, 1024))
    assert plan_wide.chunk_end == 448 and plan_wide.checkpoint_step == 256
