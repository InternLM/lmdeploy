# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import asyncio
import logging
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch

from lmdeploy.cli.serve import SubCliServe
from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.config import CacheConfig, DistConfig, MiscConfig, ModelConfig, SchedulerConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.executor import build_executor
from lmdeploy.pytorch.engine.executor.base_worker import WorkerWrapperBase
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig, _ForwardInputsTask
from lmdeploy.pytorch.engine.model_agent import agent as agent_module
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, BatchedOutputs
from lmdeploy.pytorch.engine.model_agent.dp_utils import DPForwardMeta, GatheredDPForwardMeta
from lmdeploy.pytorch.messages import MessageStatus, SequenceMeta
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.engine import AREngineStrategy
from lmdeploy.pytorch.strategies.ar.model_agent import ARModelAgentStrategy
from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy


def test_api_server_flags(monkeypatch):
    parser = argparse.ArgumentParser()
    monkeypatch.setattr(SubCliServe, 'subparsers', parser.add_subparsers())
    SubCliServe.add_parser_api_server()
    base = ['api_server', 'model', '--backend', 'pytorch', '--dp', '8', '--ep', '8', '--max-batch-size', '4']
    args = parser.parse_args(base)
    defaults = PytorchEngineConfig()
    assert args.enable_prefill_delayer is defaults.enable_prefill_delayer is False
    assert args.prefill_delayer_max_delay_passes == defaults.prefill_delayer_max_delay_passes == 6
    assert args.prefill_delayer_min_trigger_ranks is defaults.prefill_delayer_min_trigger_ranks is None
    assert args.prefill_delayer_token_usage_low_watermark is defaults.prefill_delayer_token_usage_low_watermark is None
    assert args.prefill_delayer_queue_min_ratio is defaults.prefill_delayer_queue_min_ratio is None

    launch = Mock()
    monkeypatch.setitem(sys.modules, 'lmdeploy.serve.openai.launch_server', SimpleNamespace(launch_server=launch))
    monkeypatch.setattr('lmdeploy.cli.serve.get_chat_template', lambda *args: None)
    args = parser.parse_args(base + [
        '--enable-prefill-delayer', '--prefill-delayer-max-delay-passes', '7',
        '--prefill-delayer-token-usage-low-watermark', '0.4', '--prefill-delayer-min-trigger-ranks', '2',
        '--prefill-delayer-queue-min-ratio', '0.5'])
    args.run(args)
    config = launch.call_args.kwargs['backend_config']
    assert config.enable_prefill_delayer is True
    assert config.prefill_delayer_max_delay_passes == 7
    assert config.prefill_delayer_token_usage_low_watermark == 0.4
    assert config.prefill_delayer_min_trigger_ranks == 2
    assert config.prefill_delayer_queue_min_ratio == 0.5


@pytest.mark.parametrize('field', ['prefill_delayer_max_delay_passes', 'prefill_delayer_min_trigger_ranks'])
@pytest.mark.parametrize('value', [0, -1, 1.5, True, False, '1'])
def test_invalid_integer(field, value):
    with pytest.raises(ValueError, match=field):
        PytorchEngineConfig(**{field: value})


@pytest.mark.parametrize('field', ['prefill_delayer_token_usage_low_watermark', 'prefill_delayer_queue_min_ratio'])
@pytest.mark.parametrize('value', [-0.1, 1.1, float('nan'), float('inf'), -float('inf'), True, False, '0.5'])
def test_invalid_fraction(field, value):
    with pytest.raises(ValueError, match=field):
        PytorchEngineConfig(**{field: value})


def test_delayer_boundaries():
    with pytest.raises(ValueError, match='prefill_delayer_queue_min_ratio'):
        PytorchEngineConfig(prefill_delayer_queue_min_ratio=0)
    with pytest.raises(ValueError, match='prefill_delayer_max_delay_passes'):
        PytorchEngineConfig(prefill_delayer_max_delay_passes=None)
    for low in (0.0, 1.0):
        PytorchEngineConfig(prefill_delayer_token_usage_low_watermark=low, prefill_delayer_queue_min_ratio=1,
                            prefill_delayer_max_delay_passes=1, prefill_delayer_min_trigger_ranks=1)


def test_executor_rejects_dllm_before_worker_launch(monkeypatch):
    monkeypatch.setattr(ModelConfig, 'from_pretrained', Mock(return_value=SimpleNamespace(model_paradigm='dllm')))
    monkeypatch.setattr('lmdeploy.pytorch.envs.interleaved_prefill_tokens', 0)
    cache = CacheConfig(max_batches=4, block_size=16, num_cpu_blocks=0, num_gpu_blocks=64)
    with pytest.raises(ValueError, match='enable_prefill_delayer'):
        build_executor('model', cache, None, DistConfig(dp=2, ep=2), MiscConfig(enable_prefill_delayer=True))


@pytest.fixture
def make_maker(request):
    """Use real scheduling and paged KV accounting with a CPU-only executor."""
    def make(**kwargs):
        dp = kwargs.pop('dp', 8)
        role = kwargs.pop('role', EngineRole.Hybrid)
        cache = CacheConfig(max_batches=4, block_size=16, num_cpu_blocks=0, num_gpu_blocks=64,
                            max_prefill_token_num=32)
        sched = SchedulerConfig(max_batches=cache.max_batches, max_session_len=512)
        scheduler = Scheduler(sched, cache, seq_meta=SequenceMeta(cache.block_size, strategy=ARSequenceStrategy()))
        request.addfinalizer(scheduler.shutdown)
        config = InputsMakerConfig(max_batches=cache.max_batches, max_prefill_token_num=cache.max_prefill_token_num,
                                   role=role, block_size=cache.block_size,
                                   kernel_block_size=cache.block_size,
                                   window_size=-1, enable_prefix_caching=False, prefix_cache_decode_state_interval=0,
                                   dp=dp, **kwargs)
        return InputsMakerAsync(SimpleNamespace(device_type='cpu', forward_async=AsyncMock()), scheduler,
                                scheduler.state_checkpoints, SimpleNamespace(num_adapters=lambda: 0),
                                AREngineStrategy(sched, cache), ARSamplingStrategy(0), ARModelAgentStrategy(), config)
    return make


def _submit(maker):
    payload, rows = asyncio.run(maker.send_next_inputs())
    maker.scheduler.activate_seqs(rows)
    maker.update_running_seqs(rows, payload['inputs'])
    return payload


def _start_decode(maker, count=1):
    for i in range(count):
        maker.scheduler.add_session(i).add_sequence([i])
    _submit(maker)
    assert len(maker.running_seqs) == count


def test_period_without_interleaving(make_maker):
    maker = make_maker(dp_prefill_period=4, interleaved_prefill_tokens=0)
    _start_decode(maker)
    maker.scheduler.add_session(1).add_sequence([1])
    maker.observe_dp_round(4)
    assert maker.busy_prefill_budget() is None
    for i in range(3):
        assert maker.protect_decode_turn()
        assert _submit(maker)['delta'] is not None
        assert (maker._next_dp_round, maker._deferred_prefill_rounds) == (6 + i, i + 1)
    assert not maker.protect_decode_turn()
    assert _submit(maker)['inputs'] is not None
    assert (maker._next_dp_round, maker._deferred_prefill_rounds) == (9, 0)

    # Above half capacity, the normal interval policy counts an aligned decode once.
    maker.scheduler.add_session(2).add_sequence([2])
    maker.observe_dp_round(11)
    assert _submit(maker)['delta'] is not None
    assert maker._decode_count == 1
    maker.running_seqs = [SimpleNamespace(status=MessageStatus.STOPPED)]
    assert not maker.protect_decode_turn()


@pytest.mark.parametrize('spec,block,micro', [(False, False, False), (True, False, True), (True, True, True)])
@pytest.mark.parametrize('dummy,sleeping', [(False, False), (True, False), (False, True)])
def test_delayer_schema_and_masking(spec, block, micro, dummy, sleeping):
    flags = dict(is_spec_enabled=spec, is_block_spec_enabled=block, is_microbatch_enabled=micro)
    row = DPForwardMeta(True, dummy, 3, sleeping, 1, 7, has_waiting_prefill=True, must_prefill=True)
    names = DPForwardMeta.field_names(**flags)
    values = row.values(**flags)
    assert len(values) == len(names) == 6 + spec + block + micro
    assert values == row.values(**flags, is_prefill_delayer_enabled=False)
    baseline = GatheredDPForwardMeta.from_values(torch.tensor([values]), **flags)
    assert baseline.has_waiting_prefill is baseline.must_prefill is None

    flags['is_prefill_delayer_enabled'] = True
    signal = int(not dummy and not sleeping)
    assert DPForwardMeta.field_names(**flags) == names + ('has_waiting_prefill', 'must_prefill')
    assert row.values(**flags) == values + [signal, signal]
    result = GatheredDPForwardMeta.from_values(torch.tensor([row.values(**flags)]), **flags)
    assert result.has_waiting_prefill.tolist() == result.must_prefill.tolist() == [signal]


def _workers(dp=8, attn_tp=1, threshold=None):
    workers = []
    for rank in range(dp * attn_tp):
        worker = BaseModelAgent.__new__(BaseModelAgent)
        worker.rank = rank
        worker.dist_config = DistConfig(dp=dp, tp=dp * attn_tp)
        worker.dist_ctx = SimpleNamespace(cpu_group=None)
        worker.misc_config = MiscConfig(enable_prefill_delayer=True, prefill_delayer_min_trigger_ranks=threshold)
        worker._init_dp_schedule()
        worker._out_que = asyncio.Queue()
        worker.state = SimpleNamespace(is_sleeping=False)
        worker.enable_microbatch = False
        worker.spec_agent = SimpleNamespace(is_enabled=lambda: False, get_proposal_method=lambda: None,
                                            get_padding_batch_size=lambda size: size, packed_verification=None)
        worker.patched_model = SimpleNamespace(get_meta=SimpleNamespace, update_inputs=lambda inputs: inputs)
        workers.append(worker)
    return workers


def _group_step(workers, payloads):
    """Run every worker's real metadata path.

    Only the collective transport and CUDA event are mocked.
    """
    rows = []
    buffers = []

    def gather(output, local, group, async_op):
        assert async_op and local.device.type == 'cpu'
        rows.append(local)
        buffers.append(output)
        if len(rows) == len(workers):
            gathered = torch.cat(rows)
            for buffer in buffers:
                buffer.copy_(gathered)
        return SimpleNamespace(is_completed=lambda: len(rows) == len(workers), wait=lambda: None)

    async def step(worker):
        payload = payloads[worker.rank // worker.dist_config.attn_tp]
        model_inputs = payload.get('inputs')
        one = torch.ones(1, dtype=torch.long)
        inputs = SimpleNamespace(is_decoding=model_inputs is None or model_inputs.is_decoding,
                                 is_dummy=payload.get('dummy', False), is_chunk=False, logits_indices=None,
                                 input_ids=one, seq_length=one, max_kv_seqlen=1,
                                 build_dp_meta=Mock(), dp_meta=SimpleNamespace())
        await worker._prepare_dp_v1(inputs, dp_has_waiting_prefill=payload.get('dp_has_waiting_prefill', False),
                                    dp_must_prefill=payload.get('dp_must_prefill', False))
        worker._push_output(BatchedOutputs.connector_only(None))
        output, _ = worker._out_que.get_nowait()
        return output.to_cpu().to_numpy().to_tensor()

    async def run():
        return await asyncio.wait_for(asyncio.gather(*(step(w) for w in workers)), timeout=5)

    with patch('torch.distributed.all_gather_into_tensor', gather), patch('torch.cuda.Event', Mock):
        outputs = asyncio.run(run())
    assert len(rows) == len(workers)
    assert len({(o.dp_schedule_round, o.dp_prefill_target_round) for o in outputs}) == 1
    return outputs[0]


@pytest.mark.parametrize('dp,attn_tp,threshold', [(8, 1, 8), (8, 1, 3), (4, 2, 3)])
def test_early_trigger_counts_engines_and_skips_inflight_step(dp, attn_tp, threshold, monkeypatch, caplog):
    monkeypatch.setattr(agent_module._envs, 'dp_prefill_period', 0)
    monkeypatch.setattr(agent_module, 'logger', logging.getLogger(__name__))
    caplog.set_level(logging.DEBUG, logger=__name__)
    workers = _workers(dp, attn_tp, threshold)
    waiting = dict(dp_has_waiting_prefill=True)
    payloads = [waiting] * (threshold - 1) + [{}] * (dp - threshold + 1)
    assert _group_step(workers, payloads).dp_prefill_target_round == 0
    payloads[threshold - 1] = waiting
    out = _group_step(workers, payloads)
    assert (out.dp_schedule_round, out.dp_prefill_target_round) == (2, 4)
    assert f'waiting_ranks={threshold} any_must=False target_round=4' in caplog.text
    urgent = dict(waiting, dp_must_prefill=True)
    assert _group_step(workers, [urgent] * dp).dp_prefill_target_round == 4
    # A prefill anywhere ends the decode streak and prevents re-arming on the target.
    payloads = [urgent] * (dp - 1) + [dict(inputs=SimpleNamespace(is_decoding=False))]
    assert _group_step(workers, payloads).dp_prefill_target_round == 4
    assert all(w._dp_pure_decode_rounds == 0 for w in workers)


def test_idle_workers_share_round_but_do_not_trigger():
    workers = _workers(dp=4)
    workers[0].state.is_sleeping = True
    dummy = dict(dummy=True, dp_has_waiting_prefill=True, dp_must_prefill=True)
    assert _group_step(workers, [dummy] * 4).dp_schedule_round == 0
    out = _group_step(workers, [dict(dummy, dummy=False), dummy, {}, {}])
    assert (out.dp_schedule_round, out.dp_prefill_target_round) == (1, 0)
    out = _group_step(workers, [dummy, dummy, dict(dummy, dummy=False), {}])
    assert (out.dp_schedule_round, out.dp_prefill_target_round) == (2, 4)
    out = _group_step(workers, [dummy] * 4)
    assert (out.dp_schedule_round, out.dp_prefill_target_round) == (2, 4)
    assert not _workers(dp=1)[0]._prefill_delayer_enabled


def test_reset_and_sleep_drop_target_without_rewinding_clock(monkeypatch):
    worker = _workers(dp=2)[0]
    worker._dp_schedule_round = 10
    worker._dp_prefill_target_round = 12
    worker.strategy_factory = Mock()
    worker.spec_agent = Mock(get_model=Mock(return_value=None))
    worker.reset_runtime_state()
    assert worker._dp_prefill_target_round == 0

    worker._dp_prefill_target_round = 12
    worker.state.to_sleep = asyncio.Event()
    worker.state.to_sleep.set()
    worker.memdecode_agent = worker.pd_runtime = None
    worker.shutdown_kv_connector = worker.reset_graph_runner = Mock()
    worker._advance_rl_store_weight_version = Mock()
    worker.patched_model = Mock()
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    asyncio.run(worker.sleep())
    assert (worker._dp_schedule_round, worker._dp_prefill_target_round) == (10, 0)


@pytest.mark.parametrize('budget', [0, 16])
def test_six_pass_timeout_with_worker_feedback(make_maker, budget):
    maker = make_maker(enable_prefill_delayer=True, prefill_delayer_max_delay_passes=6,
                       interleaved_prefill_tokens=budget, dp_prefill_period=4)
    _start_decode(maker)
    workers = _workers()
    maker.observe_dp_round(0, target_round=0)

    # Repeat with the last target still echoed by workers. It has already
    # been served and must not force the next request to fire early.
    for start in (0, 7):
        maker.scheduler.add_session(start + 1).add_sequence([1])
        for i in range(6):
            assert maker._deferred_prefill_rounds == i
            assert maker.protect_decode_turn()
            payload = _submit(maker)
            assert payload['inputs'] is None and payload['delta'] is not None
            assert payload['dp_has_waiting_prefill'] is True
            assert payload['dp_must_prefill'] is (i >= 4)
            assert maker._deferred_prefill_rounds == i + 1
            out = _group_step(workers, [payload] + [{}] * 7)
            assert out.dp_schedule_round == start + i + 1
            assert out.dp_prefill_target_round == (start + 7 if i >= 4 else start)
            maker.observe_dp_round(out.dp_schedule_round, target_round=out.dp_prefill_target_round)
        assert maker._next_dp_round == start + 7
        assert maker._delayer_should_release()
        payload = _submit(maker)
        assert payload['inputs'] is not None
        assert not payload['dp_must_prefill']
        assert maker._deferred_prefill_rounds == maker._decode_count == 0
        out = _group_step(workers, [payload] + [{}] * 7)
        maker.observe_dp_round(out.dp_schedule_round, target_round=out.dp_prefill_target_round)


def test_zero_and_one_prefetch_land_together(make_maker):
    workers = _workers()
    makers = [make_maker(enable_prefill_delayer=True) for _ in workers]
    for maker in makers:
        _start_decode(maker)
        maker.scheduler.add_session(1).add_sequence([1])
        maker.observe_dp_round(0)

    first = [_submit(maker) for maker in makers]
    # Odd ranks queue R+1 before receiving R's result. Even ranks wait for R.
    queued = [_submit(maker) if i % 2 else None for i, maker in enumerate(makers)]
    out = _group_step(workers, first)
    assert (out.dp_schedule_round, out.dp_prefill_target_round) == (1, 3)
    second = []
    for maker, prefetched in zip(makers, queued, strict=True):
        running = maker.running_seqs if prefetched else None
        maker.observe_dp_round(out.dp_schedule_round, running, target_round=out.dp_prefill_target_round)
        assert maker._next_dp_round == (3 if prefetched else 2)
        second.append(prefetched or _submit(maker))
        assert maker._delayer_should_release()
    assert all(payload['delta'] is not None for payload in first + second)
    third = [_submit(maker) if i % 2 else None for i, maker in enumerate(makers)]
    out = _group_step(workers, second)
    assert (out.dp_schedule_round, out.dp_prefill_target_round) == (2, 3)
    for i, maker in enumerate(makers):
        if third[i] is None:
            maker.observe_dp_round(out.dp_schedule_round, target_round=out.dp_prefill_target_round)
            third[i] = _submit(maker)
    assert all(payload['inputs'] is not None for payload in third)
    assert _group_step(workers, third).dp_schedule_round == 3


@pytest.mark.parametrize('free,must', [(33, True), (32, False), (31, False)])
def test_low_watermark_uses_strict_block_usage(make_maker, monkeypatch, free, must):
    maker = make_maker(enable_prefill_delayer=True, prefill_delayer_token_usage_low_watermark=0.5)
    _start_decode(maker)
    maker.scheduler.add_session(1).add_sequence([1])
    maker.observe_dp_round(0)
    monkeypatch.setattr(maker.scheduler.block_manager, 'get_num_free_gpu_blocks', lambda: free)
    payload = _submit(maker)
    assert payload['dp_has_waiting_prefill']
    assert payload['dp_must_prefill'] is must
    assert _group_step(_workers(), [payload] + [{}] * 7).dp_prefill_target_round == (3 if must else 0)


def test_release_overrides_interval_occupancy_and_chunked_policy(make_maker, monkeypatch):
    maker = make_maker(enable_prefill_delayer=True, prefill_interval=100, dp_prefill_period=4)
    _start_decode(maker, count=2)
    maker.scheduler.add_session(2).add_sequence([2])
    maker.observe_dp_round(3, target_round=5)
    assert maker._delayer_should_hold() and maker.protect_decode_turn()
    assert not maker.do_prefill_default() and not maker.do_prefill_chunked()
    assert _submit(maker)['delta'] is not None
    assert maker._decode_count < maker.config.prefill_interval
    assert maker.scheduler.num_running() == maker.config.max_batches * 0.5
    assert maker._delayer_should_release() and not maker.protect_decode_turn()
    monkeypatch.setattr(maker.scheduler, 'has_ready', lambda: True)
    assert maker.do_prefill_default() and maker.do_prefill_chunked()
    assert _submit(maker)['inputs'] is not None


@pytest.mark.parametrize('chunked', [False, True])
def test_pending_chunks_hold_and_release_including_final(make_maker, chunked):
    maker = make_maker(enable_prefill_delayer=True, enable_chunked_prefill=chunked)
    _start_decode(maker)
    maker.scheduler.add_session(1).add_sequence(range(112))
    maker.observe_dp_round(3, target_round=4)
    first = _submit(maker)
    assert first['inputs'].is_first_chunk and first['dp_has_waiting_prefill']
    assert not first['dp_must_prefill'] and not maker.scheduler.has_waiting()
    assert maker.has_pending_long_context_chunk()
    maker.observe_dp_round(4, target_round=5)
    assert maker._last_forward_kind == 'long_context_chunk'
    assert not _ForwardInputsTask(maker, prefill=False)._should_defer_active_chunk()
    middle = _submit(maker)
    assert middle['inputs'].is_chunk and not middle['inputs'].is_last_chunk
    maker.observe_dp_round(5, target_round=8)
    for _ in range(2):
        assert not maker.long_context_chunker.is_last_chunk()
        assert _submit(maker)['delta'] is not None
    assert maker._deferred_prefill_rounds == 2
    assert _submit(maker)['inputs'].is_chunk
    assert maker.long_context_chunker.is_last_chunk()
    maker.observe_dp_round(8, target_round=10)
    assert maker._delayer_should_hold()
    held = _submit(maker)
    assert held['delta'] is not None and held['dp_has_waiting_prefill']
    assert maker._deferred_prefill_rounds == 1
    assert maker._delayer_should_release()
    assert not _ForwardInputsTask(maker, prefill=False)._should_defer_active_chunk()
    assert _submit(maker)['inputs'].is_last_chunk
    assert not maker.has_pending_long_context_chunk()


def test_hold_bounds_and_capacity(make_maker, monkeypatch):
    maker = make_maker(enable_prefill_delayer=True, prefill_delayer_max_delay_passes=3)
    _start_decode(maker)
    assert not maker._has_prefillable_work()
    maker.scheduler.add_session(1).add_sequence([1])
    assert maker._next_dp_round is None and maker._delayer_should_hold()
    _submit(maker)
    assert maker._next_dp_round is None and not maker._delayer_should_hold()
    maker.observe_dp_round(5)
    for count in range(1, 7):
        assert maker._deferred_prefill_rounds == count and maker._delayer_should_hold()
        _submit(maker)
    assert not maker._delayer_should_hold()
    assert maker.do_prefill_default()
    maker._deferred_prefill_rounds = 0
    maker.config.max_batches = 1
    assert not maker._has_prefillable_work() and not maker.protect_decode_turn()
    maker.config.max_batches = 4
    monkeypatch.setattr(maker.scheduler.block_manager, 'get_num_free_gpu_blocks', lambda: 0)
    assert not maker._has_prefillable_work() and not maker.protect_decode_turn()


def test_failed_submission_is_not_charged_and_missed_target_retries(make_maker):
    maker = make_maker(enable_prefill_delayer=True)
    _start_decode(maker)
    maker.scheduler.add_session(1).add_sequence([1])
    maker.observe_dp_round(10, target_round=12)
    maker.executor.forward_async.side_effect = RuntimeError('failed')
    with pytest.raises(RuntimeError, match='failed'):
        _submit(maker)
    assert (maker._next_dp_round, maker._deferred_prefill_rounds) == (11, 0)
    maker.executor.forward_async.side_effect = None
    assert not _submit(maker)['dp_must_prefill']
    maker.observe_dp_round(13, target_round=12)
    assert _submit(maker)['dp_must_prefill']


@pytest.mark.parametrize('dp,role', [(1, EngineRole.Hybrid), (8, EngineRole.Decode), (8, EngineRole.Prefill)])
def test_inactive_delayer_never_holds_or_sends_signals(make_maker, dp, role):
    maker = make_maker(enable_prefill_delayer=True)
    _start_decode(maker)
    maker.scheduler.add_session(1).add_sequence([1])
    maker.config.role = role
    maker.config.dp = dp
    assert not maker._delayer_should_hold()
    maker.observe_dp_round(1, target_round=2)
    assert not maker._delayer_should_release()
    maker._make_forward_inputs = lambda *args: dict(
        inputs=None, delta=object(), running=maker.running_seqs, cache_inputs=None)
    payload, _ = asyncio.run(maker.send_next_inputs())
    assert 'dp_has_waiting_prefill' not in payload and 'dp_must_prefill' not in payload


def test_engine_loop_preserves_target_across_poll_and_resets(make_maker):
    maker = make_maker(enable_prefill_delayer=True)
    loop = EngineLoop.__new__(EngineLoop)
    loop.inputs_maker = maker
    loop.scheduler = loop.state_checkpoints = Mock()
    loop.executor = Mock()
    out = BatchedOutputs(None, None, dp_schedule_round=40, dp_prefill_target_round=42)
    loop.executor.get_output_async = AsyncMock(return_value=out)
    poll = dict(inputs=None, delta=None, cache_inputs=None)
    loop._prefetch_next_inputs = AsyncMock(return_value=(poll, []))
    asyncio.run(loop._main_loop_get_outputs([], poll))
    assert maker._next_dp_round is None and maker._dp_prefill_target_round == 42
    maker.observe_dp_round(41, target_round=39)
    assert maker._next_dp_round == maker._dp_prefill_target_round == 42
    maker.observe_dp_round(None)
    assert maker._next_dp_round is maker._dp_prefill_target_round is None
    maker.observe_dp_round(42, target_round=44)
    maker.reset_runtime_state()
    assert maker._next_dp_round is maker._dp_prefill_target_round is None


def test_worker_queue_preserves_host_signals(monkeypatch):
    agent = _workers(dp=2)[0]
    agent._pre_in_que = asyncio.Queue()
    agent._in_que = asyncio.Queue()
    agent.out_stream = agent.kv_connector = None
    agent._prepare_dp_v1 = AsyncMock(return_value=(None, False))
    wrapper = WorkerWrapperBase.__new__(WorkerWrapperBase)
    wrapper.model_agent = agent
    monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: agent))
    monkeypatch.setattr(torch.cuda, 'Event', Mock)
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    inputs = SimpleNamespace(is_dummy=True)
    source = SimpleNamespace(to_device=lambda *args, **kwargs: inputs)

    async def run():
        await wrapper.forward_async(dict(inputs=source, dp_has_waiting_prefill=True, dp_must_prefill=True))
        task = asyncio.create_task(agent._async_loop_inputs_preprocess())
        try:
            packet = await asyncio.wait_for(agent._in_que.get(), timeout=2)
            transfer = packet.pop(agent_module._H2D_TRANSFER_KEY)
            assert set(transfer.refs) == {'inputs'}
            await agent._async_step(**packet)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    agent._prepare_dp_v1.assert_awaited_once_with(inputs, dp_has_waiting_prefill=True, dp_must_prefill=True)


@pytest.mark.parametrize('dummy', [False, True])
def test_poll_and_dummy_do_not_send_signals_or_charge_delays(make_maker, dummy):
    maker = make_maker(enable_prefill_delayer=True)
    maker.observe_dp_round(2, target_round=4)
    inputs = SimpleNamespace(is_dummy=True, is_decoding=True, is_chunk=False, log_info=lambda: '') if dummy else None
    maker._make_forward_inputs = lambda *args: dict(inputs=inputs, delta=None, running=[])
    payload, _ = asyncio.run(maker.send_next_inputs())
    assert 'dp_has_waiting_prefill' not in payload and 'dp_must_prefill' not in payload
    assert maker._next_dp_round is None and maker._deferred_prefill_rounds == 0


def test_target_passed_without_local_waiters_does_not_shorten_new_wait(make_maker):
    maker = make_maker(enable_prefill_delayer=True)
    _start_decode(maker)
    maker.observe_dp_round(5, target_round=6)
    assert not _submit(maker)['dp_has_waiting_prefill']
    maker.scheduler.add_session(1).add_sequence([1])
    for _ in range(2):
        assert not _submit(maker)['dp_must_prefill']


def test_warm_prefix_trie_zero_free_blocks_preserves_delayer_and_low_watermark(request):
    cache = CacheConfig(max_batches=4, block_size=16, num_cpu_blocks=0, num_gpu_blocks=8,
                        max_prefill_token_num=32, enable_prefix_caching=True)
    sched = SchedulerConfig(max_batches=cache.max_batches, max_session_len=512)
    scheduler = Scheduler(sched, cache, seq_meta=SequenceMeta(cache.block_size, strategy=ARSequenceStrategy()))
    request.addfinalizer(scheduler.shutdown)
    config = InputsMakerConfig(
        max_batches=cache.max_batches, max_prefill_token_num=cache.max_prefill_token_num, role=EngineRole.Hybrid,
        block_size=cache.block_size, kernel_block_size=cache.block_size, window_size=-1,
        enable_prefix_caching=True, prefix_cache_decode_state_interval=0, dp=8,
        enable_prefill_delayer=True, prefill_delayer_token_usage_low_watermark=0.5,
    )
    maker = InputsMakerAsync(
        SimpleNamespace(device_type='cpu', forward_async=AsyncMock()), scheduler, scheduler.state_checkpoints,
        SimpleNamespace(num_adapters=lambda: 0), AREngineStrategy(sched, cache), ARSamplingStrategy(0),
        ARModelAgentStrategy(), config,
    )

    # Warm BlockTrie until only 1 GPU block remains, then start 1 active 1-block decode
    # so get_num_free_gpu_blocks() == 0 while cold cached blocks are immediately evictable.
    sid = 10
    while scheduler.block_manager.get_num_free_gpu_blocks() > 1:
        seq = scheduler.add_session(sid).add_sequence(list(range(sid * 100 + 1, sid * 100 + 17)))
        _submit(maker)
        scheduler.block_trie.allocate(seq)
        scheduler.end_session(sid)
        maker.running_seqs = []
        sid += 1

    _start_decode(maker, count=1)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 0
    assert scheduler.block_trie.has_evictable_blocks()

    # Waiting prefill must still be recognized as prefillable, held on off-target rounds,
    # and report low active occupancy (excluding cold BlockTrie blocks) for low_watermark.
    scheduler.add_session(99).add_sequence([999])
    maker.observe_dp_round(5, target_round=7)
    assert maker._has_prefillable_work()
    assert maker._delayer_should_hold() and maker.protect_decode_turn()
    usage = maker._active_gpu_block_usage()
    assert usage is not None and 0.0 < usage < 0.5

    held = _submit(maker)
    assert held['delta'] is not None
    assert held['dp_has_waiting_prefill'] is True
    assert held['dp_must_prefill'] is True

    # On the target round, delayer releases and scheduler evicts from BlockTrie to admit.
    assert maker._delayer_should_release() and not maker.protect_decode_turn()
    released = _submit(maker)
    assert released['inputs'] is not None


def test_stopped_blocks_and_interleaved_decode_fairness_fallback(make_maker, monkeypatch):
    maker = make_maker(enable_prefill_delayer=True, interleaved_prefill_tokens=16,
                       prefill_delayer_token_usage_low_watermark=0.5)
    _start_decode(maker, count=1)
    maker.scheduler.add_session(1).add_sequence([1])
    maker.observe_dp_round(2)

    # Zero free blocks with no trie/STOPPED blocks -> not prefillable, so delayer does not hold,
    # but interleaved _decode_turn_pending must still protect running decode turns.
    monkeypatch.setattr(maker.scheduler.block_manager, 'get_num_free_gpu_blocks', lambda: 0)
    assert not maker._has_prefillable_work()
    maker._decode_turn_pending = True
    assert maker.protect_decode_turn()
    maker._decode_turn_pending = False
    assert not maker.protect_decode_turn()

    # Reclaimable STOPPED sequence blocks restore prefillability and are excluded from active usage.
    stopped_seq = SimpleNamespace(seq_id=77, status=MessageStatus.STOPPED, num_blocks=10)
    monkeypatch.setattr(type(maker.scheduler), 'hanging', property(lambda self: [stopped_seq]))
    assert maker._has_prefillable_work()
    assert maker._active_gpu_block_usage() < 0.5


def test_idle_observe_prevents_spurious_missed_target_and_period_gates_dp(make_maker, monkeypatch):
    maker = make_maker(enable_prefill_delayer=True, dp_prefill_period=4)
    _start_decode(maker)
    # Target 12 already elapsed while this rank had no waiters (_deferred_prefill_rounds == 0).
    maker.observe_dp_round(15, target_round=12)
    assert maker._dp_last_unheld_round == 15
    maker.scheduler.add_session(1).add_sequence([1])
    # First held decode must NOT fire a spurious missed_target retry.
    first = _submit(maker)
    assert first['dp_has_waiting_prefill'] is True
    assert first['dp_must_prefill'] is False

    # dp_prefill_period > 1 must be gated on dp > 1 and EngineRole.Hybrid in from_engine / role checks.
    monkeypatch.setattr('lmdeploy.pytorch.engine.inputs_maker._envs.dp_prefill_period', 4)
    for dp, role, expected_period in [
        (1, EngineRole.Hybrid, 0),
        (8, EngineRole.Prefill, 0),
        (8, EngineRole.Decode, 0),
        (8, EngineRole.Hybrid, 4),
    ]:
        fake_engine = SimpleNamespace(
            cache_config=SimpleNamespace(
                role=role, max_batches=4, max_prefill_token_num=32, block_size=16, kernel_block_size=16,
                window_size=-1, enable_prefix_caching=False, prefix_cache_decode_state_interval=0,
                states_shapes=[], enable_decode_checkpoints=False,
            ),
            engine_config=SimpleNamespace(
                prefill_interval=16,
                prefill_delayer_max_delay_passes=6,
                prefill_delayer_token_usage_low_watermark=None,
                prefill_delayer_queue_min_ratio=None,
            ),
            model_config=SimpleNamespace(use_mrope=False, enable_replayssm=False),
            dist_config=SimpleNamespace(dp=dp),
            misc_config=SimpleNamespace(
                enable_chunked_prefill=False, enable_prefill_delayer=False,
                prefill_delayer_min_trigger_ranks=None,
            ),
            specdecode_config=None,
        )
        cfg = InputsMakerConfig.from_engine(fake_engine)
        assert cfg.dp_prefill_period == expected_period

    prefill_maker = make_maker(enable_prefill_delayer=False, dp_prefill_period=4, role=EngineRole.Prefill)
    assert not prefill_maker._dp_alignment_enabled()


def test_has_prefillable_work_recognizes_non_empty_mixed_chunks(make_maker):
    maker = make_maker(enable_prefill_delayer=True)
    _start_decode(maker)
    assert not maker.scheduler.has_waiting()
    assert not maker.has_pending_long_context_chunk()
    assert maker._has_prefillable_work() is False

    maker.mixed_chunks = []
    assert maker._has_prefillable_work() is False

    maker.mixed_chunks = [object()]
    assert maker._has_prefillable_work() is True


@pytest.mark.parametrize('budget', [0, 16])
def test_mixed_chunks_advances_deferred_rounds_and_triggers_must_prefill(make_maker, budget):
    max_delay_passes = 6
    workers = _workers(dp=2)
    makers = [
        make_maker(
            dp=2,
            enable_prefill_delayer=True,
            prefill_delayer_max_delay_passes=max_delay_passes,
            interleaved_prefill_tokens=budget,
        ) for _ in range(2)
    ]
    for maker in makers:
        _start_decode(maker)
        maker.observe_dp_round(0, target_round=0)

    rank0, rank1 = makers
    assert not rank0.scheduler.has_waiting()
    assert not rank0.has_pending_long_context_chunk()
    rank0.mixed_chunks = [object()]

    for i in range(max_delay_passes):
        assert rank0._deferred_prefill_rounds == i
        assert rank0._delayer_should_hold()
        payload0 = _submit(rank0)
        payload1 = _submit(rank1)
        assert payload0['inputs'] is None and payload0['delta'] is not None
        assert payload1['inputs'] is None and payload1['delta'] is not None
        assert payload0['dp_has_waiting_prefill'] is True
        assert payload0['dp_must_prefill'] is (i >= max_delay_passes - 2)
        assert payload1['dp_has_waiting_prefill'] is False
        assert payload1['dp_must_prefill'] is False
        assert rank0._deferred_prefill_rounds == i + 1
        assert rank1._deferred_prefill_rounds == 0
        out = _group_step(workers, [payload0, payload1])
        assert out.dp_schedule_round == i + 1
        assert out.dp_prefill_target_round == (max_delay_passes + 1 if i >= max_delay_passes - 2 else 0)
        for maker in makers:
            maker.observe_dp_round(out.dp_schedule_round, target_round=out.dp_prefill_target_round)

    assert rank0._next_dp_round == max_delay_passes + 1
    assert rank0._delayer_should_release()
    assert not rank0.protect_decode_turn()
    assert rank0.do_prefill()

    rank0.mixed_chunks = []
    after_clear = _submit(rank0)
    assert after_clear['dp_has_waiting_prefill'] is False
    assert after_clear['dp_must_prefill'] is False
    assert rank0._deferred_prefill_rounds == 0
