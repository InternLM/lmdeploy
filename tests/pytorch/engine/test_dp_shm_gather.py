# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import ctypes
import gc
import mmap
import os
import signal
import socket
import struct
import threading
import time
import weakref
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.model_agent import shm_dist_gather as shm
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState
from lmdeploy.pytorch.engine.model_agent.dp_utils import (
    DistGatherScalar,
    DPForwardMeta,
    GatheredDPForwardMeta,
    _int64_fields,
)
from lmdeploy.pytorch.engine.model_agent.inputs_maker import DPForwardInputsMaker
from lmdeploy.pytorch.strategies.ar.model_inputs import ARModelInputsStrategy
from lmdeploy.pytorch.strategies.ar_spec.model_inputs import ARSpecModelInputsStrategy
from lmdeploy.pytorch.strategies.dllm.model_inputs import DLLMModelInputsStrategy


@pytest.fixture
def maker(monkeypatch):
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.state = SleepWakeupState()
    agent.device = 'cpu'
    agent.spec_agent = Mock()
    agent.spec_agent.is_enabled.return_value = True
    agent.inputs_strategy = ARSpecModelInputsStrategy(3)
    agent.set_model_config(SimpleNamespace(states_shapes=[(1,)], use_mrope=True, vocab_size=16))
    agent.cache_config = SimpleNamespace(role=EngineRole.Hybrid, max_batches=8, kv_transfer_config=None)
    agent.dist_config = SimpleNamespace(enable_microbatch=False, dp=2, attn_tp=1)
    agent.dist_ctx = SimpleNamespace(dist_config=agent.dist_config, attn_tp_group=None)
    agent._pre_in_que = asyncio.Queue()
    agent._in_que = asyncio.Queue()
    monkeypatch.setattr(torch.cuda, 'Event', Mock())
    maker = DPForwardInputsMaker(agent)
    yield maker
    maker.close()


@pytest.mark.parametrize('strategy',
                         [ARModelInputsStrategy(), ARSpecModelInputsStrategy(3), DLLMModelInputsStrategy(4)])
def test_dummy_reuses_storage_and_isolates_step_state(maker, strategy):
    maker.model_agent.make_dummy_meta.compact_bank_width = 4
    maker.inputs_strategy = Mock(wraps=strategy)
    first = maker._make_dummy_forward_inputs()
    inputs = first['inputs']
    inputs.dp_meta = object()
    inputs.model_metas = [{'step': 1}]
    inputs.enable_microbatch = True
    extra = first['extra_inputs']
    if extra is not None:
        extra.target_logits = torch.zeros(1)
    first.update(kv_connector_metadata='connector')
    first.pop('return_logits')

    second = maker._make_dummy_forward_inputs()
    assert set(second) == {'inputs', 'extra_inputs', 'return_logits'}
    other = second['inputs']
    assert other is not inputs
    assert other.dp_meta is None and other.model_metas is None and not other.enable_microbatch
    for name, value in vars(inputs).items():
        if isinstance(value, torch.Tensor):
            assert getattr(other, name) is value
    assert other.ssm_state_meta is inputs.ssm_state_meta
    if extra is not None:
        assert second['extra_inputs'] is not extra
        assert second['extra_inputs'].target_logits is None
        assert second['extra_inputs'].output_draft_token_ids is extra.output_draft_token_ids
    else:
        assert second['extra_inputs'] is None
    maker.inputs_strategy.make_dummy.assert_called_once()
    maker.inputs_strategy.make_dummy_extra_inputs.assert_called_once()


def test_dummy_cache_keys_and_in_place_layout_change(maker):
    agent = maker.model_agent
    maker.inputs_strategy = Mock(wraps=agent.inputs_strategy)

    def check_miss(count):
        result = maker._make_dummy_forward_inputs()
        assert maker._make_dummy_forward_inputs()['inputs'].input_ids is result['inputs'].input_ids
        assert maker.inputs_strategy.make_dummy.call_count == count
        assert maker.inputs_strategy.make_dummy_extra_inputs.call_count == count
        return result

    assert check_miss(1)['inputs'].seq_length.numel() == 1
    agent.dist_config.enable_microbatch = True
    assert check_miss(2)['inputs'].seq_length.numel() == 2
    agent.cache_config.role = EngineRole.Prefill
    assert not check_miss(3)['inputs'].is_decoding
    agent.spec_agent.is_enabled.return_value = False
    assert not check_miss(4)['return_logits']
    agent.make_dummy_meta = replace(agent.make_dummy_meta)
    assert check_miss(5)['inputs'].ssm_state_meta is None
    agent.make_dummy_meta.compact_bank_width = 4
    assert check_miss(6)['inputs'].ssm_state_meta is not None
    agent.make_dummy_meta.compact_auxiliary_runtime = True
    check_miss(7)
    agent.make_dummy_meta.use_mrope = False
    assert check_miss(8)['inputs'].mrope_pos_ids is None


def test_dummy_uses_replaced_cache_config(maker):
    agent = maker.model_agent
    agent.memdecode_agent = None
    agent.dist_config.enable_microbatch = True
    inputs = maker._make_dummy_forward_inputs()['inputs']
    assert inputs.is_decoding and inputs.seq_length.numel() == 2
    agent.set_cache_config(SimpleNamespace(role=EngineRole.Prefill, max_batches=1, kv_transfer_config=None))
    assert not maker._dummy_cache
    inputs = maker._make_dummy_forward_inputs()['inputs']
    assert not inputs.is_decoding and inputs.seq_length.numel() == 1


@pytest.mark.parametrize('action', ['reset', 'clear', 'close'])
def test_idle_preprocess_releases_connector_dummy(maker, action, monkeypatch):
    from contextlib import nullcontext

    class HostPayload:
        def to_device(self, device, non_blocking):
            return self

    agent = maker.model_agent
    agent.out_stream = object()
    agent.strategy_factory = Mock()
    monkeypatch.setattr(torch.cuda, 'stream', nullcontext)

    async def run():
        task = asyncio.create_task(agent._async_loop_inputs_preprocess())
        try:
            agent.set_forward_inputs(dict(inputs=None, delta=None, kv_connector_metadata='poll',
                                          cache_inputs=HostPayload()))
            queued = await asyncio.wait_for(agent._in_que.get(), timeout=1)
            agent._in_que.put_nowait(queued)
            forward = await maker.get()
            assert forward['kv_connector_metadata'] == 'poll'
            assert forward is not queued and queued['inputs'] is None
            host = weakref.ref(queued['cache_inputs'])
            refs = [weakref.ref(forward['inputs'].input_ids),
                    weakref.ref(forward['extra_inputs'].output_draft_token_ids)]
            del queued, forward
            assert host() is None
            assert all(ref() is not None for ref in refs)
            if action == 'reset':
                agent.reset_runtime_state()
            elif action == 'clear':
                maker.clear_dummy_cache()
            else:
                maker.close()
            assert_released(refs)
            assert not task.done()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize('action', ['sleep', 'flag', 'wakeup', 'reset', 'replace', 'close'])
def test_dummy_cache_releases_tensors(maker, action, monkeypatch):
    agent = maker.model_agent
    agent.memdecode_agent = None
    agent.strategy_factory = Mock()
    forward = maker._make_dummy_forward_inputs()
    refs = [weakref.ref(forward['inputs'].input_ids), weakref.ref(forward['extra_inputs'].output_draft_token_ids)]
    del forward
    assert all(ref() is not None for ref in refs)
    if action == 'sleep':
        agent.state.to_sleep.set()
        agent.patched_model = Mock()
        agent.spec_agent.get_model.return_value = None
        for method in ('shutdown_kv_connector', '_close_pd_runtime', '_advance_rl_store_weight_version',
                       'reset_graph_runner', '_notify_input_ready'):
            setattr(agent, method, Mock())
        monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: assert_released(refs))
        asyncio.run(agent.sleep())
    elif action == 'flag':
        agent.state.is_sleeping = True
        sleeping = maker._make_dummy_forward_inputs()
        assert not maker._dummy_cache
        agent.state.is_sleeping = False
        assert maker._make_dummy_forward_inputs()['inputs'].input_ids is not sleeping['inputs'].input_ids
    elif action == 'wakeup':
        agent.patched_model = Mock()
        agent.build_cache_engine = Mock()
        agent.warmup = Mock()
        agent.wakeup(['kv_cache'])
    elif action == 'reset':
        agent.reset_runtime_state()
    elif action == 'replace':
        agent.set_model_config(agent.model_config)
    else:
        maker.close()
    assert_released(refs)


def assert_released(refs):
    assert all(ref() is None for ref in refs)


def _has_loopback_iface():
    try:
        return any(name == 'lo' for _, name in socket.if_nameindex())
    except OSError:
        return os.path.isdir('/sys/class/net/lo')


def _worker(rank, size, init, run, barrier_on_exit=False):
    if _has_loopback_iface():
        os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
    os.environ['LMDEPLOY_DP_SHM_GATHER'] = '1'
    envs.dp_shm_gather = True
    dist.init_process_group('gloo', init_method=init, rank=rank, world_size=size, timeout=timedelta(seconds=60))
    try:
        asyncio.run(run(rank, size, dist.group.WORLD))
        if barrier_on_exit:
            dist.barrier()
    finally:
        gc.collect()
        dist.destroy_process_group()


def _start_workers(tmp_path, size, run, start_method='forkserver', barrier_on_exit=False):
    return mp.start_processes(_worker, args=(size, (tmp_path / 'store').as_uri(), run, barrier_on_exit),
                              nprocs=size, start_method=start_method, join=False)


def _stop_workers(workers):
    for process in workers.processes:
        if process.is_alive():
            process.kill()
    for process in workers.processes:
        process.join(timeout=5)


def _run_workers(tmp_path, size, run):
    workers = _start_workers(tmp_path, size, run, barrier_on_exit=True)
    deadline = time.monotonic() + 90
    try:
        while not workers.join(timeout=1):
            assert time.monotonic() < deadline, 'DP gather stalled'
    finally:
        _stop_workers(workers)


def _gloo_group(size):
    group = dist.new_group(backend='gloo')
    with patch.dict(os.environ, LMDEPLOY_DP_SHM_GATHER='0'):
        assert shm.get_channel(group, size) is None
    return group


def _benchmark_cpus(size):
    # Take one pre-benchmark load sample. A busy SMT sibling slows the entire
    # barrier, so account for both threads when selecting physical cores.
    def busy_ticks():
        ticks = {}
        for line in Path('/proc/stat').read_text().splitlines():
            if line.startswith('cpu') and line[3].isdigit():
                cpu, user, nice, system, _, _, irq, softirq, *_ = line.split()
                ticks[int(cpu[3:])] = sum(map(int, (user, nice, system, irq, softirq)))
        return ticks

    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        cores.setdefault((topology / 'thread_siblings_list').read_text().strip(), cpu)
    if len(cores) < size:
        return None
    before = busy_ticks()
    time.sleep(0.15)
    after = busy_ticks()
    busy = {cpu: after[cpu] - before[cpu] for cpu in before.keys() & after.keys()}
    for cpu, ticks in busy.items():
        if ticks > 1:
            topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            cores.pop((topology / 'thread_siblings_list').read_text().strip(), None)
    return list(cores.values())[:size] if len(cores) >= size else None


def _pin_benchmark_rank(rank, size):
    selected = [None]
    if rank == 0:
        try:
            selected[0] = _benchmark_cpus(size)
        except OSError:
            pass
        print(f'ws={size} benchmark CPUs = {selected[0]}', flush=True)
    dist.broadcast_object_list(selected, src=0)
    if selected[0] is not None:
        os.sched_setaffinity(0, {selected[0][rank]})


async def _benchmark(rank, size, group):
    payload = [1, 0, rank + 1, 0, 1, 64]
    results = []
    reference_group = _gloo_group(size)
    _pin_benchmark_rank(rank, size)
    for enabled, test_group in [('1', group), ('0', reference_group)]:
        os.environ['LMDEPLOY_DP_SHM_GATHER'] = enabled
        times = []
        for _ in range(100):
            gather = DistGatherScalar(payload, size, group=test_group)
            assert (gather._channel is not None) == (enabled == '1')
            await gather.async_wait()
        for _ in range(1000):
            start = time.perf_counter_ns()
            await DistGatherScalar(payload, size, group=test_group).async_wait()
            times.append(time.perf_counter_ns() - start)
        samples = [None] * size
        dist.all_gather_object(samples, times, group=group)
        quantiles = np.percentile(samples, [50, 95, 99]) / 1000
        results.append(quantiles)
        if rank == 0:
            name = 'SHM' if enabled == '1' else 'Gloo'
            print(f'ws={size} {name} p50/p95/p99 (us) = {quantiles}', flush=True)
    shm, gloo = results
    assert shm[0] < 10
    assert shm[0] * 2 < gloo[0]


@pytest.mark.skipif(
    os.getenv('LMDEPLOY_RUN_PERF_BENCHMARKS') != '1',
    reason='Opt-in latency microbenchmark; set LMDEPLOY_RUN_PERF_BENCHMARKS=1 to run.',
)
def test_ws8_benchmark(tmp_path):
    _run_workers(tmp_path, 8, _benchmark)


async def _compare_gloo(value, size, group, reference_group):
    gather = DistGatherScalar(value, size, device=torch.device('cpu'), group=group)
    assert gather._channel is not None
    actual = await gather.async_wait()
    assert await gather.async_wait() is actual
    reference = DistGatherScalar(value, size, group=reference_group)
    assert reference._channel is None
    expected = await reference.async_wait()
    assert actual.dtype == expected.dtype == torch.int64
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)
    return actual


async def _round_trips(rank, size, group):
    compare = partial(_compare_gloo, size=size, group=group, reference_group=_gloo_group(size))
    with torch.inference_mode():
        first = await compare(rank)
        channel = shm.get_channel(group, size)
        mapping = channel._mapping
        assert len(mapping) == shm._map_size(size) == (4096 if size <= 4 else 8192)
        base = ctypes.addressof(mapping)
        seq_offset = 64 + 64 * rank
        assert base % 64 == (base + seq_offset) % 64 == 0
        assert struct.unpack_from('II', mapping, 8) == (size, 0)
        assert struct.unpack_from('II', mapping, seq_offset + 8) == (0, 3)
        assert struct.unpack_from('q', mapping, seq_offset)[0] == 1

        # Rounds 2 and 3 fill both slots. Check the native stride independently
        # of MAX_FIELDS, including the final int64 of the last rank.
        for slot in (0, 1):
            payload = tuple((slot * size + rank) * 32 + i for i in range(32))
            await compare(payload)
            offset = 64 + 64 * size + (slot * size + rank) * 256
            assert (base + offset) % 64 == 0
            assert struct.unpack_from('32q', mapping, offset) == payload
            assert struct.unpack_from('I', mapping, seq_offset + 8 + slot * 4)[0] == 32 << 1

        oversized = DistGatherScalar([rank] * 33, size, group=group)
        assert oversized._channel is None
        assert (await oversized.async_wait()).tolist() == [[r] * 33 for r in range(size)]
        for step in range(200):
            n = step * size + rank
            await compare(-n)
            await compare((n,))
            for width in (16, 24, 32):
                values = [-(1 << 63), (1 << 63) - 1] + [n * j - 12345 for j in range(width - 2)]
                await compare(values)
            flags = dict(is_spec_enabled=bool(step & 1), is_microbatch_enabled=bool(step & 2),
                         is_block_spec_enabled=bool(step & 4))
            meta = DPForwardMeta(is_decoding=bool(n % 2), is_dummy=rank == 0, num_tokens=n + 1,
                                 is_sleeping=step % 5 == 0, batch_size=rank + 1, max_kv_seqlen=2**40 + n,
                                 draft_num_tokens=n + 3, enable_microbatch=rank != 0, block_query_ready=n % 3 == 0)
            values = await compare(meta.values(**flags))
            gathered = GatheredDPForwardMeta.from_values(values, **flags)
            for field in meta.field_names(**flags):
                assert getattr(gathered, field)[rank].item() == getattr(meta, field)
            assert gathered.all_batch_sizes == list(range(1, size + 1))
        # No intervening Gloo barrier. Let peers publish r+1 before this rank
        # reads r, which would corrupt the result with a single shared slot.
        for step in range(512):
            value = step * size + rank
            gather = DistGatherScalar([value] if step & 1 else value, size, group=group)
            if step % 31 == 0 and step % size == rank:
                await asyncio.sleep(0.001)
            result = await gather.async_wait()
            assert result.flatten().tolist() == list(range(step * size, (step + 1) * size))
        # First result must still be valid after both shared slots have been overwritten.
        assert first.tolist() == list(range(size))
        assert shm.get_channel(group, size) is channel


@pytest.mark.parametrize('size', [2, 4, 8])
def test_gloo_round_trips(tmp_path, size):
    _run_workers(tmp_path, size, _round_trips)


async def _delayed(rank, size, group):
    await DistGatherScalar(rank, size, group=group).async_wait()
    channel = shm.get_channel(group, size)
    count = channel.futex_wait_count
    dist.barrier(group=group)
    late = rank == size - 1
    if late:
        # Start the full delay once all peers have entered the futex wait.
        # The Gloo barrier precedes lazy executor startup on each rank.
        deadline = time.monotonic() + 1
        while struct.unpack_from('I', channel._mapping, 4)[0] != size - 1:
            assert time.monotonic() < deadline, 'Peers did not enter wait_futex'
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.030)
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    task = asyncio.create_task(DistGatherScalar([rank, start], size, group=group).async_wait())
    ticks = 0
    while not task.done() and not late:
        await asyncio.sleep(0.002)
        ticks += 1
    result = await task
    end = time.perf_counter_ns()
    used = time.process_time_ns() - cpu
    assert result[:, 0].tolist() == list(range(size))
    if not late:
        assert channel.futex_wait_count > count
        assert ticks >= 6
        assert used < (end - start) * 0.5
        assert end - result[-1, 1].item() < 15_000_000


def test_futex_yields_to_event_loop(tmp_path):
    _run_workers(tmp_path, 4, _delayed)


def _assert_closed(channel):
    assert channel._closed and channel._wfd == -1 and channel._peer_fds is None
    assert not channel._pending
    assert channel._mapping is None and channel._executor is None


async def _cancel(rank, size, group):
    for mode in ('close', 'pipe_only', 'futex', 'before_start'):
        peers = dist.new_group(backend='gloo')
        await DistGatherScalar(rank, size, group=peers).async_wait()
        channel = shm.get_channel(peers, size)
        dist.barrier(group=peers)
        if rank == 0:
            if mode in ('close', 'pipe_only'):
                # Even a finalizer that skips the shared abort store must
                # wake peers through the disappearance of the sole writer.
                await asyncio.sleep(0.03)
                channel.close(notify_peers=mode == 'close')
            else:
                gather = DistGatherScalar(rank, size, group=peers)
                task = asyncio.create_task(gather.async_wait())
                if mode == 'futex':
                    await asyncio.sleep(0.01)
                    assert channel._executor is not None
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                _assert_closed(channel)
                gather.close()
        if mode in ('futex', 'before_start'):
            # Don't publish until the cancellation has aborted the group.
            dist.barrier(group=peers)
        if rank != 0:
            with pytest.raises(RuntimeError, match='peer rank exited or closed'):
                await asyncio.wait_for(DistGatherScalar(rank, size, group=peers).async_wait(), timeout=1)
        _assert_closed(channel)
        with pytest.raises(RuntimeError, match='gather channel is closed'):
            DistGatherScalar(rank, size, group=peers)
        dist.destroy_process_group(peers)


def test_futex_cancellation_and_close(tmp_path):
    _run_workers(tmp_path, 3, _cancel)


def _mock_channel(lib):
    table = shm._PeerFdTable(2)
    reader, writer = os.pipe()
    table.fds[1] = reader
    return shm.ShmGatherChannel(lib, mmap.mmap(-1, 4096), 2, 0, table, writer)


def test_close_during_spin_cannot_start_executor():
    barrier = threading.Barrier(2, timeout=3)
    lib = Mock()
    channel = _mock_channel(lib)
    output = channel.publish((42,), 1, True)

    def spin(*args):
        barrier.wait()
        barrier.wait()
        return 0

    def close():
        barrier.wait()
        channel.close()
        barrier.wait()

    lib.wait_spin.side_effect = spin
    thread = threading.Thread(target=close)
    thread.start()
    try:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(channel.wait(output, 1))
    finally:
        thread.join(timeout=5)
    _assert_closed(channel)
    assert channel.futex_wait_count == 0
    lib.wait_futex.assert_not_called()
    lib.abort_wait.assert_called_once()


def test_cancel_channel_wait_before_first_send():
    lib = Mock()
    channel = _mock_channel(lib)

    async def run():
        task = asyncio.create_task(channel.wait(channel.publish((7,), 1, True), 1))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _assert_closed(channel)
        lib.wait_spin.assert_not_called()

    asyncio.run(run())


def test_round_overflow_precedes_native_publish():
    lib = Mock()
    channel = _mock_channel(lib)
    channel._round = (1 << 63) - 1
    with pytest.raises(OverflowError, match='round counter exhausted'):
        channel.publish((0,), 1, True)
    lib.publish.assert_not_called()
    assert not channel._pending
    channel.close()


def test_close_keeps_peer_readers_alive_until_poll_returns():
    lib = Mock()
    lib.wait_spin.return_value = 0
    channel = _mock_channel(lib)
    reader = channel._peer_fds.fds[1]
    entered = threading.Event()
    release = threading.Event()

    def poll(*args):
        entered.set()
        assert release.wait(3)
        os.fstat(reader)
        return -1

    lib.wait_futex = poll

    async def run():
        task = asyncio.create_task(channel.wait(channel.publish((42,), 1, True), 1))
        await asyncio.sleep(0)
        assert entered.wait(3)
        executor = channel._executor
        try:
            channel.close()
            _assert_closed(channel)
            os.fstat(reader)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        executor.shutdown(wait=True)
        with pytest.raises(OSError):
            os.fstat(reader)

    asyncio.run(run())


def test_close_without_mapping_uses_native_set_abort():
    lib = Mock()
    channel = _mock_channel(lib)
    channel._mapping = None
    channel.close()
    lib.set_abort.assert_called_once()
    lib.abort_wait.assert_not_called()


def _shm_files():
    return [p for root in ('/dev/shm', '/tmp') for p in Path(root).glob('lmdeploy_dp_shm_*')]


async def _stall(tmp_path, rank, size, group):
    gather = DistGatherScalar(rank, size, group=group)
    assert gather._channel is not None
    await gather.async_wait()
    (tmp_path / f'ready-{rank}').touch()
    if rank == 0:
        await asyncio.Event().wait()
    else:
        await DistGatherScalar(rank, size, group=group).async_wait()


@pytest.mark.parametrize('size', [4, 8])
def test_no_files_after_init_or_sigkill(tmp_path, size):
    assert not _shm_files()
    workers = _start_workers(tmp_path, size, partial(_stall, tmp_path))
    try:
        deadline = time.monotonic() + 30
        while len(list(tmp_path.glob('ready-*'))) != size:
            assert all(p.is_alive() for p in workers.processes)
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert not _shm_files()
    finally:
        _stop_workers(workers)
    assert all(p.exitcode == -signal.SIGKILL for p in workers.processes)
    assert not _shm_files()


async def _stall_setup(tmp_path, rank, size, group):
    def stall(listener, token, fd, reader, peers):
        assert listener.getsockname().startswith(b'\x00lmdeploy_dp_shm_')
        assert os.fstat(fd).st_size == shm._map_size(size)
        (tmp_path / 'listening').touch()
        threading.Event().wait(30)

    with patch.object(shm, '_serve_fds', stall):
        await DistGatherScalar(rank, size, group=group).async_wait()


def test_no_shm_name_during_setup_sigkill(tmp_path):
    assert not _shm_files()
    workers = _start_workers(tmp_path, 2, partial(_stall_setup, tmp_path))
    try:
        deadline = time.monotonic() + 30
        while not (tmp_path / 'listening').exists():
            assert all(p.is_alive() for p in workers.processes)
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert not _shm_files()
    finally:
        _stop_workers(workers)
    assert all(p.exitcode == -signal.SIGKILL for p in workers.processes)
    assert not _shm_files()


async def _lose_peer(tmp_path, rank, size, group):
    identity = shm._local_identity()
    other_pid_ns = (*identity[:3], f'pid-ns-{rank}', identity[4])
    with patch.object(shm, '_local_identity', return_value=other_pid_ns):
        await DistGatherScalar(rank, size, group=group).async_wait()
    channel = shm.get_channel(group, size)
    assert channel is not None
    mapping = weakref.ref(channel._mapping)
    table = weakref.ref(channel._peer_fds)
    dist.barrier(group=group)
    if rank == 3:
        await asyncio.Event().wait()
    task = asyncio.create_task(DistGatherScalar(rank, size, group=group).async_wait())
    await asyncio.sleep(0)
    assert channel._executor is not None and not task.done()
    (tmp_path / f'waiting-{rank}').touch()
    with pytest.raises(RuntimeError, match='peer rank exited or closed'):
        await asyncio.wait_for(task, timeout=1)
    end = time.monotonic_ns()
    start = int((tmp_path / 'kill-ns').read_text())
    elapsed_ms = (end - start) / 1e6
    _assert_closed(channel)
    assert mapping() is None and table() is None
    print(f'rank={rank} SIGKILL to peer exit detection: {elapsed_ms:.2f} ms', flush=True)
    assert 0 < elapsed_ms < 100


def test_sigkill_one_rank_aborts_survivors(tmp_path):
    # spawn makes this process the parent, so the victim stays a zombie
    # until we explicitly reap it after the other three workers have exited.
    workers = _start_workers(tmp_path, 4, partial(_lose_peer, tmp_path), start_method='spawn')
    try:
        deadline = time.monotonic() + 30
        while len(list(tmp_path.glob('waiting-*'))) < 3:
            assert all(p.is_alive() for p in workers.processes)
            assert time.monotonic() < deadline
            time.sleep(0.001)
        victim = workers.processes[3]
        (tmp_path / 'kill-ns').write_text(str(time.monotonic_ns()))
        victim.kill()
        for survivor in workers.processes[:3]:
            survivor.join(timeout=5)
            assert survivor.exitcode == 0
        status = os.waitid(os.P_PID, victim.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        assert status is not None and status.si_status == signal.SIGKILL
        victim.join(timeout=3)
        assert victim.exitcode == -signal.SIGKILL
    finally:
        _stop_workers(workers)
    assert not _shm_files()


async def _negotiation(rank, size, group):
    with patch.dict(os.environ, LMDEPLOY_DP_SHM_GATHER=str(rank)):
        gather = DistGatherScalar(rank, size, group=group)
        assert gather._channel is None and shm._channels[group] is None
        assert (await gather.async_wait()).tolist() == [0, 1]
    # Successful and disabled votes must both survive local flag changes.
    await DistGatherScalar(rank, size, group=group).async_wait()
    assert shm._channels[group] is None
    peers = dist.new_group(backend='gloo')
    # Equivalent representations must choose the same backend and preserve
    # both rank order and the baseline scalar/vector shape.
    cases = [
        ([0, np.int64(5)], [0, 5], torch.int64, [0, 5]),
        (np.array([0, 5]), [0, 5], torch.int64, [0, 5]),
        (torch.tensor([5]), 5, torch.int64, 5),
        ([1, True], [1, 1], torch.int64, [1, 1]),
        (True, torch.tensor(True), torch.bool, True),
        ([True, False], [torch.tensor(True), False], torch.bool, [True, False]),
        (np.int32(2), np.int32(2), torch.int32, 2),
        ([np.bool_(True), np.int32(1)], [True, np.int32(1)], torch.int32, [1, 1]),
        (torch.tensor(3, dtype=torch.int16), np.int16(3), torch.int16, 3),
        (np.int64(7), 7, torch.int64, 7),
    ]
    for first, second, dtype, expected in cases:
        gather = DistGatherScalar(second if rank else first, size, group=peers)
        assert (gather._channel is not None) == (dtype == torch.int64)
        result = await gather.async_wait()
        assert result.dtype == dtype and result.tolist() == [expected, expected]
    with patch.object(envs, 'dp_shm_gather', bool(rank)):
        await _compare_gloo(rank, size, peers, group)
    dist.destroy_process_group(peers)


def test_asymmetric_environment_and_exact_dtype(tmp_path):
    _run_workers(tmp_path, 2, _negotiation)


class _CudaLikeScalar(torch.Tensor):
    """Report a non-CPU source device while keeping real scalar data for CPU
    tests."""

    @property
    def device(self):
        return torch.device('cuda:0')


async def _world_aliases(rank, size, group):
    assert group is dist.group.WORLD
    scalar = torch.tensor(7).as_subclass(_CudaLikeScalar).detach()
    assert scalar.device.type == 'cuda'
    cases = [
        (1, 2, [1, 2]),
        (scalar, 8, [7, 8]),
        ([scalar, 1], [8, 2], [[7, 1], [8, 2]]),
        ([1, np.bool_(True)], [1, True], [[1, 1], [1, 1]]),
    ]
    channel = None
    for step, (left, right, expected) in enumerate(cases):
        # Swap which rank omits the group after the first publication.
        pg = None if rank == step % 2 else dist.group.WORLD
        gather = DistGatherScalar(right if rank else left, size, group=pg)
        assert gather._channel is not None
        if channel is None:
            channel = shm.get_channel(dist.group.WORLD, size)
        assert gather._channel is channel
        result = await gather.async_wait()
        assert result.dtype == torch.int64 and result.tolist() == expected


def test_default_and_world_share_channel_for_non_cpu_scalars(tmp_path):
    _run_workers(tmp_path, 2, _world_aliases)


@pytest.mark.parametrize('val', [
    np.array([0, 5]), [0, np.int64(5)], [1, True], [1, np.bool_(True)], True, torch.tensor(True), [True, False],
    [torch.tensor(True), False], np.int32(2), [np.bool_(True), np.int32(1)], torch.tensor(3, dtype=torch.int16),
    torch.tensor([1]), torch.tensor([1, 2]), torch.tensor(7).as_subclass(_CudaLikeScalar),
    torch.tensor(1, device='meta'), [torch.tensor(1, device='meta'), 2],
])
def test_int64_fields_match_cpu_target(val, monkeypatch):
    # Force the Gloo path locally to check its input and output buffers too.
    monkeypatch.setattr(dist, 'is_initialized', lambda: False)
    gloo = Mock()
    monkeypatch.setattr(dist, 'all_gather_into_tensor', gloo)
    try:
        target = torch.tensor([val] * 2, device='cpu')
    except (TypeError, ValueError, RuntimeError, NotImplementedError) as exc:
        if isinstance(val, list) and any(isinstance(v, np.bool_) for v in val):
            normalized = [bool(v) if isinstance(v, np.bool_) else v for v in val]
            target = torch.tensor([normalized] * 2, device='cpu')
        else:
            # Some PyTorch versions reject multi-element tensors in nested
            # sequences. Meta tensors also have no materializable scalar value.
            assert _int64_fields(val) is None
            with pytest.raises(type(exc)):
                DistGatherScalar(val, 2)
            gloo.assert_not_called()
            return
    gather = DistGatherScalar(val, 2)
    assert gather.all_vals.shape == target.shape
    assert gather.all_vals.dtype == target.dtype
    assert gather.all_vals.device == target.device
    output, local = gloo.call_args.args[:2]
    assert output.data_ptr() == gather.all_vals.data_ptr()
    torch.testing.assert_close(local.view(target.dtype), target[:1])
    fields = _int64_fields(val)
    if target.dtype != torch.int64:
        assert fields is None
    elif target.ndim == 1:
        assert fields == (1, True, (target[0].item(),))
    else:
        assert fields == (target.shape[1], False, tuple(target[0].tolist()))


def test_int64_fields_skip_tensor_construction_for_python_ints():
    with patch.object(torch, 'tensor', side_effect=AssertionError('unexpected allocation')):
        assert _int64_fields(7) == (1, True, (7,))
        for values in ([1, 0, 2, 0, 1, 64], (-(1 << 63), (1 << 63) - 1)):
            width, scalar, payload = _int64_fields(values)
            assert width == len(values) and not scalar and payload is values


async def _mismatched_schema(rank, size, group):
    for first, second in [([1, 2], [1, 2, 3]), (1, [1])]:
        peers = dist.new_group(backend='gloo')
        await DistGatherScalar(rank, size, group=peers).async_wait()
        channel = shm.get_channel(peers, size)
        if rank:
            await asyncio.sleep(0.01)
        gather = DistGatherScalar(second if rank else first, size, group=peers)
        with pytest.raises(RuntimeError, match='schema mismatch across ranks'):
            await asyncio.wait_for(gather.async_wait(), timeout=1)
        _assert_closed(channel)
        dist.destroy_process_group(peers)


def test_scalar_and_width_mismatch_abort_both_ranks(tmp_path):
    _run_workers(tmp_path, 2, _mismatched_schema)


def _fd_count():
    return len(os.listdir('/proc/self/fd'))


def test_truncated_handshake_releases_received_descriptors():
    before = _fd_count()
    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with sender, receiver:
        shm._send_fds(sender, b'1', [sender.fileno()] * 4)
        with pytest.raises(OSError, match='Incomplete DP shared memory handshake'):
            shm._recv_fds(receiver, 1, 1)
    assert _fd_count() == before


def _warm_group(group, size):
    # Materialize any lazy Gloo connections before measuring channel FD ownership.
    dist.all_gather_object([None] * size, True, group=group)
    dist.broadcast_object_list([True], src=0, group=group)
    gc.collect()
    return _fd_count()


async def _fd_lifecycle(rank, size, group):
    shm._load_library()
    for _ in range(3):
        peers = dist.new_group(backend='gloo')
        before = _warm_group(peers, size)
        for step in range(8):
            values = await DistGatherScalar(rank + step, size, group=peers).async_wait()
            assert values.tolist() == list(range(step, step + size))
        channel = shm.get_channel(peers, size)
        assert channel._peer_fds.fds[rank] == -1
        local_fds = list(channel._peer_fds.fds)
        local_fds[rank] = channel._wfd
        assert len(set(local_fds)) == size
        assert all(not os.get_inheritable(fd) for fd in local_fds)
        # Reader i must refer to exactly the same pipe as writer i on its owner.
        ids = [None] * size
        dist.all_gather_object(ids, [os.fstat(fd).st_ino for fd in local_fds], group=peers)
        assert all(row == ids[0] for row in ids)
        assert len(set(ids[0])) == size
        channel.close()
        channel.close()
        _assert_closed(channel)
        assert _fd_count() == before
        dist.destroy_process_group(peers)
    if not rank:
        print('DP channel FD delta after three create/gather/close cycles = 0', flush=True)


def test_peer_pipe_ownership_and_fd_cleanup(tmp_path):
    _run_workers(tmp_path, 4, _fd_lifecycle)


async def _fallback(rank, size, group):
    shm._load_library()

    async def check(value, group):
        gather = DistGatherScalar(value, size, group=group)
        assert gather._channel is None
        result = await gather.async_wait()
        expected = torch.tensor([value] * size)
        assert result.dtype == expected.dtype
        assert torch.equal(result, expected)

    with patch.object(dist, 'all_gather_into_tensor') as gloo:
        assert DistGatherScalar(1, size, device='meta', group=group)._channel is None
        assert DistGatherScalar(1, 1, group=group)._channel is None
        with patch.object(dist, 'is_initialized', return_value=False):
            assert DistGatherScalar(1, size, group=group)._channel is None
        assert gloo.call_count == 3
    for value in (list(range(33)), True, np.bool_(True), 1.25, (False,), [np.bool_(True), False], [0.5, 2]):
        await check(value, group)
    assert group not in shm._channels
    with patch.object(envs, 'dp_shm_gather', False):
        await check([123], group)
    assert shm._channels[group] is None

    identity = shm._local_identity()
    mismatches = [None, ('', *identity[1:]), ('other', *identity[1:]),
                  (identity[0], 'other', *identity[2:]), (*identity[:4], 'other-net')]
    for other in mismatches:
        failed = dist.new_group(backend='gloo')
        with patch.object(shm, '_local_identity', return_value=identity if rank == 0 else other), \
                patch.object(shm, '_anonymous_mapping') as mapping:
            await check(42, failed)
            mapping.assert_not_called()
        assert shm._channels[failed] is None
        assert not _shm_files()
        await check(42, failed)
        dist.destroy_process_group(failed)

    # Faults before FD distribution, after recvmsg and after mmap all need
    # symmetric fallback with no descriptors left behind.
    send = shm._send_fds

    def wrong_token(conn, message, fds):
        send(conn, bytes(len(message)), fds)

    failures = [
        (os, 'memfd_create', OSError('unavailable'), 0),
        (shm, '_send_fds', wrong_token, 1),
        (shm, '_load_library', OSError('unavailable'), 1),
    ]
    # Keep the measured Gloo groups alive. Releasing an earlier group in the
    # middle of a measurement would also count its sockets in the FD delta.
    del failed
    gc.collect()
    groups = [dist.new_group(backend='gloo') for _ in failures]
    for failed, (target, method, failure, failed_rank) in zip(groups, failures):
        gc.collect()
        before = _warm_group(failed, size)
        if rank == failed_rank:
            with patch.object(target, method, side_effect=failure, create=True):
                await check(42, failed)
        else:
            await check(42, failed)
        assert shm._channels[failed] is None
        assert not _shm_files()
        await check(42, failed)
        gc.collect()
        after = _fd_count()
        assert after == before, (method, rank, before, after)
    for failed in groups:
        dist.destroy_process_group(failed)
    if not rank:
        print('DP channel FD delta after handshake/setup failures = 0', flush=True)

    # TemporaryFile is only for platforms without memfd_create. The finalizer
    # must be able to release the channel once the group goes away.
    other_group = dist.new_group(backend='gloo')
    with patch.object(os, 'memfd_create', create=True):
        del os.memfd_create
        await _compare_gloo(rank, size, other_group, group)
    channel = shm.get_channel(other_group, size)
    dist.destroy_process_group(other_group)
    del other_group
    gc.collect()
    _assert_closed(channel)


def test_collective_fallback_and_cleanup(tmp_path):
    _run_workers(tmp_path, 2, _fallback)


@pytest.mark.parametrize('value', [[], (), 1 << 63, -(1 << 63) - 1, [1 << 63], [[1]], [True], False, 0.5,
                                   np.bool_(True), [np.bool_(False), True], np.uint64(1 << 63)])
def test_unsupported_int64_payload(value):
    assert _int64_fields(value) is None


@pytest.mark.parametrize('group', [None, Mock(), object()])
def test_mock_group_keeps_original_collective(monkeypatch, group):
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    worker = Mock()
    monkeypatch.setattr(dist, 'all_gather_into_tensor', worker)
    gather = DistGatherScalar(1, size=2, group=group)
    assert gather._channel is None
    worker.assert_called_once()


async def _broadcast_rounds(rank, size, group):
    shm._load_library()
    before = _warm_group(group, size)
    files = _shm_files()
    buf = np.empty(2, dtype=np.float64)
    packet = torch.from_numpy(buf)

    assert shm.ShmBroadcastChannel.create(None) is None

    for cycle in range(2):
        channel = shm.ShmBroadcastChannel.create(group)
        assert channel is not None
        assert _shm_files() == files
        if cycle == 0:
            for bad in (
                torch.zeros(1, dtype=torch.float64),
                torch.zeros(3, dtype=torch.float64),
                torch.zeros(2, dtype=torch.float32),
                torch.zeros(4, dtype=torch.float64)[::2],
                torch.zeros(2, dtype=torch.float64, device='meta'),
            ):
                with pytest.raises(ValueError, match='16-byte CPU packet'):
                    channel.broadcast(bad)
        for i in range(300):
            if rank == 1 and i == 7:
                time.sleep(0.05)  # force slot reuse to wait for our acknowledgement
            expected = (float(i % 6), i / 301.0)
            if rank == 0:
                buf[0], buf[1] = expected
            else:
                buf[0] = buf[1] = -1.0
            channel.broadcast(packet)
            assert (float(buf[0]), float(buf[1])) == expected
        channel.close(notify_peers=False)
        channel.close()
        dist.barrier(group=group)
        assert _fd_count() == before
        assert _shm_files() == files

    with patch.object(shm, '_local_identity', return_value=shm._local_identity() if rank else None):
        assert shm.ShmBroadcastChannel.create(group) is None
    with patch.dict(os.environ, LMDEPLOY_TP_SHM_BROADCAST=str(rank)):
        assert shm.ShmBroadcastChannel.create(group) is None
    assert _fd_count() == before
    assert _shm_files() == files

    for failing in (0, 1):
        channel = shm.ShmBroadcastChannel.create(group)
        assert channel is not None
        zero_packet = torch.zeros(2, dtype=torch.float64)
        if rank == failing:
            time.sleep(0.04)
            channel.close(notify_peers=False)
        elif rank == 0:
            channel.broadcast(zero_packet)
            channel.broadcast(zero_packet)
            with pytest.raises(RuntimeError, match='aborted'):
                channel.broadcast(zero_packet)
        else:
            with pytest.raises(RuntimeError, match='aborted'):
                channel.broadcast(zero_packet)
        channel.close()
        dist.barrier(group=group)
        assert _fd_count() == before
        assert _shm_files() == files


def test_broadcast_backpressure_fallback_reset_and_peer_loss(tmp_path):
    _run_workers(tmp_path, 2, _broadcast_rounds)
