# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import errno
import multiprocessing as mp
import os
import signal
import warnings
from collections import deque
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
from lmdeploy.pytorch.engine.executor.ray_local_ipc import (
    LocalIPCServer,
    LocalIPCWorker,
    fast_dumps,
    fast_loads,
    is_local_ipc_supported,
)
from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
from lmdeploy.pytorch.kv_connector import KVConnectorOutputAggregator


def test_fast_dumps_loads_tensors_and_edge_cases():
    payload = {
        'f32': torch.randn(3, 4),
        'f16': torch.randn(2, 5, dtype=torch.float16),
        'bf16': torch.randn(2, 6, dtype=torch.bfloat16),
        'i64': torch.tensor([10, 20, 30], dtype=torch.int64),
        'i32': torch.arange(16, dtype=torch.int32).reshape(1, 16),
        'bool': torch.tensor([True, False]),
        'scalar': torch.tensor(42),
        'empty': torch.empty(0, dtype=torch.bfloat16),
        'non_contig': torch.arange(12).reshape(3, 4).t(),
        'view': torch.arange(10)[2:6],
        'grad': torch.randn(2, requires_grad=True),
        'np': np.array([1, 2, 3], dtype=np.int32),
        'out': BatchedOutputs(
            next_token_ids=torch.tensor([7]),
            stopped=torch.tensor([False]),
            logits=torch.randn(1, 8, dtype=torch.bfloat16),
            ssm_state_access_id=9,
        ),
    }
    raw = fast_dumps(payload)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        restored = fast_loads(raw)
    non_writable = [w for w in caught if 'not writable' in str(w.message)]
    assert not non_writable

    for key in ('f32', 'f16', 'bf16', 'i64', 'i32', 'bool', 'scalar', 'empty', 'non_contig', 'view'):
        assert isinstance(restored[key], torch.Tensor)
        assert restored[key].dtype == payload[key].dtype
        assert restored[key].shape == payload[key].shape
        assert torch.equal(restored[key], payload[key])
    assert restored['grad'].requires_grad
    assert torch.equal(restored['grad'].detach(), payload['grad'].detach())
    assert np.array_equal(restored['np'], payload['np'])
    assert restored['out'].ssm_state_access_id == 9
    assert torch.equal(restored['out'].logits, payload['out'].logits)


def test_fast_dumps_cloudpickle_fallback_for_lambda():
    pytest.importorskip('cloudpickle')
    fn = lambda x: x + 3  # noqa: E731
    restored = fast_loads(fast_dumps({'fn': fn, 't': torch.tensor([1, 2])}))
    assert restored['fn'](4) == 7
    assert restored['t'].tolist() == [1, 2]


def test_fast_dumps_cloudpickle_fallback_for_main_and_conj_neg():
    pytest.importorskip('cloudpickle')

    class _MainCallable:
        def __call__(self, x):
            return x * 2

    _MainCallable.__module__ = '__main__'
    obj = _MainCallable()
    raw = fast_dumps({'fn': obj, 'conj': torch.tensor([1 + 2j]).conj(), 'neg': torch.tensor([1.0, -2.0]).neg()})
    restored = fast_loads(raw)
    assert restored['fn'](5) == 10
    assert torch.equal(restored['conj'], torch.tensor([1 - 2j]))
    assert torch.equal(restored['neg'], torch.tensor([-1.0, 2.0]))


def _echo_worker_proc(sock_path, rank, token, epoch, ready_q, mode='echo'):
    async def _run():
        in_q: asyncio.Queue = asyncio.Queue()

        def on_input(payload):
            in_q.put_nowait(payload)

        async def get_output():
            item = await in_q.get()
            if mode == 'fail':
                raise ValueError('boom from worker')
            if item.get('leader_only') and rank != 0:
                await asyncio.sleep(10)
            return {
                'rank': rank,
                'seq': item['seq'],
                'tensor': item.get('tensor'),
            }

        worker = LocalIPCWorker(sock_path, rank, token, epoch, on_input=on_input, get_output=get_output)
        ready_q.put((rank, os.getpid()))
        try:
            while not worker._closed:
                await asyncio.sleep(0.05)
        finally:
            await worker.close()

    asyncio.run(_run())


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_inline_large_shm_and_no_leak():
    ctx = mp.get_context('spawn')
    tp = 2
    server = LocalIPCServer(tp)
    sock_path, token = server.prepare_listen()
    sock_dir = os.path.dirname(sock_path)
    ready_q = ctx.Queue()
    shm_before = {name for name in os.listdir('/dev/shm') if not name.startswith('sem.mp-')}
    procs = [
        ctx.Process(target=_echo_worker_proc, args=(sock_path, r, token, server.epoch, ready_q)) for r in range(tp)
    ]
    for p in procs:
        p.start()
    try:
        server.accept_all(token, lambda: [ready_q.get(timeout=10) for _ in range(tp)], timeout=10.0)
        # Listening socket directory is removed immediately after accept.
        assert not os.path.exists(sock_dir)

        async def _run():
            # Small inline payload (<= 64 KiB)
            small_t = torch.tensor([1, 2, 3], dtype=torch.int64)
            server.send_all({'seq': 1, 'tensor': small_t})
            outs = await asyncio.gather(*[asyncio.wait_for(server.get(r), timeout=5.0) for r in range(tp)])
            for r, out in enumerate(outs):
                assert out['rank'] == r and out['seq'] == 1
                assert torch.equal(out['tensor'], small_t)

            # Large payload (> 64 KiB) -> SCM_RIGHTS anonymous SHM file shared across workers
            big_t = torch.randn(512, 512, dtype=torch.bfloat16)  # 512 KiB
            server.send_all({'seq': 2, 'tensor': big_t})
            outs = await asyncio.gather(*[asyncio.wait_for(server.get(r), timeout=5.0) for r in range(tp)])
            for r, out in enumerate(outs):
                assert out['rank'] == r and out['seq'] == 2
                assert out['tensor'].dtype == torch.bfloat16
                assert torch.equal(out['tensor'], big_t)

            # Epoch bump drops stale outputs buffered before sleep/wakeup
            server.send_all({'seq': 3, 'tensor': small_t})
            await asyncio.sleep(0.05)
            new_epoch = server.bump_epoch()
            assert new_epoch == 2
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(server.get(0), timeout=0.05)

        asyncio.run(_run())
    finally:
        server.close()
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=2)

    shm_after = {name for name in os.listdir('/dev/shm') if not name.startswith('sem.mp-')}
    assert shm_after == shm_before


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_worker_sigkill_and_error_fail_waiters():
    ctx = mp.get_context('spawn')

    # Case 1: worker killed while driver waits in get()
    server = LocalIPCServer(1)
    sock_path, token = server.prepare_listen()
    ready_q = ctx.Queue()
    p = ctx.Process(target=_echo_worker_proc, args=(sock_path, 0, token, server.epoch, ready_q))
    p.start()
    try:
        pids = []
        server.accept_all(token, lambda: pids.append(ready_q.get(timeout=10)[1]), timeout=10.0)

        async def _run_kill():
            task = asyncio.create_task(server.get(0))
            await asyncio.sleep(0.02)
            os.kill(pids[0], signal.SIGKILL)
            with pytest.raises(RuntimeError, match='disconnected|closed'):
                await asyncio.wait_for(task, timeout=2.0)

        asyncio.run(_run_kill())
    finally:
        server.close()
        p.join(timeout=5)

    # Case 2: worker raises inside get_output()
    server2 = LocalIPCServer(1)
    sock_path2, token2 = server2.prepare_listen()
    ready_q2 = ctx.Queue()
    p2 = ctx.Process(target=_echo_worker_proc, args=(sock_path2, 0, token2, server2.epoch, ready_q2, 'fail'))
    p2.start()
    try:
        server2.accept_all(token2, lambda: ready_q2.get(timeout=10), timeout=10.0)

        async def _run_err():
            server2.send_all({'seq': 1})
            with pytest.raises(RuntimeError, match='boom from worker'):
                await asyncio.wait_for(server2.get(0), timeout=2.0)

        asyncio.run(_run_err())
    finally:
        server2.close()
        p2.join(timeout=5)


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_connect_failure_and_ray_executor_fallback(monkeypatch):
    pytest.importorskip('ray')
    from lmdeploy.pytorch.engine.executor import ray_executor as mod

    # 1. Disabled via env
    ex = mod.RayExecutor.__new__(mod.RayExecutor)
    ex.workers = [Mock()]
    ex._local_ipc = None
    monkeypatch.setattr(mod._envs, 'ray_local_ipc', False)
    ex._try_start_local_ipc()
    assert ex._local_ipc is None

    # 2. Multi-node workers
    monkeypatch.setattr(mod._envs, 'ray_local_ipc', True)
    monkeypatch.setattr(mod.ray.util, 'get_node_ip_address', lambda: '10.0.0.1')
    monkeypatch.setattr(mod.ray, 'get', lambda refs, timeout=None: ['10.0.0.1', '10.0.0.2'])
    ex.workers = [Mock(), Mock()]
    ex._try_start_local_ipc()
    assert ex._local_ipc is None

    # 3. Same-node IP but attach_local_ipc fails (e.g. separate /tmp mount namespace)
    calls = {'n': 0}

    def _ray_get(refs, timeout=None):
        calls['n'] += 1
        if calls['n'] == 1:
            return ['10.0.0.1', '10.0.0.1']
        if calls['n'] == 2:
            raise OSError('No such file or directory')
        return [None, None]

    monkeypatch.setattr(mod.ray, 'get', _ray_get)
    ex._try_start_local_ipc()
    assert ex._local_ipc is None
    assert calls['n'] == 3  # detach_local_ipc called for cleanup


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_ray_executor_local_ipc_compact_and_leader_paths():
    pytest.importorskip('ray')
    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor

    class _FakeIPC:

        def __init__(self, outputs_per_rank):
            self.sent = []
            self.queues = [deque(outs) for outs in outputs_per_rank]
            self.gets = [0] * len(outputs_per_rank)

        def send_all(self, payload):
            self.sent.append(payload)

        async def get(self, rank):
            self.gets[rank] += 1
            return self.queues[rank].popleft()

    ex = RayExecutor.__new__(RayExecutor)
    ex.workers = [object(), object()]
    ex._output_steps = deque()
    ex._kv_output_aggregator = KVConnectorOutputAggregator(2)
    ex._local_ipc = _FakeIPC([
        [
            BatchedOutputs(torch.tensor([11]), torch.tensor([False]), ssm_state_access_id=None),
            BatchedOutputs(torch.tensor([22]), torch.tensor([False]), ssm_state_access_id=5),
        ],
        [
            BatchedOutputs(None, None, ssm_state_access_id=5),
        ],
    ])

    async def _run():
        # Legacy step -> leader only
        await ex.forward_async({'inputs': None})
        out1 = await ex.get_output_async()
        assert out1.next_token_ids.tolist() == [11]
        assert ex._local_ipc.gets == [1, 0]

        # Compact step -> all ranks
        await ex.forward_async({'inputs': None, 'cache_inputs': CacheCheckpointInputs(ssm_state_access_id=5)})
        out2 = await ex.get_output_async()
        assert out2.next_token_ids.tolist() == [22]
        assert out2.ssm_state_access_id == 5
        assert ex._local_ipc.gets == [2, 1]

    asyncio.run(_run())


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_worker_pause_and_resume_epoch():
    async def _run():
        server = LocalIPCServer(1)
        sock_path, token = server.prepare_listen()
        received = []
        out_q: asyncio.Queue = asyncio.Queue()
        worker_holder = {}

        def _connect():
            pass

        async def _setup():
            # Use a separate thread to run server.accept_all while worker connects on loop
            loop = asyncio.get_running_loop()
            fut = loop.run_in_executor(None, server.accept_all, token, _connect, 5.0)
            await asyncio.sleep(0.02)
            worker_holder['w'] = LocalIPCWorker(
                sock_path, 0, token, 1,
                on_input=received.append,
                get_output=out_q.get,
            )
            await fut

        await _setup()
        w = worker_holder['w']
        try:
            server.send_all('msg1')
            out_q.put_nowait('out1')
            assert await asyncio.wait_for(server.get(0), timeout=2.0) == 'out1'
            assert received == ['msg1']

            # Simulate sleep
            new_epoch = server.bump_epoch()
            await w.pause()
            # Late message sent under epoch 2 while paused must be ignored
            server.send_all('ignored_while_paused')
            await asyncio.sleep(0.03)
            assert received == ['msg1']

            # Resume under new epoch
            await w.resume(new_epoch)
            server.send_all('msg2')
            out_q.put_nowait('out2')
            assert await asyncio.wait_for(server.get(0), timeout=2.0) == 'out2'
            assert received == ['msg1', 'msg2']
        finally:
            await w.close()
            server.close()

    asyncio.run(_run())


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_on_input_error_and_stale_epoch_error():
    async def _run():
        # 1. Error frame from the active epoch must surface to waiters.
        server = LocalIPCServer(1)
        sock_path, token = server.prepare_listen()
        out_q: asyncio.Queue = asyncio.Queue()

        def _bad_input(payload):
            raise RuntimeError(f'bad input: {payload}')

        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(None, server.accept_all, token, lambda: None, 5.0)
        await asyncio.sleep(0.02)
        w = LocalIPCWorker(sock_path, 0, token, 1, on_input=_bad_input, get_output=out_q.get)
        await fut
        try:
            server.send_all('poison')
            with pytest.raises(RuntimeError, match='bad input: poison'):
                await asyncio.wait_for(server.get(0), timeout=2.0)
        finally:
            await w.close()
            server.close()

        # 2. Stale-epoch error frames must be ignored after epoch bump (e.g. sleep/wakeup).
        server2 = LocalIPCServer(1)
        sock_path2, token2 = server2.prepare_listen()
        out_q2: asyncio.Queue = asyncio.Queue()
        received2 = []

        def _maybe_bad_input(payload):
            if payload == 'poison':
                raise RuntimeError('stale poison')
            received2.append(payload)

        fut2 = loop.run_in_executor(None, server2.accept_all, token2, lambda: None, 5.0)
        await asyncio.sleep(0.02)
        w2 = LocalIPCWorker(sock_path2, 0, token2, 1, on_input=_maybe_bad_input, get_output=out_q2.get)
        await fut2
        try:
            server2.send_all('poison')
            new_epoch = server2.bump_epoch()
            await asyncio.sleep(0.05)
            await w2.resume(new_epoch)
            server2.send_all('ok_after_bump')
            out_q2.put_nowait('res_epoch2')
            assert await asyncio.wait_for(server2.get(0), timeout=2.0) == 'res_epoch2'
            assert received2 == ['ok_after_bump']
        finally:
            await w2.close()
            server2.close()

    asyncio.run(_run())


def test_ray_executor_failed_sleep_keeps_epoch():
    pytest.importorskip('ray')
    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor

    ex = RayExecutor.__new__(RayExecutor)
    ex._output_steps = deque([(False, None)])
    ex._kv_output_aggregator = KVConnectorOutputAggregator(1)
    ipc = Mock(epoch=3)
    ex._local_ipc = ipc

    async def _fail_sleep(method, args):
        raise RuntimeError('sleep failed')

    ex.collective_rpc_async = _fail_sleep
    with pytest.raises(RuntimeError, match='sleep failed'):
        asyncio.run(ex.sleep(1))
    ipc.bump_epoch.assert_not_called()
    assert len(ex._output_steps) == 1


def test_ray_worker_wrapper_sleep_pauses_outputs_then_inputs_and_recovers():
    pytest.importorskip('ray')
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from lmdeploy.pytorch.engine.executor.ray_executor import RayWorkerWrapper

    # 1. Early failure before sleeping resumes local IPC without pausing inputs.
    wrapper = RayWorkerWrapper.__new__(RayWorkerWrapper)
    ipc = SimpleNamespace(epoch=4, pause_outputs=AsyncMock(), pause=AsyncMock(), resume=AsyncMock())
    wrapper._local_ipc = ipc
    wrapper.model_agent = SimpleNamespace(
        state=SimpleNamespace(is_sleeping=False),
        sleep=AsyncMock(side_effect=NotImplementedError('memdecode unsupported')),
    )

    with pytest.raises(NotImplementedError, match='memdecode unsupported'):
        asyncio.run(wrapper.sleep(1))
    ipc.pause_outputs.assert_awaited_once_with()
    ipc.pause.assert_not_awaited()
    ipc.resume.assert_awaited_once_with(4)

    # 2. Normal sleep calls pause_outputs() BEFORE super().sleep() and pause() AFTER.
    events = []

    async def _pause_outputs():
        events.append('pause_outputs')

    async def _agent_sleep(level):
        events.append(f'agent_sleep:{level}')

    async def _pause():
        events.append('pause')

    wrapper2 = RayWorkerWrapper.__new__(RayWorkerWrapper)
    wrapper2._local_ipc = SimpleNamespace(
        epoch=5,
        pause_outputs=_pause_outputs,
        pause=_pause,
        resume=AsyncMock(),
    )
    wrapper2.model_agent = SimpleNamespace(
        state=SimpleNamespace(is_sleeping=True),
        sleep=_agent_sleep,
    )
    asyncio.run(wrapper2.sleep(2))
    assert events == ['pause_outputs', 'agent_sleep:2', 'pause']

    # 3. weight_version is forwarded through both RayExecutor.sleep and RayWorkerWrapper.sleep.
    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor

    calls = []
    wrapper3 = RayWorkerWrapper.__new__(RayWorkerWrapper)
    wrapper3._local_ipc = SimpleNamespace(epoch=6, pause_outputs=AsyncMock(), pause=AsyncMock(), resume=AsyncMock())
    wrapper3.model_agent = SimpleNamespace(
        state=SimpleNamespace(is_sleeping=True),
        sleep=AsyncMock(side_effect=lambda level, weight_version=None: calls.append((level, weight_version))),
    )
    asyncio.run(wrapper3.sleep(1, weight_version='v2'))
    assert calls == [(1, 'v2')]
    wrapper3._local_ipc.pause_outputs.assert_awaited_once_with()
    wrapper3._local_ipc.pause.assert_awaited_once_with()

    ex = RayExecutor.__new__(RayExecutor)
    ex._output_steps = deque([(False, None)])
    ex._kv_output_aggregator = KVConnectorOutputAggregator(1)
    ex._local_ipc = Mock(epoch=6)
    ex.collective_rpc_async = AsyncMock()
    asyncio.run(ex.sleep(1, weight_version='v2'))
    ex.collective_rpc_async.assert_awaited_once_with('sleep', (1, 'v2'))
    ex._local_ipc.bump_epoch.assert_called_once_with()
    assert len(ex._output_steps) == 0


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_send_all_propagates_cross_loop_error():
    server = LocalIPCServer(1)
    loop1 = asyncio.new_event_loop()
    try:
        server.ensure_loop(loop1)

        async def _send_on_other_loop():
            server.send_all('hello')

        with pytest.raises(RuntimeError, match='cannot be moved across event loops'):
            asyncio.run(_send_on_other_loop())
    finally:
        server.close()
        loop1.close()


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_prepare_listen_handles_long_tmpdir(monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, 'gettempdir', lambda: '/tmp/' + 'a' * 120)
    server = LocalIPCServer(1)
    try:
        sock_path, token = server.prepare_listen()
        assert len(sock_path.encode('utf-8')) < 104
        assert len(token) == 16
        assert os.path.exists(sock_path)
    finally:
        server.close()


def test_fast_dumps_loads_uint_and_fp8_dtypes():
    """Cover uint16/32/64 (e.g. R3 routed_experts), bfloat16 scalars, and
    FP8/FP4 dtypes."""
    payload = {
        'bf16_scalar': torch.tensor(1.5, dtype=torch.bfloat16),
        'bf16_noncontig': torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).t(),
        'bf16_empty_2d': torch.empty((0, 4), dtype=torch.bfloat16),
    }
    for name in ('uint16', 'uint32', 'uint64'):
        dt = getattr(torch, name, None)
        if dt is None:
            continue
        base = torch.arange(24, dtype=torch.int64).to(dt).reshape(4, 6)
        payload[f'{name}_contig'] = base
        payload[f'{name}_noncontig'] = base.t()
        payload[f'{name}_view'] = base[1:3, :]
        payload[f'{name}_scalar'] = torch.tensor(7, dtype=torch.int64).to(dt)
        payload[f'{name}_empty'] = torch.empty((0, 6), dtype=dt)
        payload[f'{name}_expanded'] = base[:1, :].expand(3, 6)

    for name in ('float8_e4m3fn', 'float8_e5m2', 'float8_e8m0fnu', 'float4_e2m1fn_x2'):
        dt = getattr(torch, name, None)
        if dt is None:
            continue
        raw = torch.arange(12, dtype=torch.uint8).view(dt).reshape(3, 4)
        payload[f'{name}_contig'] = raw
        payload[f'{name}_noncontig'] = raw.t()
        payload[f'{name}_scalar'] = torch.tensor([5], dtype=torch.uint8).view(dt).reshape(())
        payload[f'{name}_empty'] = torch.empty((0, 4), dtype=dt)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        restored = fast_loads(fast_dumps(payload))
    assert not [w for w in caught if 'not writable' in str(w.message)]

    for key, expected in payload.items():
        actual = restored[key]
        assert isinstance(actual, torch.Tensor), key
        assert actual.dtype == expected.dtype, key
        assert actual.shape == expected.shape, key
        exp_bytes = expected.contiguous().reshape(-1).view(torch.uint8)
        act_bytes = actual.contiguous().reshape(-1).view(torch.uint8)
        assert torch.equal(act_bytes, exp_bytes), key


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_routed_experts_uint16_inline_and_shm():
    """Verify BatchedOutputs-like uint16 routed_experts over both inline and
    SHM frames."""
    if not hasattr(torch, 'uint16'):
        pytest.skip('torch.uint16 not supported')
    ctx = mp.get_context('spawn')
    server = LocalIPCServer(1)
    sock_path, token = server.prepare_listen()
    ready_q = ctx.Queue()
    p = ctx.Process(target=_echo_worker_proc, args=(sock_path, 0, token, server.epoch, ready_q))
    p.start()
    try:
        server.accept_all(token, lambda: ready_q.get(timeout=10), timeout=10.0)

        async def _run():
            # Inline uint16 routed_experts (<= 64 KiB)
            small_re = torch.arange(4 * 8 * 8, dtype=torch.int64).to(torch.uint16).reshape(4, 8, 8)
            server.send_all({'seq': 1, 'tensor': small_re})
            out1 = await asyncio.wait_for(server.get(0), timeout=5.0)
            assert out1['tensor'].dtype == torch.uint16
            assert torch.equal(out1['tensor'].view(torch.uint8), small_re.view(torch.uint8))

            # Large uint16 routed_experts (> 64 KiB -> SCM_RIGHTS SHM frame)
            big_re = (torch.arange(256 * 40 * 8, dtype=torch.int64) % 384).to(torch.uint16).reshape(256, 40, 8)
            server.send_all({'seq': 2, 'tensor': big_re})
            out2 = await asyncio.wait_for(server.get(0), timeout=5.0)
            assert out2['tensor'].dtype == torch.uint16
            assert out2['tensor'].shape == big_re.shape
            assert torch.equal(out2['tensor'].view(torch.uint8), big_re.view(torch.uint8))

            # Large uint16 + lambda in one SHM payload (exercises _CloudFastPickler end-to-end across processes)
            pytest.importorskip('cloudpickle')
            server.send_all({'seq': 3, 'fn': lambda x: x + 1, 'tensor': big_re})
            out3 = await asyncio.wait_for(server.get(0), timeout=5.0)
            assert out3['seq'] == 3
            assert out3['tensor'].dtype == torch.uint16
            assert torch.equal(out3['tensor'].view(torch.uint8), big_re.view(torch.uint8))

        asyncio.run(_run())
    finally:
        server.close()
        p.join(timeout=5)
        if p.is_alive():
            p.kill()
            p.join(timeout=2)


def test_fast_dumps_cloudpickle_mixed_with_uint_and_fp8_tensors():
    """Verify cloudpickle fallback (lambda/__main__) still handles uint16/32/64
    & FP8/FP4 tensors."""
    pytest.importorskip('cloudpickle')
    from lmdeploy.pytorch.engine.executor.ray_local_ipc import (
        _fast_dumps_buffer,
        _rebuild_tensor_from_raw,
    )

    class _MainLogitsProc:

        def __init__(self, table):
            self.table = table

        def __call__(self, x):
            return x + int(self.table.reshape(-1)[0].to(torch.int64))

    _MainLogitsProc.__module__ = '__main__'

    tensors = {
        'bf16_scalar': torch.tensor(2.5, dtype=torch.bfloat16),
        'quantized': torch.quantize_per_tensor(torch.tensor([1.0, -2.0]), 0.1, 10, torch.quint8),
    }
    for name in ('uint16', 'uint32', 'uint64'):
        dt = getattr(torch, name, None)
        if dt is not None:
            t = torch.arange(12, dtype=torch.int64).to(dt).reshape(3, 4)
            tensors[f'{name}_contig'] = t
            tensors[f'{name}_noncontig'] = t.t()
    for name in ('float8_e4m3fn', 'float8_e5m2', 'float8_e4m3fnuz', 'float8_e5m2fnuz', 'float8_e8m0fnu',
                 'float4_e2m1fn_x2'):
        dt = getattr(torch, name, None)
        if dt is not None:
            t = torch.arange(12, dtype=torch.uint8).view(dt).reshape(3, 4)
            tensors[f'{name}_contig'] = t
            tensors[f'{name}_noncontig'] = t.t()

    payload = {
        'fn': lambda x: x * 3,
        'proc': _MainLogitsProc(tensors.get('uint16_contig', torch.tensor([5], dtype=torch.int64))),
        'tensors': tensors,
    }

    for use_buffer in (False, True):
        if use_buffer:
            raw, buf = _fast_dumps_buffer(payload)
            try:
                restored = fast_loads(raw)
            finally:
                if isinstance(raw, memoryview):
                    raw.release()
                if buf is not None:
                    buf.close()
        else:
            restored = fast_loads(fast_dumps(payload))

        assert restored['fn'](4) == 12
        assert restored['proc'](10) == 10
        for key, expected in tensors.items():
            actual = restored['tensors'][key]
            assert actual.dtype == expected.dtype, key
            assert actual.shape == expected.shape, key
            if expected.is_quantized:
                assert torch.equal(actual.dequantize(), expected.dequantize()), key
            else:
                assert torch.equal(
                    actual.contiguous().reshape(-1).view(torch.uint8),
                    expected.contiguous().reshape(-1).view(torch.uint8),
                ), key

    # Read-only raw buffer and invalid dtype checks on _rebuild_tensor_from_raw.
    ro = np.array([1, 0, 2, 0], dtype=np.uint8)
    ro.setflags(write=False)
    rebuilt = _rebuild_tensor_from_raw(ro, (2,), torch.uint16 if hasattr(torch, 'uint16') else torch.int16)
    assert rebuilt.shape == (2,)
    with pytest.raises(ValueError, match='Expected uint8'):
        _rebuild_tensor_from_raw(np.array([1, 2], dtype=np.int16), (2,), torch.int16)


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_pause_outputs_allows_inflight_input_before_pause():
    """Verify pause_outputs() keeps delivering current-epoch inputs until
    pause() after sleep settles."""
    async def _run():
        server = LocalIPCServer(1)
        sock_path, token = server.prepare_listen()
        received = []
        in_event = asyncio.Event()
        out_q: asyncio.Queue = asyncio.Queue()

        def _on_input(payload):
            received.append(payload)
            in_event.set()

        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(None, server.accept_all, token, lambda: None, 5.0)
        await asyncio.sleep(0.02)
        w = LocalIPCWorker(sock_path, 0, token, 1, on_input=_on_input, get_output=out_q.get)
        await fut
        try:
            # Pause outputs before sleep: output push stops, but committed step N+1 still arrives.
            await w.pause_outputs()
            out_q.put_nowait('suppressed_output')
            server.send_all('inflight_step_n_plus_1')
            await asyncio.wait_for(in_event.wait(), timeout=2.0)
            assert received == ['inflight_step_n_plus_1']
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(server.get(0), timeout=0.05)

            # After sleep settles, pause() drops further inputs until resume(new_epoch).
            await w.pause()
            server.send_all('dropped_while_sleeping')
            await asyncio.sleep(0.03)
            assert received == ['inflight_step_n_plus_1']

            # Wakeup resumes both input delivery and output pushing under epoch 2.
            new_epoch = server.bump_epoch()
            while not out_q.empty():
                out_q.get_nowait()
            await w.resume(new_epoch)
            server.send_all('post_wakeup_step')
            out_q.put_nowait('post_wakeup_out')
            assert await asyncio.wait_for(server.get(0), timeout=2.0) == 'post_wakeup_out'
            assert received == ['inflight_step_n_plus_1', 'post_wakeup_step']
        finally:
            await w.close()
            server.close()

    asyncio.run(_run())


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
@pytest.mark.parametrize('fail_rank', [1, 0])
@pytest.mark.parametrize('use_shm', [False, True])
def test_local_ipc_send_all_sync_broken_pipe_raises_and_releases_shm(monkeypatch, fail_rank, use_shm):
    """Verify synchronous BrokenPipeError raises from send_all() and cleanly
    closes SHM refs without leak or negative refcount."""
    import socket

    from lmdeploy.pytorch.engine.executor import ray_local_ipc as mod

    created_refs = []
    orig_shared_ref = mod._SharedFileRef

    class _TrackedSharedFileRef(orig_shared_ref):

        def __init__(self, file_obj, refs: int):
            super().__init__(file_obj, refs)
            self.raw_file = file_obj
            created_refs.append(self)

    monkeypatch.setattr(mod, '_SharedFileRef', _TrackedSharedFileRef)

    server = LocalIPCServer(2)
    pairs = [socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET) for _ in range(2)]
    try:
        for rank, (drv_sock, wrk_sock) in enumerate(pairs):
            drv_sock.setblocking(False)
            wrk_sock.setblocking(False)
            server._channels[rank] = mod._AsyncSeqPacketChannel(
                drv_sock,
                on_frame=lambda kind, ep, payload, r=rank: server._on_worker_frame(r, kind, ep, payload),
                on_error=lambda exc, r=rank: server._on_channel_error(r, exc),
            )
        # Closing the peer triggers synchronous BrokenPipeError on send_nowait.
        pairs[fail_rank][1].close()
        payload = b'x' * (server._inline_max + 4096) if use_shm else {'seq': 1}
        with pytest.raises(RuntimeError, match=f'rank {fail_rank} disconnected'):
            server.send_all(payload)
        assert server._error is not None
        if use_shm:
            assert len(created_refs) == 1
            ref = created_refs[0]
            assert ref._refs == 0
            assert ref.file is None
            assert ref.raw_file.closed
        else:
            assert created_refs == []
    finally:
        server.close()
        for drv_sock, wrk_sock in pairs:
            drv_sock.close()
            wrk_sock.close()


def test_ray_executor_init_and_local_ipc_partial_submit_state(monkeypatch):
    """Verify RayExecutor initializes _prev_out/may_partially_submit and tracks
    partial submit across local IPC and Ray RPC paths."""
    pytest.importorskip('ray')
    from types import SimpleNamespace

    from lmdeploy.pytorch.engine.executor import ray_executor as mod

    fake_worker = Mock()
    fake_worker.init_process_group.remote.return_value = 'pg_ref'
    fake_worker.warmup_dist.remote.return_value = 'warmup_ref'

    monkeypatch.setattr(mod.ExecutorBase, '__init__', lambda self, **kwargs: setattr(self, 'dp', 1)
                        or setattr(self, 'dist_config', kwargs['dist_config']))
    monkeypatch.setattr(mod, 'RayContext', lambda *args, **kwargs: SimpleNamespace(get_placement_group=lambda: None))
    monkeypatch.setattr(mod, '_get_master_addr', lambda: '127.0.0.1')
    monkeypatch.setattr(mod, '_get_master_port', lambda: 29500)
    monkeypatch.setattr(mod.RayExecutor, '_init_workers_ray', lambda self, pg, kwargs: [fake_worker])
    monkeypatch.setattr(mod.RayExecutor, '_init_distributed_environment_by_device', lambda self, device_type: None)
    monkeypatch.setattr(mod.ray, 'get', lambda refs, timeout=None: refs)

    ex = mod.RayExecutor(
        model_path='dummy',
        model_config=SimpleNamespace(),
        cache_config=SimpleNamespace(),
        backend_config=SimpleNamespace(moe_backend=None),
        dist_config=SimpleNamespace(attn_tp=1, dp=1, dp_rank=0, world_size=1),
        misc_config=SimpleNamespace(),
        device_type='cpu',
    )
    assert ex._prev_inputs is None
    assert ex._prev_out is None
    assert ex.may_partially_submit is False

    # 1. Under _local_ipc, forward_async sets may_partially_submit=True BEFORE send_all()
    #    and keeps _prev_out=None on both success and synchronous failure.
    observed_flags = []

    class _CheckingIPC:

        def __init__(self, *, fail: bool = False):
            self.fail = fail

        def send_all(self, payload):
            observed_flags.append((ex.may_partially_submit, ex._prev_out))
            if self.fail:
                raise RuntimeError('Local IPC worker rank 1 disconnected')

    ex._local_ipc = _CheckingIPC(fail=False)
    asyncio.run(ex.forward_async({'inputs': None}))
    assert observed_flags == [(True, None)]
    assert ex.may_partially_submit is True
    assert ex._prev_out is None
    assert len(ex._output_steps) == 1

    ex._local_ipc = _CheckingIPC(fail=True)
    with pytest.raises(RuntimeError, match='rank 1 disconnected'):
        asyncio.run(ex.forward_async({'inputs': None}))
    assert observed_flags == [(True, None), (True, None)]
    assert ex.may_partially_submit is True
    assert ex._prev_out is None
    assert len(ex._output_steps) == 1

    # 2. Under Ray RPC fallback, failure before remote dispatch leaves may_partially_submit=False,
    #    and dispatch flips it to True right before worker.forward_async.remote().
    ex._local_ipc = None
    ex.dag = object()
    monkeypatch.setattr(mod.ray, 'put', Mock(side_effect=RuntimeError('put failed')))
    with pytest.raises(RuntimeError, match='put failed'):
        asyncio.run(ex.forward_async({'inputs': None}))
    assert ex.may_partially_submit is False
    assert ex._prev_out is None

    remote_flags = []

    def _remote(ref):
        remote_flags.append(ex.may_partially_submit)
        return 'out_ref'

    fake_worker.forward_async.remote.side_effect = _remote
    monkeypatch.setattr(mod.ray, 'put', lambda obj: 'in_ref')
    asyncio.run(ex.forward_async({'inputs': None}))
    assert remote_flags == [True]
    assert ex.may_partially_submit is True
    assert ex._prev_out == ['out_ref']


def test_fast_dumps_loads_singleton_non_unit_stride_views():
    """Cover singleton/empty views with non-unit or zero strides across dtypes
    and cloudpickle fallback."""
    from lmdeploy.pytorch.engine.executor.ray_local_ipc import _fast_dumps_buffer

    payload = {
        'bf16_step8': torch.arange(8, dtype=torch.bfloat16)[::8],
        'bf16_offset_step8': torch.arange(16, dtype=torch.bfloat16)[3::8][:1],
        'bf16_2d_singleton': torch.arange(16, dtype=torch.bfloat16).reshape(2, 8)[:1, ::8],
        'bf16_empty_step8': torch.arange(8, dtype=torch.bfloat16)[::8][:0],
        'bf16_expand1': torch.tensor(1.5, dtype=torch.bfloat16).expand(1),
        'bf16_expand1x1': torch.tensor(2.5, dtype=torch.bfloat16).expand(1, 1),
        'bf16_scalar_view': torch.arange(8, dtype=torch.bfloat16)[::8][0],
        'f32_step8': torch.arange(8, dtype=torch.float32)[::8],
        'f32_2d_singleton': torch.arange(16, dtype=torch.float32).reshape(2, 8)[:1, ::8],
        'i64_step8': torch.arange(8, dtype=torch.int64)[::8],
        'i64_2d_singleton': torch.arange(16, dtype=torch.int64).reshape(2, 8)[:1, ::8],
    }
    for name in ('uint16', 'uint32', 'uint64'):
        dt = getattr(torch, name, None)
        if dt is None:
            continue
        payload[f'{name}_step8'] = torch.arange(8, dtype=torch.int64).to(dt)[::8]
        payload[f'{name}_2d_singleton'] = torch.arange(16, dtype=torch.int64).to(dt).reshape(2, 8)[:1, ::8]

    for name in ('float8_e4m3fn', 'float8_e5m2', 'float8_e4m3fnuz', 'float8_e5m2fnuz', 'float8_e8m0fnu',
                 'float4_e2m1fn_x2'):
        dt = getattr(torch, name, None)
        if dt is None:
            continue
        base = torch.arange(16, dtype=torch.uint8).view(dt)
        payload[f'{name}_step8'] = base[:8][::8]
        payload[f'{name}_2d_singleton'] = base.reshape(2, 8)[:1, ::8]
        payload[f'{name}_empty_step8'] = base[:8][::8][:0]

    assert payload['bf16_step8'].is_contiguous()
    assert payload['bf16_step8'].stride() == (8, )
    assert payload['bf16_2d_singleton'].is_contiguous()
    assert payload['bf16_2d_singleton'].stride() == (8, 8)

    def _assert_equal_tensors(restored_map):
        for key, expected in payload.items():
            actual = restored_map[key]
            assert isinstance(actual, torch.Tensor), key
            assert actual.dtype == expected.dtype, key
            assert actual.shape == expected.shape, key
            exp_buf = torch.empty(expected.numel(), dtype=expected.dtype)
            if expected.numel() > 0:
                exp_buf.copy_(expected.reshape(-1))
            act_buf = torch.empty(actual.numel(), dtype=actual.dtype)
            if actual.numel() > 0:
                act_buf.copy_(actual.reshape(-1))
            assert torch.equal(act_buf.view(torch.uint8), exp_buf.view(torch.uint8)), key

    # 1. fast_dumps
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _assert_equal_tensors(fast_loads(fast_dumps(payload)))
    assert not [w for w in caught if 'not writable' in str(w.message)]

    # 2. _fast_dumps_buffer
    raw, buf = _fast_dumps_buffer(payload)
    try:
        _assert_equal_tensors(fast_loads(raw))
    finally:
        if isinstance(raw, memoryview):
            raw.release()
        if buf is not None:
            buf.close()

    # 3. Cloudpickle fallback path with the same singleton strided views
    pytest.importorskip('cloudpickle')
    mixed = {'fn': lambda x: x + 1, 'tensors': payload}
    restored_mixed = fast_loads(fast_dumps(mixed))
    assert restored_mixed['fn'](4) == 5
    _assert_equal_tensors(restored_mixed['tensors'])


@pytest.mark.parametrize('err_code', [errno.ENOSPC, errno.ENOENT, errno.EACCES, errno.EROFS])
def test_encode_frame_shm_fallback_errnos(monkeypatch, err_code):
    """Verify _encode_frame falls back to disk-backed TemporaryFile on /dev/shm
    capacity/permission errors and closes the failed /dev/shm file."""
    import tempfile

    from lmdeploy.pytorch.engine.executor import ray_local_ipc as mod

    orig_temp_file = tempfile.TemporaryFile
    shm_files_closed = []
    fallback_dirs = []

    class _FailingShmFile:

        def __init__(self):
            self.closed = False

        def write(self, data):
            raise OSError(err_code, os.strerror(err_code))

        def flush(self):
            pass

        def close(self):
            self.closed = True
            shm_files_closed.append(True)

    def _patched_temp_file(*args, **kwargs):
        if kwargs.get('dir') == mod._SHM_DIR:
            return _FailingShmFile()
        fallback_dirs.append(kwargs.get('dir'))
        return orig_temp_file(*args, **kwargs)

    monkeypatch.setattr(mod.tempfile, 'TemporaryFile', _patched_temp_file)

    payload = b'A' * 4096
    header, tmp_file = mod._encode_frame(1, payload, mod._KIND_INLINE, inline_max=1024)
    try:
        assert shm_files_closed == [True]
        assert len(fallback_dirs) == 1
        assert tmp_file is not None
        kind, epoch, size = mod._HEADER_STRUCT.unpack(header)
        assert (kind, epoch, size) == (mod._KIND_SHM_FD, 1, len(payload))
        tmp_file.seek(0)
        assert tmp_file.read() == payload
    finally:
        if tmp_file is not None:
            tmp_file.close()

    # Unrelated OSError must still close the /dev/shm file and propagate.
    shm_files_closed.clear()

    def _patched_unrelated_error(*args, **kwargs):
        if kwargs.get('dir') == mod._SHM_DIR:
            f = _FailingShmFile()

            def _bad_write(_data):
                raise OSError(errno.EIO, 'synthetic I/O error')

            f.write = _bad_write
            return f
        raise AssertionError('Should not fall back on unrelated OSError')

    monkeypatch.setattr(mod.tempfile, 'TemporaryFile', _patched_unrelated_error)
    with pytest.raises(OSError, match='synthetic I/O error'):
        mod._encode_frame(1, payload, mod._KIND_INLINE, inline_max=1024)
    assert shm_files_closed == [True]


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_shm_enospc_fallback_live_channel(monkeypatch):
    """Simulate ENOSPC on /dev/shm during a live large-tensor send and verify
    the payload succeeds via disk-backed SCM_RIGHTS fallback and subsequent
    frames keep working."""
    import tempfile

    from lmdeploy.pytorch.engine.executor import ray_local_ipc as mod

    orig_temp_file = tempfile.TemporaryFile
    shm_attempts = []
    disk_fallbacks = []

    class _LimitedShmFile:

        def __init__(self, real_file, limit_bytes: int):
            self._real = real_file
            self._limit = limit_bytes
            self._written = 0
            self.closed = False

        def write(self, data):
            if self._written + len(data) > self._limit:
                # Simulate a partial write followed by ENOSPC on tmpfs.
                rem = max(0, self._limit - self._written)
                if rem > 0:
                    self._real.write(memoryview(data)[:rem])
                    self._written += rem
                raise OSError(errno.ENOSPC, 'No space left on device')
            n = self._real.write(data)
            self._written += len(data)
            return n

        def flush(self):
            self._real.flush()

        def fileno(self):
            return self._real.fileno()

        def close(self):
            self.closed = True
            self._real.close()

    def _patched_temp_file(*args, **kwargs):
        if kwargs.get('dir') == mod._SHM_DIR:
            wrapped = _LimitedShmFile(orig_temp_file(*args, **kwargs), limit_bytes=128 * 1024)
            shm_attempts.append(wrapped)
            return wrapped
        disk_file = orig_temp_file(*args, **kwargs)
        disk_fallbacks.append(disk_file)
        return disk_file

    monkeypatch.setattr(mod.tempfile, 'TemporaryFile', _patched_temp_file)

    async def _run():
        server = LocalIPCServer(1)
        sock_path, token = server.prepare_listen()
        in_q: asyncio.Queue = asyncio.Queue()

        async def _get_output():
            item = await in_q.get()
            return {'seq': item['seq'], 'tensor': item['tensor']}

        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(None, server.accept_all, token, lambda: None, 5.0)
        await asyncio.sleep(0.02)
        worker = LocalIPCWorker(sock_path, 0, token, 1, on_input=in_q.put_nowait, get_output=_get_output)
        await fut
        try:
            # Large tensor (> 128 KiB limit) exercises ENOSPC fallback on both
            # driver->worker and worker->driver SCM_RIGHTS transfers.
            large_t = torch.randn(256, 512, dtype=torch.float16)  # 256 KiB
            server.send_all({'seq': 1, 'tensor': large_t})
            out1 = await asyncio.wait_for(server.get(0), timeout=5.0)
            assert out1['seq'] == 1
            assert out1['tensor'].dtype == torch.float16
            assert torch.equal(out1['tensor'], large_t)

            # Both failed /dev/shm attempts must have been closed immediately,
            # and disk-backed fallback files must have been used.
            assert len(shm_attempts) == 2
            assert all(f.closed for f in shm_attempts)
            assert len(disk_fallbacks) == 2

            # Subsequent inline frame and another large frame still succeed on
            # the exact same live channel (worker output loop stayed healthy).
            small_t = torch.tensor([42], dtype=torch.int64)
            server.send_all({'seq': 2, 'tensor': small_t})
            out2 = await asyncio.wait_for(server.get(0), timeout=5.0)
            assert out2['seq'] == 2
            assert torch.equal(out2['tensor'], small_t)

            large_t2 = torch.randn(256, 512, dtype=torch.bfloat16)
            server.send_all({'seq': 3, 'tensor': large_t2})
            out3 = await asyncio.wait_for(server.get(0), timeout=5.0)
            assert out3['seq'] == 3
            assert torch.equal(out3['tensor'], large_t2)
            assert all(f.closed for f in shm_attempts)
        finally:
            await worker.close()
            server.close()

    asyncio.run(_run())
    assert all(f.closed for f in disk_fallbacks)


@pytest.mark.skipif(not is_local_ipc_supported(), reason='Linux AF_UNIX SOCK_SEQPACKET + /dev/shm required')
def test_local_ipc_concurrent_get_wakes_all_waiters_on_disconnect_and_close():
    """Verify multiple concurrent server.get() waiters all wake and raise on
    worker disconnect, _mark_failed(), and server.close()."""

    async def _connect_pair():
        server = LocalIPCServer(1)
        sock_path, token = server.prepare_listen()
        out_q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(None, server.accept_all, token, lambda: None, 5.0)
        await asyncio.sleep(0.02)
        worker = LocalIPCWorker(sock_path, 0, token, 1, on_input=lambda _: None, get_output=out_q.get)
        await fut
        return server, worker

    async def _run():
        # Case A: Two concurrent server.get(0) tasks both wake & raise on worker disconnect.
        server1, worker1 = await _connect_pair()
        try:
            t1 = asyncio.create_task(server1.get(0))
            t2 = asyncio.create_task(server1.get(0))
            await asyncio.sleep(0.02)
            assert not t1.done() and not t2.done()
            await worker1.close()
            results = await asyncio.wait_for(asyncio.gather(t1, t2, return_exceptions=True), timeout=2.0)
            for res in results:
                assert isinstance(res, RuntimeError)
                assert 'disconnected' in str(res) or 'closed' in str(res)
            # Subsequent get() also raises immediately.
            with pytest.raises(RuntimeError, match='disconnected|closed'):
                await asyncio.wait_for(server1.get(0), timeout=1.0)
        finally:
            await worker1.close()
            server1.close()

        # Case B: Two concurrent server.get(0) tasks both wake & raise on _mark_failed().
        server2, worker2 = await _connect_pair()
        try:
            t1 = asyncio.create_task(server2.get(0))
            t2 = asyncio.create_task(server2.get(0))
            await asyncio.sleep(0.02)
            server2._mark_failed(RuntimeError('synthetic rank failure'))
            results = await asyncio.wait_for(asyncio.gather(t1, t2, return_exceptions=True), timeout=2.0)
            for res in results:
                assert isinstance(res, RuntimeError)
                assert 'synthetic rank failure' in str(res)
        finally:
            await worker2.close()
            server2.close()

        # Case C: Two concurrent server.get(0) tasks both wake & raise cleanly on server.close().
        server3, worker3 = await _connect_pair()
        try:
            t1 = asyncio.create_task(server3.get(0))
            t2 = asyncio.create_task(server3.get(0))
            await asyncio.sleep(0.02)
            assert not t1.done() and not t2.done()
            # server.close() must complete without raising while waking all waiters.
            server3.close()
            results = await asyncio.wait_for(asyncio.gather(t1, t2, return_exceptions=True), timeout=2.0)
            for res in results:
                assert isinstance(res, RuntimeError)
                assert 'closed' in str(res)
            with pytest.raises(RuntimeError, match='closed'):
                await asyncio.wait_for(server3.get(0), timeout=1.0)
        finally:
            await worker3.close()
            server3.close()

    asyncio.run(_run())
