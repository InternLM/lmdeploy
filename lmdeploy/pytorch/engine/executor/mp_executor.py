# Copyright (c) OpenMMLab. All rights reserved.
# modify from vLLM: https://github.com/vllm-project/vllm/blob/main/vllm/v1/executor/multiproc_executor.py
import asyncio
import multiprocessing.shared_memory as shared_memory
import os
import pickle
import signal
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from multiprocessing.context import SpawnContext
from time import monotonic
from typing import Any
from uuid import uuid4

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lmdeploy.pytorch.backends.selector import init_backend
from lmdeploy.pytorch.config import BackendConfig, CacheConfig, DistConfig, MiscConfig, ModelConfig, SpecDecodeConfig
from lmdeploy.pytorch.engine.weight_update import WeightUpdateState, aggregate_weight_update_state
from lmdeploy.utils import get_logger, try_import_deeplink

from .base import ExecutorBase, _WorkerCachePlanSizes
from .base_worker import WorkerWrapperBase
from .dist_utils import find_available_port, setup_master_addr

logger = get_logger('lmdeploy')

_VERSION_VOTE_TIMEOUT = 30.0

# 1m shared memory
SHARED_BLOCK_SIZE = 1 << 20
# num shared block
NUM_SHARED_BLOCK = 32
# data size
HEAD_SIZE = 8
# block real size
SHARED_BLOCK_REAL_SIZE = SHARED_BLOCK_SIZE + HEAD_SIZE


def get_num_packages(data_size):
    """Get num packages."""
    return (data_size + SHARED_BLOCK_SIZE - 1) // SHARED_BLOCK_SIZE


class Notifier:

    def __init__(self, num_receiver: int, mp_ctx: SpawnContext):
        self.events = [mp_ctx.Event() for _ in range(NUM_SHARED_BLOCK)]
        self.bar = mp_ctx.Barrier(num_receiver + 1)
        self._event_id = 0

    def _update_event_id(self):
        self._event_id = (self._event_id + 1) % NUM_SHARED_BLOCK

    def set(self):
        self.events[self._event_id].set()
        if self._event_id == NUM_SHARED_BLOCK - 1:
            self.bar.wait()
            [event.clear() for event in self.events]
            self.bar.wait()
        self._update_event_id()

    async def set_async(self):
        event_loop = asyncio.get_event_loop()
        self.events[self._event_id].set()
        if self._event_id == NUM_SHARED_BLOCK - 1:
            await event_loop.run_in_executor(None, self.bar.wait)
            [event.clear() for event in self.events]
            await event_loop.run_in_executor(None, self.bar.wait)
        self._update_event_id()

    @contextmanager
    def wait(self):
        self.events[self._event_id].wait()
        yield
        if self._event_id == NUM_SHARED_BLOCK - 1:
            self.bar.wait()
            self.bar.wait()
        self._update_event_id()

    @asynccontextmanager
    async def wait_async(self):
        event_loop = asyncio.get_event_loop()
        await event_loop.run_in_executor(None, self.events[self._event_id].wait)
        yield
        if self._event_id == NUM_SHARED_BLOCK - 1:
            await event_loop.run_in_executor(None, self.bar.wait)
            await event_loop.run_in_executor(None, self.bar.wait)
        self._update_event_id()

    def close(self):
        for event in self.events:
            event.set()
        self.bar.abort()


class SharedBuffer:
    """Shared buffer."""

    def __init__(self, proc_id: int, notifier: Notifier, name: str = None):
        self.proc_id = proc_id
        self.notifier = notifier
        self.is_create = name is None
        if self.is_create:
            # double buffer
            self.shm = shared_memory.SharedMemory(create=True, size=SHARED_BLOCK_REAL_SIZE * NUM_SHARED_BLOCK)
        else:
            self.shm = shared_memory.SharedMemory(name=name)
        self._buf_id = 0

        if proc_id >= 0:
            self.proc_mask = 1 << proc_id
        else:
            self.proc_mask = 0

        self.is_closed = False
        # Both external sync callers and async RPCs submit whole messages to
        # this writer. No ring/barrier wait runs on the model event loop.
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mp-buffer-writer')
        self._writer_state_lock = threading.Lock()

    @contextmanager
    def acquire_buf(self):
        buf = self.shm.buf
        assert buf is not None
        buf_start = self._buf_id * SHARED_BLOCK_REAL_SIZE
        out_buf = buf[buf_start:buf_start + SHARED_BLOCK_REAL_SIZE]
        try:
            yield out_buf
        finally:
            out_buf.release()
        self._buf_id = (self._buf_id + 1) % NUM_SHARED_BLOCK

    def name(self):
        return self.shm.name

    def pack_data(self, dumped_data: bytes, receiver_mask):
        """Pack serialized data on the single writer thread."""
        data_size = len(dumped_data)

        num_packs = get_num_packages(data_size)
        head = struct.pack('II', data_size, receiver_mask)

        for _ in range(num_packs):
            with self.acquire_buf() as buf:
                pac_size = min(len(dumped_data), SHARED_BLOCK_SIZE)
                packed_data = head + dumped_data[:pac_size]
                buf[:HEAD_SIZE + pac_size] = packed_data
                dumped_data = dumped_data[pac_size:]
                yield

    def _send_serialized(self, dumped_data: bytes, receiver_mask: int):
        for _ in self.pack_data(dumped_data, receiver_mask):
            self.notifier.set()

    def _submit_send(self, data, receiver_mask: int):
        # Keep tensor/IPC serialization on the caller's thread, as before.
        dumped_data = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
        with self._writer_state_lock:
            if self.is_closed:
                raise RuntimeError('SharedBuffer is closed')
            return self._writer.submit(self._send_serialized, dumped_data, receiver_mask)

    def send(self, data, receiver_mask: int = 0xff, *, timeout: float | None = None):
        """Blocking send for setup and external synchronous callers."""
        self._submit_send(data, receiver_mask).result(timeout=timeout)

    async def send_async(self, data, receiver_mask: int = 0xff):
        """Submit an atomic message without blocking the event loop.

        Once submitted, cancellation of the waiter does not retract a message: it may already be partly published.
        close() aborts outstanding work.
        """
        pending = asyncio.wrap_future(self._submit_send(data, receiver_mask))
        # A cancelled waiter must not leave a later close/abort exception unobserved.
        pending.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        await asyncio.shield(pending)

    def _receive_step0(self):
        """step0."""
        with self.acquire_buf() as buf:
            head = buf[:HEAD_SIZE]
            data_size, receiver_mask = struct.unpack('II', head)
            is_receiver = ((receiver_mask & self.proc_mask) > 0)

            pac_size = min(data_size, SHARED_BLOCK_SIZE)
            remain_size = data_size - pac_size

            dumped_data = b''
            if is_receiver:
                dumped_data += buf[HEAD_SIZE:HEAD_SIZE + pac_size]

        return dumped_data, is_receiver, remain_size

    def _receive_step1(self, dumped_data, is_receiver, remain_size):
        """step1."""
        while remain_size > 0:
            with self.notifier.wait(), self.acquire_buf() as buf:
                pac_size = min(remain_size, SHARED_BLOCK_SIZE)
                remain_size -= pac_size
                if not is_receiver:
                    continue
                dumped_data += buf[HEAD_SIZE:HEAD_SIZE + pac_size]

        if not is_receiver:
            return None
        data = pickle.loads(dumped_data)
        return data

    def receive(self):
        """Unpack data."""
        with self.notifier.wait():
            dumped_data, is_receiver, remain_size = self._receive_step0()
        return self._receive_step1(dumped_data, is_receiver, remain_size)

    async def receive_async(self):
        """Async receive data."""
        async with self.notifier.wait_async():
            dumped_data, is_receiver, remain_size = self._receive_step0()
        while remain_size > 0:
            async with self.notifier.wait_async():
                with self.acquire_buf() as buf:
                    pac_size = min(remain_size, SHARED_BLOCK_SIZE)
                    remain_size -= pac_size
                    if is_receiver:
                        dumped_data += buf[HEAD_SIZE:HEAD_SIZE + pac_size]
        return pickle.loads(dumped_data) if is_receiver else None

    def close(self):
        with self._writer_state_lock:
            if self.is_closed:
                return
            self.is_closed = True
        # Wake a writer blocked on ring reclamation before joining it. Drain
        # the active writer before unmapping memory; queued messages are cancelled.
        self.notifier.close()
        self._writer.shutdown(wait=True, cancel_futures=True)
        self.shm.close()
        if self.is_create:
            self.shm.unlink()


class MPExecutor(ExecutorBase):
    """Single node multi device Executor powered by multiprocess."""

    @classmethod
    def setup_master_addr(cls):
        """Setup master addr."""
        port = find_available_port()
        os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
        os.environ.setdefault('MASTER_PORT', str(port))
        addr = os.environ['MASTER_ADDR']
        port = os.environ['MASTER_PORT']
        setup_master_addr(addr, port)

    supports_suspend_sleep: bool = False

    def __init__(self,
                 model_path: str,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 backend_config: BackendConfig,
                 dist_config: DistConfig,
                 misc_config: MiscConfig,
                 adapters: dict[str, str] = None,
                 specdecode_config: SpecDecodeConfig = None,
                 device_type: str = 'cuda',
                 trust_remote_code: bool = False):
        """Initialize Executor."""
        if cache_config.compact_state_capacity is not None:
            raise NotImplementedError('Compact state completion is not supported by the deprecated MP executor.')
        super().__init__(model_path=model_path,
                         model_config=model_config,
                         cache_config=cache_config,
                         backend_config=backend_config,
                         dist_config=dist_config,
                         misc_config=misc_config,
                         specdecode_config=specdecode_config,
                         adapters=adapters,
                         device_type=device_type,
                         trust_remote_code=trust_remote_code)

        # initialize processes.
        self.setup_master_addr()
        mp_ctx = mp.get_context('spawn')
        self.mp_ctx = mp_ctx
        self.comm_notifier = Notifier(self.world_size, mp_ctx)
        self.comm_buf = SharedBuffer(-1, notifier=self.comm_notifier)
        self.comm_buf_name = self.comm_buf.name()

        logger.info('Creating processes.')
        self.procs: list[ExecutorProc] = []
        self.ret_bufs: list[SharedBuffer] = []
        self._version_readers = []
        self._version_checks = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mp-version-check')
        for proc_id in range(self.world_size):
            proc = ExecutorProc(proc_id=proc_id, mp_ctx=mp_ctx)

            ret_notifier = Notifier(1, mp_ctx)
            ret_buf = SharedBuffer(0, notifier=ret_notifier)
            self.ret_bufs.append(ret_buf)
            reader, writer = mp_ctx.Pipe(duplex=False)
            self._version_readers.append(reader)
            proc.start(proc_id=proc_id,
                       version_writer=writer,
                       comm_notifier=self.comm_notifier,
                       comm_buf_name=self.comm_buf_name,
                       ret_notifier=ret_notifier,
                       ret_buf_name=ret_buf.name(),
                       model_path=model_path,
                       model_config=model_config,
                       cache_config=cache_config,
                       backend_config=backend_config,
                       dist_config=dist_config,
                       misc_config=misc_config,
                       specdecode_config=specdecode_config,
                       adapters=adapters,
                       device_type=device_type,
                       log_level=logger.level,
                       trust_remote_code=trust_remote_code)
            writer.close()
            self.procs.append(proc)

        self._prefetch_task: asyncio.Task = None
        self.remote_outs: asyncio.Queue = None

        def signal_handler(signum, frame):
            logger.error('Received custom termination signal from sub processing, exiting...')
            self.stop()
            self.release()
            os._exit(1)

        signal.signal(signal.SIGUSR1, signal_handler)

    def collective_rpc(self,
                       method: str,
                       args: tuple[Any] = None,
                       kwargs: dict[str, Any] = None,
                       receiver_mask: int = 0xff,
                       return_mask: int = 0xff):
        """Collective rpc."""
        if method in ('can_reuse_weight_version', 'get_weight_update_state', 'has_dirty_weight_update'):
            raise ValueError(f'Use {method}() for dedicated worker votes')
        if args is None:
            args = list()
        if kwargs is None:
            kwargs = dict()
        return_mask &= receiver_mask
        self.comm_buf.send(
            dict(
                method=method,
                args=args,
                kwargs=kwargs,
                return_mask=return_mask,
            ),
            receiver_mask=receiver_mask,
        )

        if return_mask:
            outputs = [None] * len(self.ret_bufs)
            for proc_id, ret_buf in enumerate(self.ret_bufs):
                if bool(return_mask & (1 << proc_id)):
                    outputs[proc_id] = ret_buf.receive()
            return outputs

    async def collective_rpc_async(self,
                                   method: str,
                                   args: tuple[Any] = None,
                                   kwargs: dict[str, Any] = None,
                                   receiver_mask: int = 0xff,
                                   return_mask: int = 0xff):
        """Collective rpc."""
        if method in ('can_reuse_weight_version', 'get_weight_update_state', 'has_dirty_weight_update'):
            raise ValueError(f'Use {method}() for dedicated worker votes')
        if args is None:
            args = list()
        if kwargs is None:
            kwargs = dict()
        await self.comm_buf.send_async(
            dict(
                method=method,
                args=args,
                kwargs=kwargs,
                return_mask=return_mask,
            ),
            receiver_mask=receiver_mask,
        )

        if return_mask:
            outputs = [None] * len(self.ret_bufs)
            for proc_id, ret_buf in enumerate(self.ret_bufs):
                if bool(return_mask & (1 << proc_id)):
                    outputs[proc_id] = await ret_buf.receive_async()
            return outputs

    def download_models(self):
        """Download model."""
        raise NotImplementedError('Not Implemented.')

    def build_model(self):
        """Build model."""
        self.collective_rpc('build_model')

    def gather_free_mem(self):
        """Gather available memory."""
        ret = self.collective_rpc('get_free_mem')
        return ret

    def set_cache_config(self, cache_config: CacheConfig, spec_cache_config: CacheConfig = None):
        """Set all cache config."""
        self.collective_rpc('set_cache_config', args=(cache_config, spec_cache_config))

    def set_model_config(self, model_config: ModelConfig, spec_model_config: ModelConfig = None):
        """Set all cache config."""
        self.collective_rpc('set_model_config', args=(model_config, spec_model_config))

    def _prepare_worker_cache_plans(self, cache_config: CacheConfig,
                                    spec_cache_config: CacheConfig | None = None) -> list[_WorkerCachePlanSizes]:
        """Prepare and size rank-local cache plans on every worker."""
        worker_sizes = self.collective_rpc('build_cache_plans', args=(cache_config, spec_cache_config))
        return [_WorkerCachePlanSizes(*sizes) for sizes in worker_sizes]

    def build_graph_runner(self):
        """Build graph runner."""
        self.collective_rpc('build_graph_runner')

    def build_cache_engine(self):
        """Build cache engine."""
        self.collective_rpc('build_cache_engine')

    @staticmethod
    def _reduce_worker_status(results: list[tuple[bool, str]], op_name: str) -> tuple[bool, str]:
        """Reduce status tuples returned by all model workers."""
        from ..weight_update import reduce_worker_status
        return reduce_worker_status(results, op_name)

    def get_weight_update_state(self) -> WeightUpdateState:
        """Return dirty state, committed epoch and outstanding transaction
        owner."""
        states = self._version_checks.submit(self._control_votes, 'get_weight_update_state', ()).result()
        return aggregate_weight_update_state(states)

    def has_dirty_weight_update(self) -> bool:
        """Whether any worker may have uncommitted in-place writes."""
        return self.get_weight_update_state()[0]

    def get_checkpoint_engine_status(self):
        """Get checkpoint-engine readiness from all workers."""
        return self.collective_rpc('get_checkpoint_engine_status')

    def update_weights_from_ipc(self, request: Any, reject_reason: str | None = None):
        """Receive weights through checkpoint-engine CUDA IPC."""
        results = self.collective_rpc('update_weights_from_ipc', args=(request, reject_reason))
        return self._reduce_worker_status(results, 'update_weights_from_ipc')

    def update_weights_from_distributed(self, request: Any, reject_reason: str | None = None):
        results = self.collective_rpc('update_weights_from_distributed', args=(request, reject_reason))
        return self._reduce_worker_status(results, 'update_weights_from_distributed')

    def warmup(self):
        """Build cache engine."""
        self.collective_rpc('warmup')

    async def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Allow reuse only if every worker confirms the requested version."""
        # A cancelled caller must not leave its votes for the next request.
        # Serialize send + receive on one thread, independently of get_outputs.
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._version_checks, self._check_version, weight_version)

    def _check_version(self, weight_version: str) -> bool:
        votes = self._control_votes('can_reuse_weight_version', (weight_version,))
        return bool(votes) and all(votes)

    def _control_votes(self, method: str, args: tuple) -> list:
        """Read tagged worker replies without touching the output prefetch
        buffers."""
        vote_id = uuid4().hex
        deadline = monotonic() + _VERSION_VOTE_TIMEOUT
        mask = (1 << len(self._version_readers)) - 1
        command = dict(method=method, args=args, return_mask=0,
                       version_vote_id=vote_id)
        self.comm_buf.send(command, mask, timeout=_VERSION_VOTE_TIMEOUT)
        votes = []
        for rank, reader in enumerate(self._version_readers):
            while (remaining := deadline - monotonic()) > 0 and reader.poll(remaining):
                reply_id, vote = reader.recv()
                if reply_id == vote_id:
                    votes.append(vote)
                    break
                # Late reply from a timed-out check. Never use it for this request.
            else:
                raise TimeoutError(f'MP worker {rank} timed out checking {method}')
        return votes

    async def sleep(self, level: int = 1, weight_version: str | None = None):
        """Sleep."""
        args = (level, ) if weight_version is None else (level, weight_version)
        await self.collective_rpc_async('sleep', args=args, return_mask=0)

    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        return_mask = 0xff if tags is None or 'kv_cache' in tags else 0
        self.collective_rpc('wakeup', args=(tags, ), return_mask=return_mask)

    async def _prefetch_outputs(self):
        while True:
            out = (await self.collective_rpc_async('get_outputs', receiver_mask=1, return_mask=1))[0]
            self.remote_outs.put_nowait(out)

    def start(self, forward_event: asyncio.Event):
        """Start engine loop."""
        self.collective_rpc('start')

        self.remote_outs = asyncio.Queue()
        event_loop = asyncio.get_event_loop()
        self._prefetch_task = event_loop.create_task(self._prefetch_outputs())

    async def wait_tasks(self):
        """Wait tasks."""
        # we don't need a complex wait tasks since MPExecutor will be deprecated soon.
        await self._prefetch_task

    async def forward_async(self, inputs):
        """Start forward."""
        await self.collective_rpc_async('forward_async', args=(inputs, ), return_mask=0)

    async def get_output_async(self):
        """Get output async."""
        return await self.remote_outs.get()

    def get_input_processor(self):
        """Get input processor."""
        return self.collective_rpc('get_input_processor', receiver_mask=1, return_mask=1)[0]

    def stop(self):
        """Stop engine loop."""
        if self._prefetch_task is not None:
            self._prefetch_task.cancel()

    async def drain_for_shutdown(self):
        await asyncio.wait_for(self.collective_rpc_async('drain_for_shutdown'), timeout=45.0)

    def release(self):
        """release."""
        for proc in self.procs:
            proc.close()

        for proc in self.procs:
            proc.join()

        self.comm_buf.close()
        self._version_checks.shutdown(cancel_futures=True)
        for reader in self._version_readers:
            reader.close()
        for ret_buf in self.ret_bufs:
            ret_buf.close()

    def terminate(self):
        """MP release terminates and joins workers before freeing IPC
        buffers."""
        self.release()


class MPWorkerWrapper(WorkerWrapperBase):
    """Mp worker wrapper."""

    def __init__(
        self,
        model_path: str,
        cache_config: CacheConfig,
        backend_config: BackendConfig,
        model_config: ModelConfig,
        dist_config: DistConfig,
        misc_config: MiscConfig,
        specdecode_config: SpecDecodeConfig = None,
        adapters: dict[str, str] = None,
        device_type: str = 'cuda',
        log_level: int = 30,
        trust_remote_code: bool = False,
    ):
        super().__init__(
            model_path=model_path,
            cache_config=cache_config,
            backend_config=backend_config,
            model_config=model_config,
            dist_config=dist_config,
            misc_config=misc_config,
            specdecode_config=specdecode_config,
            adapters=adapters,
            device_type=device_type,
            log_level=log_level,
            trust_remote_code=trust_remote_code
        )


class ExecutorProc:

    def __init__(self, proc_id: int, mp_ctx: SpawnContext):
        """Executor proc."""
        self.proc_id = proc_id
        self.mp_ctx = mp_ctx
        self._proc = None

    def start(self, **kwargs):
        """Start proc."""
        assert self._proc is None
        proc = self.mp_ctx.Process(target=self._main_loop,
                                   kwargs=kwargs,
                                   name=f'ExecutorProc-{self.proc_id}',
                                   daemon=True)
        proc.start()
        self._proc = proc

    def close(self):
        """Stop proc."""
        if self._proc is None:
            return
        if not self._proc.is_alive():
            return
        self._proc.terminate()

    def join(self):
        if self._proc is None:
            return
        self._proc.join()

    def _main_loop(
        self,
        proc_id: int,
        comm_notifier: Any,
        comm_buf_name: str,
        ret_notifier: Any,
        ret_buf_name: str,
        version_writer: Any,
        model_path: str,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        backend_config: BackendConfig,
        dist_config: DistConfig,
        misc_config: MiscConfig,
        specdecode_config: SpecDecodeConfig = None,
        adapters: dict[str, str] = None,
        device_type: str = 'cuda',
        log_level: int = 30,
        trust_remote_code: bool = False,
    ):
        """Main loop."""
        init_backend(device_type)
        torch.cuda.set_device(proc_id)

        # catch signal
        def handle_sigterm(signum, frame):
            logger.debug(f'Proc[{proc_id}] terminated.')
            exit(0)

        signal.signal(signal.SIGTERM, handle_sigterm)

        worker = MPWorkerWrapper(model_path,
                                 cache_config=cache_config,
                                 backend_config=backend_config,
                                 model_config=model_config,
                                 dist_config=dist_config,
                                 misc_config=misc_config,
                                 specdecode_config=specdecode_config,
                                 adapters=adapters,
                                 device_type=device_type,
                                 log_level=log_level,
                                 trust_remote_code=trust_remote_code)
        try_import_deeplink(device_type)
        worker.init_process_group(proc_id)
        comm_buf = SharedBuffer(proc_id, notifier=comm_notifier, name=comm_buf_name)
        ret_buf = SharedBuffer(-1, notifier=ret_notifier, name=ret_buf_name)
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
        destroy_pg = worker.world_size > 1
        try:
            event_loop.run_until_complete(self._main_loop_impl(proc_id, comm_buf, ret_buf, worker, version_writer))
        except asyncio.CancelledError:
            logger.warning(f'Proc[{proc_id}] main loop cancelled.')
            destroy_pg = False
            os.kill(os.getppid(), signal.SIGUSR1)
        except SystemExit:
            # terminated by executor
            logger.debug(f'Proc[{proc_id}] system exit.')
        except KeyboardInterrupt:
            logger.debug(f'Proc[{proc_id}] keyboard interrupt.')
            exit(0)
        except BaseException:
            logger.exception(f'Proc[{proc_id}] failed')
            os.kill(os.getppid(), signal.SIGUSR1)
        finally:
            logger.debug(f'Proc[{proc_id}] cleanup.')
            worker.stop()
            worker.release()
            comm_buf.close()
            ret_buf.close()
            version_writer.close()
            if dist.is_initialized() and destroy_pg:
                dist.destroy_process_group()

    @staticmethod
    async def _task_wrapper(func, args: list, kwargs: dict, need_return: bool, ret_buf: SharedBuffer):
        ret = await func(*args, **kwargs)
        if need_return:
            await ret_buf.send_async(ret)

    async def _main_loop_impl(self, proc_id: int, comm_buf: SharedBuffer, ret_buf: SharedBuffer,
                              worker: MPWorkerWrapper, version_writer):
        """Main loop."""
        proc_mask = 1 << proc_id
        event_loop = asyncio.get_event_loop()
        while True:
            command = await comm_buf.receive_async()
            if command is None:
                continue
            method = command['method']
            return_mask = command.get('return_mask', True)
            args = command.get('args', list())
            kwargs = command.get('kwargs', dict())
            need_return = bool(proc_mask & return_mask)

            func = getattr(worker, method, None)
            assert func is not None, f'method: <{method}> not exists.'
            call_async = asyncio.iscoroutinefunction(func)

            logger.debug(f'proc[{proc_id}] call method: <{method}>.')
            if 'version_vote_id' in command:
                assert method in ('can_reuse_weight_version', 'get_weight_update_state')
                assert return_mask == 0 and not call_async
                version_writer.send((command['version_vote_id'], func(*args, **kwargs)))
            elif call_async:
                event_loop.create_task(self._task_wrapper(func, args, kwargs, need_return, ret_buf))
            else:
                ret = func(*args, **kwargs)
                if need_return:
                    await ret_buf.send_async(ret)
