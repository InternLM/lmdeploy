# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import inspect
import threading
from collections import OrderedDict
from contextlib import contextmanager
from time import monotonic, sleep
from typing import Any

from lmdeploy.messages import EngineOutput, GenerationConfig
from lmdeploy.utils import get_logger

from .. import envs
from ..messages import SamplingParam
from .base import EngineInstanceBase
from .engine import Engine
from .request import RequestSender, RequestType, Response, ResponseType

logger = get_logger('lmdeploy')

InputMultiModalType = list[dict[str, Any]]


def _check_resp(resp: Response, state: ResponseType, warning_msg: str = None):
    """Check if response has state."""
    if isinstance(state, ResponseType):
        state = [state]
    ret = resp.type in state
    if not ret and warning_msg is not None:
        logger.warning(warning_msg)
    return ret


def _check_resp_success(resp: Response, warning_msg: str = None):
    """Check if response success."""
    return _check_resp(resp, ResponseType.SUCCESS, warning_msg)


async def async_try_add_session(req_sender: RequestSender, session_id: int):
    """Add new session.

    Args:
        session_id (int): The session id to add.
    """
    resp = await req_sender.async_send(RequestType.ADD_SESSION, dict(session_id=session_id))
    _check_resp(resp, [ResponseType.SUCCESS, ResponseType.SESSION_REPEAT], (f'Can not add session {session_id} '
                                                                            f'with error: {resp.type}'))


async def async_cancel(req_sender: RequestSender, session_id: int):
    """Stop current streaming inference."""
    resp = await req_sender.async_send(RequestType.STOP_SESSION, dict(session_id=session_id))
    _check_resp_success(resp, (f'Failed to cancel session: {session_id}. '
                               f'Error: {resp.type}.'))


def try_add_session(req_sender: RequestSender, session_id: int):
    """Add new session.

    Args:
        session_id (int): The session id to add.
    """
    resp = req_sender.send(RequestType.ADD_SESSION, dict(session_id=session_id))
    _check_resp(resp, [ResponseType.SUCCESS, ResponseType.SESSION_REPEAT], (f'Can not add session {session_id} '
                                                                            f'with error: {resp.type}'))


def end(req_sender: RequestSender, session_id: int):
    """End the given session."""
    logger.debug(f'session[{session_id}] try end session.')
    req_sender.send_async(RequestType.END_SESSION, dict(session_id=session_id, response=False))


def cancel(req_sender: RequestSender, session_id: int):
    """Stop current streaming inference."""
    logger.debug(f'session[{session_id}] try end session.')
    resp = req_sender.send(RequestType.STOP_SESSION, dict(session_id=session_id))
    _check_resp_success(resp, (f'Failed to cancel session: {session_id}. '
                               f'Error: {resp.type}.'))


class SharedStore:
    # Measured from registration, not request start. Allow delayed rollout readers.
    _TTL = 6 * 3600
    _SWEEP_INTERVAL = 60

    def __init__(self):
        # key -> (registration time, backing bytes, (ObjectRef, valid rows))
        self._pending = OrderedDict()
        self._expired = 0
        self._pending_bytes = 0
        self._peak_bytes = 0
        self._lock = threading.Lock()
        self._sweeping = False

    def _pop(self, key):
        _, size, value = self._pending.pop(key)
        self._pending_bytes -= size
        return value

    def put(self, data):
        import ray
        return self.put_ref((ray.put(data), len(data)), nbytes=data.nbytes)

    def put_ref(self, entry: tuple[Any, int], nbytes: int) -> str:
        # Nest the ref so Ray does not resolve producer-owned data on the directory node.
        key = entry[0].hex()
        with self._lock:
            self._expire()
            if nbytes < 0:
                raise ValueError('Negative R3 size')
            if key in self._pending:
                self._pop(key)
            self._pending_bytes += nbytes
            self._peak_bytes = max(self._peak_bytes, self._pending_bytes)
            if not self._sweeping:
                threading.Thread(target=self._sweep, daemon=True).start()
                self._sweeping = True
            self._pending[key] = (monotonic(), nbytes, entry)
        return key

    def _sweep(self):
        # A detached actor may receive no more RPCs after a job exits.
        while True:
            sleep(self._SWEEP_INTERVAL)
            with self._lock:
                self._expire()
                if not self._pending:
                    self._sweeping = False
                    return

    def _expire(self):
        cutoff = monotonic() - self._TTL
        while self._pending:
            key = next(iter(self._pending))
            if self._pending[key][0] > cutoff:
                break
            self._pop(key)
            self._expired += 1

    def stats(self):
        with self._lock:
            self._expire()
            oldest = next(iter(self._pending.values()), None)
            return dict(pending_keys=len(self._pending),
                        pending_bytes=self._pending_bytes,
                        peak_pending_bytes=self._peak_bytes,
                        oldest_age_s=monotonic() - oldest[0] if oldest else 0.,
                        expired=self._expired)

    def discard(self, key: str):
        """Release an abandoned registration unless already claimed or
        expired."""
        with self._lock:
            if key in self._pending:
                self._pop(key)

    def take_ref(self, key: str):
        with self._lock:
            self._expire()
            return self._pop(key)

    def truncate(self, key: str, num_rows: int) -> str:
        if num_rows < 0:
            raise ValueError('Negative routed expert row count')
        with self._lock:
            self._expire()
            registered, size, (ref, rows) = self._pending[key]
            self._pending[key] = (registered, size, (ref, min(rows, num_rows)))
            return key

    def clear(self):
        # Drop directory references without forcibly freeing a consumer's object.
        with self._lock:
            self._pending.clear()
            self._pending_bytes = 0


_SHARED_STORE = None
# Bound submissions to the event loop's thread pool, including puts still running after cancellation.
_PUT_SLOTS = asyncio.Semaphore(2)


async def _put_routes(routes):
    import ray
    await _PUT_SLOTS.acquire()
    try:
        task = asyncio.get_running_loop().run_in_executor(None, ray.put, routes)
    except Exception:
        _PUT_SLOTS.release()
        raise

    def finished(done):
        _PUT_SLOTS.release()
        if not done.cancelled():
            done.exception()  # The caller may already have gone away.

    task.add_done_callback(finished)
    return await asyncio.shield(task)


def discard_routed_experts(key: str, store=None):
    """Drop an undelivered key without recreating a dead or legacy
    directory."""
    store = _SHARED_STORE if store is None else store
    if store is not None and hasattr(store, 'discard'):
        return store.discard.remote(key)
    return None


async def _register_routes(store, registration):
    # Cancelling the local waiter does not reliably cancel an already submitted actor call.
    pending = asyncio.ensure_future(registration)
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:

        def discard(done):
            if not done.cancelled() and done.exception() is None:
                discard_routed_experts(done.result(), store)

        pending.add_done_callback(discard)
        raise


def _lazy_create_ray_store():
    global _SHARED_STORE
    if _SHARED_STORE is None:
        import ray
        store = ray.remote(num_cpus=0)(SharedStore).options(
            name='shared_store',
            namespace='lmdeploy',
            lifetime='detached',
            scheduling_strategy='DEFAULT',  # Do not inherit the first producer's placement group.
            get_if_exists=True,
        ).remote()
        _SHARED_STORE = store


@contextmanager
def _shared_store():
    """Invalidate only the failed handle; never replay a one-shot operation."""
    global _SHARED_STORE
    import ray
    _lazy_create_ray_store()
    store = _SHARED_STORE
    try:
        yield store
    except ray.exceptions.ActorDiedError:
        if _SHARED_STORE is store:
            _SHARED_STORE = None
        raise


class EngineInstance(EngineInstanceBase):
    """Instance of TurboMind.

    Args:
        engine (Engine): engine
    """

    def __init__(self, engine: Engine):
        self.engine = engine
        self.req_sender = engine.req_manager.build_sender()

        self.max_input_len = self.engine.max_session_len
        self._enable_transfer_obj_ref = engine.engine_config.enable_transfer_obj_ref and \
            engine.engine_config.distributed_executor_backend == 'ray'
        if self._enable_transfer_obj_ref:
            _lazy_create_ray_store()

    def __del__(self):
        """Destructor."""
        self.engine.req_manager.senders.pop(self.req_sender.sender_id)

    @staticmethod
    async def trim_routed_experts(key: str, num_rows: int) -> str:
        with _shared_store() as store:
            return await store.truncate.remote(key, num_rows)

    @staticmethod
    async def discard_routed_experts_keys(keys: list[str]) -> None:
        """Release routed-expert registrations that were never delivered."""
        if not keys or _SHARED_STORE is None:
            return
        with _shared_store() as store:
            for key in keys:
                result = discard_routed_experts(key, store)
                if inspect.isawaitable(result):
                    await result

    async def _get_extra_outputs(self, resp: Response, num_all_ids: int, routed_experts_start_len: int = 0):
        """Get extra outputs."""
        outputs = dict(routed_experts=None)
        routed_experts = resp.data.get('routed_experts', None) if resp.data else None
        if routed_experts is not None and resp.type in (
                ResponseType.FINISH, ResponseType.CANCEL, ResponseType.SUSPENDED):
            if self._enable_transfer_obj_ref:
                # validate experts
                num_expected_experts = num_all_ids - 1
                if routed_experts.shape[0] != num_expected_experts:
                    logger.warning(f'Expected number of routed_experts: {num_expected_experts}, '
                                   f'but got {routed_experts.shape[0]}')
                    routed_experts = routed_experts[:num_expected_experts]
                routed_experts = routed_experts[routed_experts_start_len:]
                with _shared_store() as store:
                    if envs.r3_direct_transfer:
                        ref = await _put_routes(routed_experts)
                        entry = (ref, len(routed_experts))
                        registration = store.put_ref.remote(entry, nbytes=routed_experts.nbytes)
                    else:
                        registration = store.put.remote(routed_experts)
                    key = await _register_routes(store, registration)
                outputs['routed_experts'] = key
            else:
                outputs['routed_experts'] = routed_experts[routed_experts_start_len:]
        return outputs

    async def _async_try_add_session(self, session_id: int):
        """Add new session.

        Args:
            session_id (int): The session id to add.
        """
        return await async_try_add_session(self.req_sender, session_id)

    def _try_add_session(self, session_id: int):
        """Add new session.

        Args:
            session_id (int): The session id to add.
        """
        return try_add_session(self.req_sender, session_id)

    async def async_resume_multimodal(self, session_id: int, seq_id: int, inputs: dict):
        resp = await self.req_sender.async_send(RequestType.RESUME_MULTIMODAL,
                                               dict(session_id=session_id, seq_id=seq_id,
                                                    input_ids=inputs['input_ids'], multimodal=inputs['multimodal']))
        if resp.type == ResponseType.INTERNAL_ENGINE_ERROR:
            raise ValueError(resp.err_msg)

    async def async_stream_infer(self,
                                 session_id: int,
                                 input_ids: list[int],
                                 gen_config: GenerationConfig = None,
                                 multimodal: InputMultiModalType = None,
                                 adapter_name: str = None,
                                 notify_add_msg_func = None,
                                 **kwargs):
        """Send stream inference request.

        Args:
            session_id (int): The session id.
            input_ids (list[int]): The input token ids.
            gen_config (GenerationConfig): The sampling parameters.
            adapter_name (str): The lora adapter name.

        Yields:
            int: Error flags. 0 if success.
            list[int]: The streaming output tokens.
            int: The number of the output tokens.
        """
        if len(input_ids) > self.max_input_len:
            yield EngineOutput(ResponseType.INPUT_LENGTH_ERROR, [])
            return
        gen_config = gen_config or GenerationConfig()
        if gen_config.logprob_extra_token_ids:
            vocab_size = self.engine.vocab_size
            if any(not 0 <= token_id < vocab_size for token_id in gen_config.logprob_extra_token_ids):
                raise ValueError(f'logprob_extra_token_ids must be in [0, {vocab_size})')
        if gen_config.routed_experts_start_len > len(input_ids):
            raise ValueError('routed_experts_start_len must not exceed the prompt length')
        if gen_config.internal_output_prefix_len > len(input_ids):
            raise ValueError('internal_output_prefix_len must not exceed the prompt length')
        sampling_param = SamplingParam.from_gen_config(gen_config=gen_config)
        session_added = False
        try:
            logger.debug(f'session[{session_id}] try add session.')
            add_session_resp = self.req_sender.send_async(RequestType.ADD_SESSION,
                                                          dict(session_id=session_id, response=False))
            session_added = not add_session_resp.is_done
            msg = dict(
                token_ids=input_ids,
                session_id=session_id,
                sampling_param=sampling_param,
                adapter_name=adapter_name,
                input_multimodals=multimodal,
                migration_request=gen_config.migration_request,
                with_cache=gen_config.with_cache,
                preserve_cache=gen_config.preserve_cache,
                pd_prefill=gen_config.pd_prefill,
            )
            logger.debug(f'session[{session_id}] add message: num_input_ids={len(input_ids)}.')
            resp = self.req_sender.send_async(RequestType.ADD_MESSAGE, msg)
            # notify add msg
            if notify_add_msg_func is not None:
                notify_add_msg_func()

            output_offset = 0
            prompt_ids_len = len(input_ids)

            while True:
                resp = await self.req_sender.async_recv(resp, wait_main=True)

                cache_block_ids = resp.data.get('cache_block_ids', None) if resp.data else None
                pd_handoff = resp.data.get('pd_handoff') if resp.data else None
                req_metrics = resp.data.get('req_metrics', None) if resp.data else None
                if resp.prefill_summary is not None and req_metrics is not None:
                    req_metrics.prefill = resp.prefill_summary
                    resp.prefill_summary = None
                logprobs = resp.data.pop('logprobs', None) if resp.data else None

                if resp.type == ResponseType.SUCCESS:
                    token_ids = resp.data['token_ids']
                    num_ids = len(token_ids) - output_offset
                    logger.debug(f'session[{session_id}] success: num_out_ids={num_ids}.')
                    yield EngineOutput(resp.type,
                                       token_ids[output_offset:].tolist(),
                                       input_multimodals_request=resp.data.get('input_multimodals_request'),
                                       cache_block_ids=cache_block_ids,
                                       pd_handoff=pd_handoff,
                                       req_metrics=req_metrics,
                                       logprobs=logprobs)
                    output_offset = len(token_ids)
                elif resp.type in (ResponseType.FINISH, ResponseType.CANCEL, ResponseType.SUSPENDED):
                    resp_data = resp.data
                    token_ids = []
                    logits = None
                    ce_loss = None
                    if resp_data is not None:
                        # request might be cancelled before any output
                        logits = resp_data.get('logits', None)
                        ce_loss = resp_data.get('ce_loss', None)
                        gen_token_ids = resp_data.get('token_ids', None)
                        if gen_token_ids is not None:
                            if hasattr(gen_token_ids, 'tolist'):
                                gen_token_ids = gen_token_ids.tolist()
                            token_ids = list(gen_token_ids)[output_offset:]

                    num_ids = len(token_ids)
                    num_all_ids = prompt_ids_len + output_offset + num_ids
                    # Sleep cleanup can mark the shared response CANCEL or SUSPENDED while registration is pending.
                    terminal_type = resp.type
                    extra_outputs = await self._get_extra_outputs(
                        resp, num_all_ids, gen_config.routed_experts_start_len)
                    routed_experts = extra_outputs.get('routed_experts', None)

                    logger.debug(f'session[{session_id}] finish: num_out_ids={num_ids}.')
                    yield EngineOutput(terminal_type,
                                       token_ids,
                                       logits=logits,
                                       cache_block_ids=cache_block_ids,
                                       pd_handoff=pd_handoff,
                                       req_metrics=req_metrics,
                                       routed_experts=routed_experts,
                                       logprobs=logprobs,
                                       ce_loss=ce_loss)
                    break
                else:
                    logger.debug(f'session[{session_id}] failed.')
                    yield EngineOutput(resp.type, [], error_msg=resp.err_msg or '')
                    break
        finally:
            if session_added:
                await self.async_end(session_id)

    async def async_infer(self,
                          session_id: int,
                          input_ids: list[int] = None,
                          multimodal: InputMultiModalType = None,
                          gen_config: GenerationConfig = None,
                          **kwargs):
        """Send inference request.

        Args:
            session_id (int): The session id.
            input_ids (list[int]): The input token ids.
            gen_config (GenerationConfig): The sampling parameters.

        Returns:
            int: Error flags. 0 if success.
            list[int]: The streaming output tokens.
            int: The number of the output tokens.
        """
        async for outputs in self.async_stream_infer(session_id,
                                                     input_ids,
                                                     multimodal=multimodal,
                                                     gen_config=gen_config,
                                                     **kwargs):
            status = outputs.status
            if status not in [ResponseType.SUCCESS, ResponseType.FINISH]:
                return outputs

        return outputs

    def stream_infer(self,
                     session_id: int,
                     input_ids: list[int],
                     multimodal: InputMultiModalType = None,
                     gen_config: GenerationConfig = None,
                     adapter_name: str = None,
                     **kwargs):
        """Send stream inference request.

        Args:
            session_id (int): The session id.
            input_ids (list[int]): The input token ids.
            gen_config (GenerationConfig): The sampling parameters.
            adapter_name (str): The lora adapter name.

        Yields:
            int: Error flags. 0 if success.
            list[int]: The streaming output tokens.
            int: The number of the output tokens.
        """

        def __call_async():
            """Call async."""
            coro_gen = self.async_stream_infer(session_id,
                                               input_ids,
                                               multimodal=multimodal,
                                               gen_config=gen_config,
                                               adapter_name=adapter_name,
                                               **kwargs)
            while True:
                try:
                    yield self.req_sender.run_until_complete(coro_gen.__anext__())
                except StopAsyncIteration:
                    break

        yield from __call_async()

    def infer(self,
              session_id: int,
              input_ids: list[int] = None,
              multimodal: InputMultiModalType = None,
              gen_config: GenerationConfig = None,
              **kwargs):
        """Send inference request.

        Args:
            session_id (int): The session id.
            input_ids (list[int]): The input token ids.
            gen_config (GenerationConfig): The sampling parameters.

        Returns:
            int: Error flags. 0 if success.
            list[int]: The streaming output tokens.
            int: The number of the output tokens.
        """
        return self.req_sender.run_until_complete(
            self.async_infer(session_id, input_ids, multimodal=multimodal, gen_config=gen_config, **kwargs))

    async def async_end(self, session_id: int):
        """End the given session."""
        logger.debug(f'session[{session_id}] try end session.')
        resp = await self.req_sender.async_send(
            RequestType.END_SESSION,
            dict(session_id=session_id),
        )
        _check_resp(
            resp,
            [ResponseType.SUCCESS, ResponseType.SESSION_NOT_EXIST],
            f'Failed to end session {session_id}: {resp.type}',
        )
        return resp.type

    def end(self, session_id: int):
        """End the given session."""
        return end(self.req_sender, session_id)

    async def async_cancel(self, session_id: int):
        """Stop current streaming inference."""
        return await async_cancel(self.req_sender, session_id)

    def cancel(self, session_id: int):
        """Stop current streaming inference."""
        return cancel(self.req_sender, session_id)
