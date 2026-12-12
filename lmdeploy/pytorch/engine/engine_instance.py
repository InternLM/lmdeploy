# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import replace
from typing import Any

from lmdeploy.messages import EngineOutput, GenerationConfig
from lmdeploy.utils import get_logger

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
    def __init__(self):
        self._data = {}

    def put(self, data):
        import ray
        ref = ray.put(data)
        key = ref.hex()
        self._data[key] = ref
        return key

    def get(self, key):
        import ray
        ref = self._data.pop(key)
        return ray.get(ref)

    def truncate(self, key: str, num_rows: int) -> str:
        import ray
        data = ray.get(self._data[key])
        if len(data) <= num_rows:
            return key
        new_key = self.put(data[:num_rows])
        del self._data[key]
        return new_key

    def clear(self):
        import ray
        all_data = list(self._data.values())
        if len(all_data) > 0:
            ray.internal.free(all_data, local_only=False)


_SHARED_STORE = None


def _lazy_create_ray_store():
    global _SHARED_STORE
    if _SHARED_STORE is None:
        import ray
        name = 'shared_store'
        try:
            _SHARED_STORE = ray.get_actor(name, namespace='lmdeploy')
        except ValueError:
            try:
                _SHARED_STORE = ray.remote(num_cpus=0,)(SharedStore).options(
                    name=name,
                    namespace='lmdeploy',
                    lifetime='detached',
                ).remote()
            except ray.exceptions.ActorAlreadyExistsError:
                _SHARED_STORE = ray.get_actor(name, namespace='lmdeploy')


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
        self.engine.req_manager.senders.pop(self.req_sender.sender_id, None)

    @staticmethod
    async def trim_routed_experts(key: str, num_rows: int) -> str:
        # A detached store can outlive the server version that created it.
        if hasattr(_SHARED_STORE, 'truncate'):
            return await _SHARED_STORE.truncate.remote(key, num_rows)
        data = await _SHARED_STORE.get.remote(key)
        return await _SHARED_STORE.put.remote(data[:num_rows])

    def _get_extra_outputs(self, resp: Response, num_all_ids: int, routed_experts_start_len: int = 0):
        """Get extra outputs."""
        outputs = dict(routed_experts=None)
        routed_experts = resp.data.get('routed_experts', None) if resp.data else None
        if routed_experts is not None and resp.type in [ResponseType.FINISH, ResponseType.CANCEL]:
            if self._enable_transfer_obj_ref:
                import ray
                # validate experts
                num_expected_experts = num_all_ids - 1
                if routed_experts.shape[0] != num_expected_experts:
                    logger.warning(f'Expected number of routed_experts: {num_expected_experts}, '
                                   f'but got {routed_experts.shape[0]}')
                    routed_experts = routed_experts[:num_expected_experts]
                routed_experts = routed_experts[routed_experts_start_len:]
                key = ray.get(_SHARED_STORE.put.remote(routed_experts))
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
                # The stream closes its session in finally. Cache transfers
                # and retained conversations still need the committed state.
                ends_with_request=(session_added and not (gen_config.preserve_cache or gen_config.with_cache
                                                          or gen_config.migration_request)),
            )
            logger.debug(f'session[{session_id}] add message: num_input_ids={len(input_ids)}.')
            resp = self.req_sender.send_async(RequestType.ADD_MESSAGE, msg)
            # notify add msg
            if notify_add_msg_func is not None:
                notify_add_msg_func()

            response_stream = self._async_stream_response(resp, len(input_ids), session_id,
                                                         gen_config.routed_experts_start_len)
            async with aclosing(response_stream) as stream:
                async for output in stream:
                    yield output
        finally:
            if session_added:
                await self.async_end(session_id)

    async def _async_stream_response(self, resp, prompt_ids_len, session_id, routed_experts_start_len):
        """Decode a registered request's responses without owning its
        session."""
        output_offset = 0

        while True:
            # The per-request event signals new output or termination.
            resp = await self.req_sender.async_recv(resp)

            cache_block_ids = resp.data.get('cache_block_ids', None) if resp.data else None
            req_metrics = resp.data.get('req_metrics', None) if resp.data else None
            logprobs = resp.data.pop('logprobs', None) if resp.data else None

            if resp.type == ResponseType.SUCCESS:
                token_ids = resp.data['token_ids']
                num_ids = len(token_ids) - output_offset
                logger.debug(f'session[{session_id}] success: num_out_ids={num_ids}.')
                yield EngineOutput(resp.type,
                                   token_ids[output_offset:].tolist(),
                                   cache_block_ids=cache_block_ids,
                                   req_metrics=req_metrics,
                                   logprobs=logprobs)
                output_offset = len(token_ids)
            elif resp.type in (ResponseType.FINISH, ResponseType.CANCEL):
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
                        token_ids = gen_token_ids[output_offset:].tolist()

                num_ids = len(token_ids)
                num_all_ids = prompt_ids_len + output_offset + num_ids
                extra_outputs = self._get_extra_outputs(resp, num_all_ids, routed_experts_start_len)
                routed_experts = extra_outputs.get('routed_experts', None)

                logger.debug(f'session[{session_id}] finish: num_out_ids={num_ids}.')
                yield EngineOutput(resp.type,
                                   token_ids,
                                   logits=logits,
                                   cache_block_ids=cache_block_ids,
                                   req_metrics=req_metrics,
                                   routed_experts=routed_experts,
                                   logprobs=logprobs,
                                   ce_loss=ce_loss,
                                   token_ranks=resp_data.get('token_ranks') if resp_data else None)
                break
            else:
                logger.debug(f'session[{session_id}] failed.')
                yield EngineOutput(resp.type, [])
                break

    async def async_batch_infer(self, session_ids: list[int], input_ids: list[list[int]],
                                gen_configs: list[GenerationConfig] | None = None,
                                adapter_names: list[str | None] | None = None,
                                multimodals: list[InputMultiModalType | None] | None = None,
                                *,
                                output_processor: Callable[[int, EngineOutput], Awaitable[EngineOutput]] | None = None):
        """Register a complete batch, then collect ordered terminal outputs.

        This in-process PyTorch API owns fresh sessions. It confirms all session registrations, enqueues all messages in
        one request-queue item, and only then awaits model outputs. Scheduler admission and active capacity stay
        unchanged; a batch may exceed that capacity. Existing sessions are never overwritten or ended. Invalid arguments
        reject the batch before enqueue. Concurrent batches on one engine must use the same scoring or generation mode.

        Each output contains all generated token ids (not only the last stream fragment), its terminal status, and
        compact scoring results when asked. Cancellation or an exception drains collectors and ends every session
        created by this call before returning. Per-request engine errors remain in EngineOutput.status. Cache
        preservation/migration is not supported by this fresh-session interface.

        ``output_processor(session_id, output)`` is an optional async callback
        for each successful generation fragment. It returns an EngineOutput and
        may trim its token ids/logprobs and set FINISH for a consumer-side stop.
        This method cancels that request and still releases all owned sessions.
        Processor exceptions and caller cancellation use the same cleanup path.
        """
        count = len(session_ids)
        if len(set(session_ids)) != count:
            raise ValueError('session_ids must be unique')
        configs = ([GenerationConfig() for _ in session_ids]
                   if gen_configs is None else [replace(cfg) for cfg in gen_configs])
        adapters = [None] * count if adapter_names is None else adapter_names
        media = [None] * count if multimodals is None else multimodals
        if any(len(items) != count for items in (input_ids, configs, adapters, media)):
            raise ValueError('batch arguments must have the same length')
        scoring = [cfg.logprob_start_len >= 0 for cfg in configs]
        if any(scoring) and not all(scoring):
            raise ValueError('submit scoring and generation in separate batches')
        if any(score and cfg.max_new_tokens != 0 for score, cfg in zip(scoring, configs, strict=True)):
            raise ValueError('input scoring requires max_new_tokens=0')
        messages = []
        for sid, ids, cfg, adapter, multimodal in zip(session_ids, input_ids, configs, adapters, media, strict=True):
            if not ids or len(ids) > self.max_input_len:
                raise ValueError('each input must contain 1..max_input_len tokens')
            if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < self.engine.vocab_size for i in ids):
                raise ValueError('input token ids must be integers within the vocabulary')
            if cfg.routed_experts_start_len > len(ids):
                raise ValueError('routed_experts_start_len must not exceed the prompt length')
            if cfg.logprob_start_len >= len(ids):
                raise ValueError('logprob_start_len must identify a source position within input_ids')
            if cfg.with_cache or cfg.preserve_cache or cfg.migration_request is not None:
                raise ValueError('batch inference owns fresh sessions without cache preservation or migration')
            if cfg.logprob_extra_token_ids and any(i >= self.engine.vocab_size for i in cfg.logprob_extra_token_ids):
                raise ValueError('logprob_extra_token_ids exceed vocabulary')
            messages.append(dict(token_ids=list(ids), session_id=sid,
                                 sampling_param=SamplingParam.from_gen_config(cfg), adapter_name=adapter,
                                 input_multimodals=multimodal, migration_request=None,
                                 with_cache=False, preserve_cache=False, ends_with_request=True))
        if not count:
            return []
        with self.engine.req_manager.batch_submission(scoring=scoring[0]):
            return await self._run_batch(session_ids, input_ids, configs, messages, output_processor)

    async def _run_batch(self, session_ids, input_ids, configs, messages, output_processor):
        count = len(session_ids)
        added = self.req_sender.batched_send_async([RequestType.ADD_SESSION] * count,
                                                   [dict(session_id=sid) for sid in session_ids])
        registration = asyncio.gather(*(self.req_sender.async_recv(resp) for resp in added))
        collectors = []

        async def collect(resp, prompt_length, session_id, routed_experts_start_len):
            tokens = []
            logprobs = []
            response_stream = self._async_stream_response(resp, prompt_length, session_id, routed_experts_start_len)
            async with aclosing(response_stream) as stream:
                async for output in stream:
                    original_status = output.status
                    if output_processor is not None and original_status in (ResponseType.SUCCESS, ResponseType.FINISH):
                        output = await output_processor(session_id, output)
                        if not isinstance(output, EngineOutput):
                            raise TypeError('output_processor must return an EngineOutput.')
                        if original_status != ResponseType.FINISH and output.status == ResponseType.FINISH:
                            await self.async_cancel(session_id)
                    tokens.extend(output.token_ids)
                    if output.logprobs is not None:
                        logprobs.extend(output.logprobs)
                    if output.status != ResponseType.SUCCESS:
                        break
            output.token_ids = tokens
            output.logprobs = logprobs or output.logprobs
            return output

        async def cleanup():
            for task in collectors:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*collectors, return_exceptions=True)
            await registration
            owned = [sid for sid, resp in zip(session_ids, added, strict=True) if resp.type == ResponseType.SUCCESS]
            if owned:
                if not self.req_sender.is_loop_alive():
                    # Shutdown has completed; no request loop can acknowledge an
                    # END_SESSION. Release only this call's host-side ownership.
                    for sid in owned:
                        self.engine.end_session(sid)
                    return
                ended = self.req_sender.batched_send_async([RequestType.END_SESSION] * len(owned),
                                                           [dict(session_id=sid) for sid in owned])
                await asyncio.gather(*(self.req_sender.async_recv(resp) for resp in ended))
                for sid, resp in zip(owned, ended, strict=True):
                    if resp.type not in (ResponseType.SUCCESS, ResponseType.SESSION_NOT_EXIST):
                        if self.req_sender.is_loop_alive():
                            raise RuntimeError(f'Batch cleanup failed for session {sid}: {resp.type}')
                        self.engine.end_session(sid)

        try:
            await asyncio.shield(registration)
            failed = [(sid, resp.type) for sid, resp in zip(session_ids, added, strict=True)
                      if resp.type != ResponseType.SUCCESS]
            if failed:
                raise RuntimeError(f'Batch session registration failed: {failed}')
            responses = self.req_sender.batched_send_async([RequestType.ADD_MESSAGE] * count, messages)
            collectors = [asyncio.create_task(collect(resp, len(ids), sid, cfg.routed_experts_start_len))
                          for resp, ids, sid, cfg in zip(responses, input_ids, session_ids, configs, strict=True)]
            return await asyncio.gather(*collectors)
        finally:
            # A caller cancellation must not interrupt release acknowledgements.
            task = asyncio.create_task(cleanup())
            cancelled = False
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            task.result()
            if cancelled:
                raise asyncio.CancelledError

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
