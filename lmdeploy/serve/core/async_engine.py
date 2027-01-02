# Copyright (c) OpenMMLab. All rights reserved.

import asyncio
import concurrent.futures
import dataclasses
import inspect
import random
import time
from contextlib import asynccontextmanager
from copy import copy, deepcopy
from typing import Any, Literal

import numpy as np
import torch

from lmdeploy._guided_decoding import ensure_response_format_compilable
from lmdeploy.archs import get_model_arch
from lmdeploy.logger import RequestLogger
from lmdeploy.messages import (
    EngineOutput,
    GenerationConfig,
    PytorchEngineConfig,
    Response,
    ResponseType,
    SpeculativeConfig,
    TurbomindEngineConfig,
)
from lmdeploy.metrics.metrics_processor import metrics_processor
from lmdeploy.metrics.stats import IterationStats, RequestStats, SpeculativeDecodingStats
from lmdeploy.model import ChatTemplateConfig, get_chat_template
from lmdeploy.pytorch.disagg.conn.protocol import (
    DistServeConnectionRequest,
    DistServeDropConnectionRequest,
    DistServeInitRequest,
)
from lmdeploy.serve.managers import Session, SessionManager
from lmdeploy.serve.observability import otel_trace
from lmdeploy.serve.observability.request_trace import (
    RequestTrace,
    supported_engine,
    trace_generate,
    trace_preprocess,
)
from lmdeploy.serve.processors import MultimodalProcessor
from lmdeploy.tokenizer import DetokenizeState, Tokenizer
from lmdeploy.utils import _get_and_verify_max_len, _stop_words, get_hf_gen_cfg, get_logger
from lmdeploy.vl.media.base import MediaInputError

from .content_stop import BufferedEngineStream, ChatContentStop
from .exceptions import ErrorCode, RequestError, SafeRunException
from .generation_config import validate_reasoning_effort

logger = get_logger('lmdeploy')


@dataclasses.dataclass
class GenOut:
    """Pack all response information together."""
    response: str
    input_token_len: int
    generate_token_len: int
    finish_reason: Literal['stop', 'length', 'error', 'abort'] | None = None
    token_ids: list[int] | None = None
    logprobs: list[dict[int, float]] | None = None
    logits: Any = None
    last_hidden_state: Any = None
    cache_block_ids: list[int] | None = None  # for disaggregation
    pd_handoff: dict | None = None
    routed_experts: Any = None  # for RL router replay
    cached_tokens: int = 0
    # Token ids aligned 1:1 with input-scoring logprobs rows.
    logprob_token_ids: list[int] | None = None
    stop_sequence: str | None = None
    # Per-token weight version spans [[step, num_tokens], ...] for resumed turns.
    weight_version_spans: list[list[int]] | None = None

    def to_response(self, index: int = 0) -> Response:
        """Convert GenOut to Response object.

        Args:
            index: The index position in the batch. Default to 0.
        """
        return Response(text=self.response,
                        generate_token_len=self.generate_token_len,
                        input_token_len=self.input_token_len,
                        finish_reason=self.finish_reason,
                        token_ids=self.token_ids or [],
                        logprobs=self.logprobs,
                        last_hidden_state=self.last_hidden_state,
                        logits=self.logits,
                        routed_experts=self.routed_experts,
                        cached_tokens=self.cached_tokens,
                        index=index)


@dataclasses.dataclass(slots=True)
class PreprocessedRequest:
    """Single-use request produced by :meth:`AsyncEngine.preprocess`."""

    session: Session
    inputs: dict[str, Any]
    input_token_len: int
    gen_config: GenerationConfig
    adapter_name: str | None
    consumed: bool = False
    trace: RequestTrace | None = None
    # Frontend-owned processor arguments, used only if PD loses its prompt cache.
    recompute_prompt: dict[str, Any] | None = None
    abort_event: asyncio.Event | None = None


# class AsyncEngine(LogitsMixin):
# Client-visible detail for preprocessing failures is scoped to MediaInputError,
# which media loading raises only at the boundary where a user-supplied path is
# opened, with a message naming just that path. The exception *type* cannot be
# trusted for this: e.g. decoding an HTTP/base64 video stages the bytes in a
# NamedTemporaryFile, and if the server's temp dir vanishes the resulting
# FileNotFoundError names an internal path. Every other exception keeps the
# generic message; the full traceback still goes to the server log.
def _client_visible_preprocess_message(exc: Exception) -> str:
    """Build the client-visible message for a preprocessing failure.

    MediaInputError surfaces its message, which names the offending user-supplied path; every other exception keeps the
    generic message, with details preserved only in the server log.
    """
    if not isinstance(exc, MediaInputError):
        return 'Request preprocessing failed.'
    return f'Request preprocessing failed: {exc}'


class AsyncEngine:
    """Async inference engine. Maintaining a bunch of tm_model instances.

    Args:
        model_path (str): the path of a model.
            It could be one of the following options:
                - i) A local directory path of a turbomind model which is
                    converted by `lmdeploy convert` command or download from
                    ii) and iii).
                - ii) The model_id of a lmdeploy-quantized model hosted
                    inside a model repo on huggingface.co, such as
                    "lmdeploy/llama2-chat-70b-4bit", etc.
                - iii) The model_id of a model hosted inside a model repo
                    on huggingface.co, such as "internlm/internlm2-chat-7b",
                    "Qwen/Qwen2.5-7B-Instruct"
                    and so on.
        model_name (str): needed when model_path is a pytorch model on
            huggingface.co, such as "internlm/internlm2-chat-7b",
            "Qwen/Qwen2.5-7B-Instruct" and so on.
        backend (str): either `turbomind` or `pytorch` backend. Default to
            `turbomind` backend.
        backend_config (TurbomindEngineConfig | PytorchEngineConfig): beckend
            config instance. Default to none.
        chat_template_config (ChatTemplateConfig): chat template configuration.
            Default to None.
        max_log_len (int): Max number of prompt characters or prompt tokens
            being printed in log. Default: Unlimited
        enable_request_trace (bool): Explicit instance opt-in for library callers.
            Requires process-level tracing to be enabled; the API server sets this automatically.
    """

    policy_version: int | None = None
    _sleep_mode: str | None = None
    _resume_event: asyncio.Event | None = None

    def __init__(self,
                 model_path: str,
                 model_name: str | None = None,
                 backend: Literal['turbomind', 'pytorch'] = 'turbomind',
                 backend_config: TurbomindEngineConfig | PytorchEngineConfig | None = None,
                 chat_template_config: ChatTemplateConfig | None = None,
                 max_log_len: int | None = None,
                 trust_remote_code: bool = False,
                 speculative_config: SpeculativeConfig | None = None,
                 allowed_media_domains: list[str] | None = None,
                 enable_request_trace: bool = False,
                 **kwargs) -> None:
        self.request_trace_enabled = enable_request_trace and supported_engine(backend, backend_config)
        if self.request_trace_enabled:
            otel_trace.initialize()
        logger.info(f'input backend={backend}, backend_config={backend_config}')
        logger.info(f'speculative_config={speculative_config}')
        backend_config = backend_config or (TurbomindEngineConfig()
                                            if backend == 'turbomind' else PytorchEngineConfig())
        self.model_name = model_name or model_path
        self._has_configured_model_name = bool(model_name)
        self.chat_template = get_chat_template(model_path, chat_template_config, trust_remote_code=trust_remote_code)
        self.tokenizer = Tokenizer(model_path, trust_remote_code=trust_remote_code)
        self.prompt_processor = MultimodalProcessor(self.tokenizer,
                                                    self.chat_template,
                                                    allowed_media_domains=allowed_media_domains)
        self.hf_gen_cfg = get_hf_gen_cfg(model_path, trust_remote_code=trust_remote_code)
        self.arch, self.hf_cfg = get_model_arch(model_path, trust_remote_code=trust_remote_code)
        self.session_len = (_get_and_verify_max_len(self.hf_cfg, None)
                            if backend_config.session_len is None else backend_config.session_len)
        backend_config.session_len = self.session_len
        if speculative_config is not None and backend == 'turbomind':
            logger.warning('speculative decoding is not supported by turbomind ')
        # build backend engine
        if backend == 'turbomind':
            self.engine = self._build_turbomind(model_path=model_path,
                                                backend_config=backend_config,
                                                trust_remote_code=trust_remote_code,
                                                **kwargs)
        elif backend == 'pytorch':
            self.engine = self._build_pytorch(model_path=model_path,
                                              backend_config=backend_config,
                                              trust_remote_code=trust_remote_code,
                                              speculative_config=speculative_config,
                                              **kwargs)
        else:
            raise ValueError(f'unsupported backend {backend}')
        self.backend_config = self.engine.engine_config
        self.speculative_config = speculative_config
        # Empty init blocks inference but still builds the model on device.
        # Only a completed sleep can be retried without offloading again.
        self._initial_offload_pending = backend_config.empty_init
        self._sleep_request: tuple[int, str | None, str] | None = None
        self.is_sleeping = backend_config.empty_init
        self.sleeping_tags: set[str] = set() if not backend_config.empty_init else {'weights', 'kv_cache'}
        logger.info(f'updated backend_config={self.backend_config}')

        # parameters for member functions
        self.stop_words = _stop_words(self.chat_template.stop_words, self.tokenizer)
        if self.stop_words is not None:
            self.stop_words = self.stop_words[0][0].tolist()
        self.backend = backend
        self.request_logger = RequestLogger(max_log_len)

        self.num_spec_token = 0 if backend == 'turbomind' or speculative_config is None \
            else speculative_config.num_speculative_tokens

        self.session_mgr = SessionManager()
        self.session_mgr.build_request_handle_pool(self.engine, self.backend_config.max_batch_size)

        # build stat loggers
        self._build_stat_loggers()
        self.epoch = 0
        self._last_scheduler_tick: int | None = None
        self._last_scheduler_tick_time: float = time.monotonic()
        self._dispatched_start_time: float | None = None
        self._idle_schedule_start_time: float | None = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()

    def close(self):
        self.session_mgr.clear()
        self.engine.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _build_turbomind(self,
                         model_path: str,
                         backend_config: TurbomindEngineConfig | None = None,
                         trust_remote_code: bool = False,
                         **kwargs):
        """Inner build method for turbomind backend."""
        from lmdeploy import turbomind
        if not turbomind.is_available():
            raise RuntimeError(
                'TurboMind was requested but its native module is unavailable.'
            ) from turbomind._import_error
        return turbomind.TurboMind.from_pretrained(
            model_path, engine_config=backend_config, trust_remote_code=trust_remote_code, **kwargs
        )

    def _build_pytorch(self,
                       model_path: str,
                       backend_config: PytorchEngineConfig | None = None,
                       speculative_config: SpeculativeConfig | None = None,
                       trust_remote_code: bool = False,
                       **kwargs):
        """Inner build method for pytorch backend."""
        from lmdeploy.pytorch.engine import Engine
        return Engine.from_pretrained(model_path,
                                      engine_config=backend_config,
                                      speculative_config=speculative_config,
                                      trust_remote_code=trust_remote_code,
                                      **kwargs)

    def _build_stat_loggers(self):
        self.stat_loggers = []

        if getattr(self.backend_config, 'enable_metrics', False):
            from lmdeploy.metrics.loggers import LoggingStatLogger, PrometheusStatLogger

            # currently, metrics in TM engine doesn't support dp
            dp_rank = self.backend_config.dp_rank if self.backend == 'pytorch' else 0

            logger.info(f'enable metrics, with dp: {self.backend_config.dp} dp_rank: {dp_rank}')
            self.stat_loggers = [
                LoggingStatLogger(dp_rank=dp_rank),
                PrometheusStatLogger(model_name=self.model_name, max_model_len=self.session_len, dp_rank=dp_rank)
            ]

            # set stats loggers of metrics processor
            metrics_processor.stat_loggers = self.stat_loggers

    def _if_session_stale(self, session: Session,
                                   input_token_len: int) -> GenOut | None:
        """If ``session.epoch`` was stamped by api_server and
        ``stop_all_session`` ran since then (the engine epoch changed), drop
        the session."""
        epoch = session.epoch
        if epoch is None or epoch == self.epoch:
            return None
        logger.info(f'[generate] drop stale session {session.session_id} '
                    f'(session.epoch={epoch}, async_engine.epoch={self.epoch})')
        return GenOut(response='',
                      input_token_len=input_token_len,
                      generate_token_len=0,
                      finish_reason='abort',
                      token_ids=[])

    async def get_schedule_metrics(self):
        result = self.engine.get_schedule_metrics()
        if asyncio.iscoroutine(result):
            return await result
        return result

    def _validate_scheduler_progress(self, metrics, scheduler_stall_timeout: float) -> tuple[bool, str]:
        now = time.monotonic()
        if self._last_scheduler_tick is None or metrics.scheduler_tick != self._last_scheduler_tick:
            self._last_scheduler_tick = metrics.scheduler_tick
            self._last_scheduler_tick_time = now
            self._idle_schedule_start_time = None

        if self.session_mgr.request_handle_pool.num_dispatched == 0:
            self._dispatched_start_time = None
            self._idle_schedule_start_time = None
            return True, ''

        if self._dispatched_start_time is None:
            self._dispatched_start_time = now

        if metrics.active_seqs + metrics.waiting_seqs == 0:
            if self._idle_schedule_start_time is None:
                self._idle_schedule_start_time = now
            if now - self._idle_schedule_start_time > scheduler_stall_timeout:
                return False, ('Backend has dispatched request handle(s), but schedule metrics report no active or '
                               'waiting sequences.')
        else:
            self._idle_schedule_start_time = None

        last_progress_time = max(self._last_scheduler_tick_time, self._dispatched_start_time)
        if now - last_progress_time > scheduler_stall_timeout:
            return False, f'Backend scheduler_tick has not advanced for {now - last_progress_time:.1f}s.'
        return True, ''

    @staticmethod
    def _make_health_result(status: str, message: str) -> dict:
        return dict(status=status, message=message)

    async def health_probe(self, scheduler_stall_timeout: float) -> dict:
        """Probe backend health and validate scheduler progress."""
        if self.is_sleeping:
            return self._make_health_result(
                status='sleeping',
                message='Engine is sleeping.',
            )

        backend_status = await self.engine.get_health_status()
        if not backend_status['alive']:
            return self._make_health_result(
                status='unhealthy',
                message=backend_status['message'] or 'Backend reported unhealthy.',
            )

        schedule_metrics = backend_status['schedule_metrics']
        if schedule_metrics is None:
            if self.session_mgr.request_handle_pool.num_dispatched == 0:
                self._dispatched_start_time = None
                self._idle_schedule_start_time = None
                return self._make_health_result(
                    status='healthy',
                    message=backend_status['message'] or 'Engine is healthy.',
                )
            return self._make_health_result(
                status='unhealthy',
                message='Backend did not return schedule metrics for dispatched request handle(s).',
            )

        valid_progress, invalid_message = self._validate_scheduler_progress(
            schedule_metrics,
            scheduler_stall_timeout=scheduler_stall_timeout,
        )
        if not valid_progress:
            return self._make_health_result(
                status='unhealthy',
                message=invalid_message,
            )

        return self._make_health_result(
            status='healthy',
            message=backend_status['message'] or 'Engine is healthy.',
        )

    async def do_log_stats(self):
        """Loop through CLI logger and Prometheus logger and output the
        metrics."""
        for stat_logger in self.stat_loggers:
            stat_logger.log()

    async def stop_all_session(self):
        """Stop all running sessions."""
        logger.info(f'stop all sessions, epoch {self.epoch} -> {self.epoch + 1}')
        self.epoch += 1
        await self.session_mgr.async_abort_all()
        logger.info('stopped all sessions')

    def _get_resume_event(self) -> asyncio.Event:
        if self._resume_event is None:
            self._resume_event = asyncio.Event()
            self._resume_event.set()
        return self._resume_event

    @staticmethod
    async def _check_aborted(session, abort_event) -> bool:
        if abort_event is not None and abort_event.is_set():
            return True
        is_disconnected = getattr(session, '_is_disconnected', None)
        if callable(is_disconnected):
            try:
                result = is_disconnected()
                if inspect.isawaitable(result):
                    result = await result
            except Exception:
                logger.exception('[generate] failed to check client disconnect state')
                return False
            if result:
                if abort_event is not None:
                    abort_event.set()
                return True
        return False

    @staticmethod
    def _finish_reason(outputs: EngineOutput, hit_stop_token: int, text_stop: str | None,
                       stop_ids: list[int]) -> str:
        if outputs.status == ResponseType.CANCEL and text_stop is None:
            return 'abort'
        native_stop = bool(hit_stop_token) or bool(outputs.token_ids and outputs.token_ids[-1] in stop_ids)
        return 'stop' if text_stop or native_stop else 'length'

    async def _wait_for_resume(self, resume_event: asyncio.Event, abort_event, session) -> bool:
        """Wait for wakeup or abort; return True when the request was aborted.

        Polls client disconnection only while parked during sleep, so the awake inference hot path allocates no polling
        tasks or timers.
        """
        while not resume_event.is_set():
            if await self._check_aborted(session, abort_event):
                return True
            waiters = [asyncio.create_task(resume_event.wait())]
            if abort_event is not None:
                waiters.append(asyncio.create_task(abort_event.wait()))
            try:
                await asyncio.wait(waiters, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    waiter.cancel()
                await asyncio.gather(*waiters, return_exceptions=True)
        return await self._check_aborted(session, abort_event)

    @staticmethod
    def _segment_gen_config(gen_config: GenerationConfig, *, is_first: bool, seg_start_gen: int,
                            orig_max_new_tokens: int | None, orig_min_new_tokens: int,
                            captured_r3_end: int) -> GenerationConfig:
        if is_first:
            return gen_config
        return dataclasses.replace(
            gen_config,
            max_new_tokens=(None if orig_max_new_tokens is None else orig_max_new_tokens - seg_start_gen),
            min_new_tokens=max(0, orig_min_new_tokens - seg_start_gen),
            internal_output_prefix_len=seg_start_gen,
            routed_experts_start_len=(captured_r3_end if gen_config.return_routed_experts else 0),
            migration_request=None,
            pd_prefill=False,
        )

    async def _discard_routed_experts_keys(self, keys: list[str]) -> None:
        if not keys:
            return
        try:
            result = self.engine.discard_routed_experts_keys(list(keys))
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception('[generate] failed to discard undelivered routed-expert keys')

    async def discard_routed_experts_keys(self, keys: list[str]) -> None:
        """Release undelivered routed-expert registrations through the
        engine."""
        await self._discard_routed_experts_keys(list(keys))

    async def sleep(self, level: int = 1, weight_version: str | None = None, mode: str = 'cancel'):
        """Sleep the model.

        Args:
            level (int): The sleep level. Level 1 sleep will offload the model
                weights and discard the kv cache. Level 2 sleep will
                discard both the model weights and the kv cache.
            weight_version (str): Expected committed Store version to retain at level 1.
            mode (str): ``cancel`` cancels active requests; ``suspend`` keeps
                their coroutine frames alive across an engine sleep.
        """
        if mode not in ('cancel', 'suspend'):
            raise RequestError(ErrorCode.INVALID_REQUEST, f'Unsupported sleep mode: {mode}')
        if level not in (1, 2):
            raise RequestError(ErrorCode.INVALID_REQUEST, 'Sleep level must be 1 or 2.')
        if mode == 'suspend':
            if self.backend != 'pytorch':
                raise RequestError(ErrorCode.UNSUPPORTED_FEATURE, 'Suspend sleep requires the PyTorch backend.')
            if weight_version is not None:
                raise RequestError(ErrorCode.INVALID_REQUEST,
                                   'Sleep mode="suspend" does not accept weight_version.')
        if weight_version is not None:
            if level != 1 or not weight_version:
                raise RequestError(ErrorCode.INVALID_REQUEST, 'weight_version requires level 1 and a non-empty value.')
            if self.backend != 'pytorch' or not await self.engine.can_reuse_weight_version(weight_version):
                raise RequestError(ErrorCode.REQUEST_CONFLICT,
                                   'Expected weight version is not committed on every worker.')
        if self.backend == 'pytorch':
            error_kwargs = {'mode': mode} if mode != 'cancel' else {}
            if error := await self.engine.get_sleep_error(level, **error_kwargs):
                raise RequestError(ErrorCode.UNSUPPORTED_FEATURE, error)
            # DP workers wait for wakeup after a successful sleep. A retry
            # must not wait for a second sleep signal under the lifecycle lock.
            if self.sleeping_tags == {'weights', 'kv_cache'} and not self._initial_offload_pending:
                if self._sleep_request == (level, weight_version, mode):
                    return
                raise RequestError(ErrorCode.REQUEST_CONFLICT, 'Wake up before changing the sleep request.')
            if self.sleeping_tags == {'kv_cache'} and self.backend_config.dp > 1:
                raise RequestError(ErrorCode.REQUEST_CONFLICT, 'Wake up the DP KV cache before sleeping again.')
        self._initial_offload_pending = False
        self.is_sleeping = True
        self.sleeping_tags = {'weights', 'kv_cache'}
        previous_policy_version = self.policy_version
        resume_event = self._get_resume_event()
        if mode == 'suspend':
            if self.policy_version is None:
                self.policy_version = 0
            self._sleep_mode = 'suspend'
            resume_event.clear()
        try:
            if mode != 'suspend':
                await self.stop_all_session()
            sleep_kwargs = {}
            if weight_version is not None:
                sleep_kwargs['weight_version'] = weight_version
            if self.backend == 'pytorch' and mode != 'cancel':
                sleep_kwargs['mode'] = mode
            await self.engine.sleep(level, **sleep_kwargs)
            self._sleep_request = (level, weight_version, mode)
        except BaseException:
            # RPC errors do not preserve the backend exception type. Only its
            # authoritative state can distinguish a rejected drain from partial sleep.
            try:
                state = await asyncio.wait_for(self.engine.get_health_status(), timeout=5)
                if state['alive'] and 'sleeping_tags' in state:
                    self.sleeping_tags = set(state['sleeping_tags'])
                    self.is_sleeping = bool(self.sleeping_tags)
            except Exception:
                logger.warning('Could not recover backend state after failed sleep.', exc_info=True)
            if not self.is_sleeping:
                self._sleep_mode = None
                self.policy_version = previous_policy_version
                resume_event.set()
            raise

    def wakeup(self, tags: list[str] | None = None, policy_version: int | None = None):
        """Wake up the model.

        Args:
            tags: An optional list of tags to reallocate the engine memory
                for specific memory allocations. Values must be in
                `("weights", "kv_cache")`. If None, all memory is reallocated.
                wake_up should be called with all tags (or None) before the
                engine is used again.
            policy_version: Optional rollout policy version installed by this wakeup.
        """
        if policy_version is not None:
            if type(policy_version) is not int or policy_version < 0:
                raise RequestError(ErrorCode.INVALID_REQUEST, 'policy_version must be a non-negative integer.')
        if not self.sleeping_tags or tags == []:
            return
        tags = list(self.sleeping_tags) if tags is None else tags
        if any(tag not in self.sleeping_tags for tag in tags):
            logger.warning(f'some tag in {tags} not in sleeping tags {self.sleeping_tags}')
            return
        self.engine.wakeup(tags)
        if policy_version is not None:
            self.policy_version = policy_version
        self._sleep_request = None
        # for TM backend, sleep/wakeup will reset gateway, therefore we need to rebuild instances
        if self.backend == 'turbomind' and 'kv_cache' in tags:
            self.session_mgr.build_request_handle_pool(self.engine, self.backend_config.max_batch_size)
        self.sleeping_tags = self.sleeping_tags - set(tags)
        self.is_sleeping = bool(self.sleeping_tags)
        if not self.sleeping_tags:
            self._sleep_mode = None
            self._get_resume_event().set()

    def complete_weights_update(self):
        """Record that externally supplied weights are ready.

        This does not wake the KV cache or enable inference. The caller must
        explicitly wake ``kv_cache`` after the weight update succeeds.
        """
        self.engine.complete_weights_update()
        self.sleeping_tags.discard('weights')
        self.is_sleeping = bool(self.sleeping_tags)

    def _determine_gen_config(self, input_ids, gen_config: GenerationConfig | None = None) -> GenerationConfig:
        """Determine the generation configuration."""
        gen_config = deepcopy(gen_config) or GenerationConfig()
        gen_config.convert_stop_bad_words_to_ids(self.tokenizer)
        gen_config.stop_token_ids = gen_config.stop_token_ids or self.stop_words
        gen_config.update_from_hf_gen_cfg(self.hf_gen_cfg, self.tokenizer.eos_token_id)
        if not gen_config.do_sample:
            # greedy decode
            gen_config.top_k = 1
            # avoid unnecessary process
            gen_config.temperature = 1.0
            gen_config.repetition_penalty = 1.0
        elif gen_config.random_seed is None:
            gen_config.random_seed = random.getrandbits(64)
        if gen_config.n > 1:
            logger.warning(f'n({gen_config.n}) > 1 hasn\'t been supported yet. Fallback to 1')
            gen_config.n = 1
        if gen_config.max_new_tokens is None:
            gen_config.max_new_tokens = max(0, self.session_len - len(input_ids))
        return gen_config

    async def _stream_with_multimodal_recompute(self, generator, handle, session, prompt):
        """Consume internal media requests before parser lookahead or output
        buffering."""
        async for output in generator:
            seq_id = output.input_multimodals_request
            if seq_id is None:
                yield output
                continue
            # A slow frontend may receive accepted tokens and the control event together.
            # Deliver those tokens before waiting for media I/O.
            if output.token_ids:
                yield dataclasses.replace(output, input_multimodals_request=None)
            if prompt is None:
                raise ValueError('PD recomputation requires the original multimodal request.')
            inputs = await self.prompt_processor.get_prompt_input(**prompt)
            await handle.async_resume_multimodal(session.session_id, seq_id, inputs)
            prompt = None

    @asynccontextmanager
    async def safe_run(self, handle, session, recompute_prompt=None, **kwargs):
        generator = handle.async_stream_infer(session.session_id, **kwargs)
        # async_stream_infer captured its own kwargs; do not retain large multimodal data here.
        kwargs.pop('multimodal', None)
        resumed_generator = self._stream_with_multimodal_recompute(generator, handle, session, recompute_prompt)

        async def cleanup_after_exception():
            # Use asyncio.shield to protect cleanup coroutines from being cancelled.
            # When a task is in cancelling state, bare `await` raises CancelledError
            # immediately. shield ensures the inner coroutine runs to completion.
            try:
                await asyncio.shield(handle.async_cancel(session.session_id))
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception(f'[safe_run] session {session.session_id} async_cancel failed.')

        try:
            yield resumed_generator
        except (asyncio.CancelledError, GeneratorExit) as e:
            logger.info(f'[safe_run] session {session.session_id} cancelled: {type(e).__name__}')
            await cleanup_after_exception()
            # Wrap as SafeRunException so that the outer `request_handle` context
            # manager in `session_manager.py` can distinguish a handled cancellation (caught by
            # `except SafeRunException: pass`) from an unexpected CancelledError.
            # Without this, the suppressed exception leaves the task in cancelling
            # state, causing a second CancelledError at the next await point.
            raise SafeRunException(f'Safe run exception for session {session.session_id}') from e
        except Exception as e:
            logger.exception(f'[safe_run] session {session.session_id} exception caught: {e}')
            await cleanup_after_exception()
            raise RequestError(ErrorCode.INTERNAL_ERROR) from e
        finally:
            await resumed_generator.aclose()
            await generator.aclose()

    @trace_preprocess
    async def preprocess(
            self,
            messages,
            session_id: int | Session,
            gen_config: GenerationConfig | None = None,
            tools: list[object] | None = None,
            reasoning_effort: Literal['low', 'medium', 'high', 'max'] | None = None,
            do_preprocess: bool = True,
            adapter_name: str | None = None,
            input_ids: list | None = None,
            enable_thinking: bool | None = None,
            chat_template_kwargs: dict | None = None,
            media_io_kwargs: dict[str, Any] | None = None,
            mm_processor_kwargs: dict[str, Any] | None = None,
            image_tokens_expanded: bool = False,
            abort_event: asyncio.Event | None = None,
            **kwargs) -> PreprocessedRequest:
        """Validate and prepare one request before generation starts.

        Exactly one of ``messages`` and ``input_ids`` must be supplied. Chat
        rendering, tokenization, multimodal processing, generation-config
        normalization, and context checks all complete before this coroutine
        returns.

        Returns:
            A single-use request accepted by :meth:`generate`.

        Raises:
            RequestError: If validation or preprocessing fails.
        """
        session = None
        remove_session_on_error = True

        def remove_session():
            if session is not None:
                if hasattr(session, 'unbind_abort'):
                    session.unbind_abort(abort_event)
                if remove_session_on_error:
                    self.session_mgr.remove(session)

        migration = gen_config.migration_request if gen_config is not None else None
        deferred_media = (migration is not None and migration.handoff is not None
                          and bool(migration.handoff.multimodal_spans))
        try:
            if ((messages is not None) ^ (input_ids is None)) and not (
                    deferred_media and messages is not None and input_ids is not None):
                raise RequestError(ErrorCode.INVALID_REQUEST,
                                   'You must specify exactly one of messages or input_ids.')
            if gen_config is not None and gen_config.response_format is not None:
                ensure_response_format_compilable(gen_config.response_format)
            if isinstance(session_id, Session):
                session = session_id
            elif isinstance(session_id, int):
                session = self.session_mgr.get(session_id)
            else:
                raise RequestError(
                    ErrorCode.INVALID_REQUEST,
                    f'Invalid session_id: {session_id}. It must be a Session or an integer.')
            if session._handle is not None or getattr(session, '_active_request', False):
                remove_session_on_error = False
                raise RequestError(
                    ErrorCode.REQUEST_CONFLICT,
                    f'Session {session.session_id} already has an active request.')
            if abort_event is None:
                if hasattr(session, 'bind_abort'):
                    abort_event = session.bind_abort()
                else:
                    abort_event = getattr(session, 'abort_event', None)

            chat_template_kwargs = chat_template_kwargs or {}
            effort = reasoning_effort if reasoning_effort is not None else chat_template_kwargs.get('reasoning_effort')
            validate_reasoning_effort(self, effort)
            if enable_thinking is not None:
                logger.warning('enable_thinking is deprecated, use chat_template_kwargs["enable_thinking"] instead')
                if chat_template_kwargs.get('enable_thinking') is None:
                    chat_template_kwargs['enable_thinking'] = enable_thinking
                else:
                    logger.warning('chat_template_kwargs["enable_thinking"] is already set, '
                                   'the value will not be overwritten by enable_thinking')

            recompute_prompt = None
            if messages is not None:
                self.request_logger.log_prompt(session, prompt=messages)
                processor_args = dict(
                    prompt=messages,
                    do_preprocess=do_preprocess,
                    adapter_name=adapter_name,
                    tools=tools,
                    reasoning_effort=reasoning_effort,
                    chat_template_kwargs=chat_template_kwargs,
                    media_io_kwargs=media_io_kwargs,
                    mm_processor_kwargs=mm_processor_kwargs,
                    **kwargs)
                if image_tokens_expanded:
                    if not isinstance(self.backend_config, PytorchEngineConfig):
                        raise ValueError('image_tokens_expanded requires a PyTorch engine')
                    processor_args['image_tokens_expanded'] = True
                if deferred_media:
                    # Keep raw IDs/placeholders and media options; never expand P's IDs again.
                    recompute_prompt = deepcopy(processor_args)
                else:
                    prompt_input = await self.prompt_processor.get_prompt_input(**processor_args)
                    prompt = prompt_input.get('prompt')
                    input_ids = prompt_input.get('input_ids')
            if messages is None or deferred_media:
                prompt = None
                if gen_config is not None and gen_config.migration_request is not None:
                    prompt = gen_config.migration_request.prompt_text
                    gen_config.migration_request.prompt_text = None
                prompt_input = dict(input_ids=input_ids)
                if prompt is not None:
                    prompt_input['prompt'] = prompt

            if input_ids is None:
                raise RequestError(ErrorCode.PREPROCESS_FAILED)
            input_len = len(input_ids)
            if input_len >= self.session_len:
                raise RequestError(
                    ErrorCode.CONTEXT_LENGTH_EXCEEDED,
                    f'Input length ({input_len}) must be smaller than the model context length ({self.session_len}).')

            gen_config = self._determine_gen_config(input_ids, gen_config=gen_config)
            if gen_config.routed_experts_start_len > input_len:
                raise RequestError(
                    ErrorCode.INVALID_REQUEST,
                    'routed_experts_start_len must not exceed the processed prompt length.')
            input_logprobs_requested = gen_config.logprob_start_len >= 0
            if input_logprobs_requested and gen_config.logprob_start_len >= input_len:
                raise RequestError(
                    ErrorCode.INVALID_REQUEST,
                    f'logprob_start_len({gen_config.logprob_start_len}) exceeds '
                    f'the last source position for processed input_ids length({input_len}).')
            if input_logprobs_requested and gen_config.max_new_tokens != 0:
                raise RequestError(ErrorCode.INVALID_REQUEST, 'logprob_start_len requires max_new_tokens=0.')
            if gen_config.max_new_tokens < 1 and not input_logprobs_requested:
                raise RequestError(
                    ErrorCode.INVALID_REQUEST,
                    f'max_new_tokens must be at least 1, got {gen_config.max_new_tokens}.')
            if self.backend_config.enable_prefix_caching and (gen_config.output_last_hidden_state == 'all'
                                                              or gen_config.output_logits == 'all'):
                raise RequestError(
                    ErrorCode.UNSUPPORTED_FEATURE,
                    "Outputting all tokens' logits or last_hidden_state is not supported when prefix caching is on.")

            self.request_logger.log_inputs(session,
                                           prompt=prompt,
                                           prompt_token_ids=input_ids,
                                           gen_config=gen_config,
                                           adapter_name=adapter_name)
            logger.info(f'session={session.session_id}, '
                        f'input_tokens={input_len}, '
                        f'max_new_tokens={gen_config.max_new_tokens}, '
                        f'prep={do_preprocess}')
            return PreprocessedRequest(session=session,
                                       inputs=prompt_input,
                                       input_token_len=input_len,
                                       gen_config=gen_config,
                                       adapter_name=adapter_name,
                                       recompute_prompt=recompute_prompt,
                                       abort_event=abort_event)
        except (asyncio.CancelledError, GeneratorExit):
            metrics_processor.increase_total_requests()
            metrics_processor.increase_failed_requests('cancel')
            remove_session()
            raise
        except RequestError:
            metrics_processor.increase_total_requests()
            metrics_processor.increase_failed_requests('error')
            remove_session()
            raise
        except (TypeError, ValueError) as e:
            metrics_processor.increase_total_requests()
            metrics_processor.increase_failed_requests('error')
            remove_session()
            raise RequestError(ErrorCode.INVALID_REQUEST, str(e)) from e
        except Exception as e:
            logger.exception('[preprocess] request preprocessing failed')
            metrics_processor.increase_total_requests()
            metrics_processor.increase_failed_requests('error')
            remove_session()
            raise RequestError(ErrorCode.PREPROCESS_FAILED,
                               _client_visible_preprocess_message(e)) from e

    @staticmethod
    def _request_error_from_status(status: ResponseType) -> RequestError:
        if status == ResponseType.INPUT_LENGTH_ERROR:
            return RequestError(ErrorCode.CONTEXT_LENGTH_EXCEEDED)
        if status == ResponseType.NOT_SUPPORTED:
            return RequestError(ErrorCode.UNSUPPORTED_FEATURE)
        if status in (ResponseType.SESSION_REPEAT, ResponseType.PREFIX_CACHE_CONFLICT):
            return RequestError(ErrorCode.REQUEST_CONFLICT)
        if status in (ResponseType.ENGINE_STOP_ERROR, ResponseType.SESSION_NOT_EXIST, ResponseType.HANDLER_NOT_EXIST,
                      ResponseType.NO_QUEUE):
            return RequestError(ErrorCode.ENGINE_UNAVAILABLE)
        return RequestError(ErrorCode.INTERNAL_ERROR)

    @trace_generate
    async def generate(self,
                       request: PreprocessedRequest,
                       stream_response: bool = True,
                       content_stop: ChatContentStop | None = None):
        """Generate responses from a single-use preprocessed request.

        Raw prompts are intentionally rejected; call :meth:`preprocess` first.
        """
        if not isinstance(request, PreprocessedRequest):
            raise TypeError('generate requires a PreprocessedRequest returned by preprocess')
        if request.consumed:
            raise RequestError(ErrorCode.REQUEST_CONFLICT, 'The preprocessed request has already been consumed.')
        request.consumed = True
        metrics_processor.increase_total_requests()

        resume_event = self._get_resume_event()
        session = request.session
        session_id = session.session_id
        prompt_input = request.inputs
        multimodal = prompt_input.pop('multimodal', None)
        input_ids = prompt_input['input_ids']
        base_inputs = {key: value for key, value in prompt_input.items() if key != 'input_ids'}
        full_token_ids = list(input_ids)
        gen_config = request.gen_config
        adapter_name = request.adapter_name
        input_len = request.input_token_len
        orig_max_new_tokens = gen_config.max_new_tokens
        orig_min_new_tokens = gen_config.min_new_tokens or 0
        session_removed = False

        def remove_session_once():
            nonlocal session_removed
            if not session_removed:
                self.session_mgr.remove(session)
                session_removed = True

        abort_event = (request.abort_event
                       if request.abort_event is not None else getattr(session, 'abort_event', None))
        input_logprobs_requested = gen_config.logprob_start_len >= 0
        logprob_token_ids = (full_token_ids[gen_config.logprob_start_len + 1:]
                             if input_logprobs_requested else None)

        def is_error(status):
            return status not in [ResponseType.SUCCESS, ResponseType.FINISH, ResponseType.CANCEL,
                                  ResponseType.SUSPENDED]

        stop_ids = []
        if not gen_config.ignore_eos:
            stop_ids = gen_config.stop_token_ids or []
        stale = self._if_session_stale(session, input_len)
        if stale is not None:
            metrics_processor.increase_failed_requests('abort')
            if hasattr(session, 'unbind_abort'):
                session.unbind_abort(abort_event)
            remove_session_once()
            yield stale
            return
        session._remove_on_request_exit = False
        migration = gen_config.migration_request
        pd_receive = migration is not None and migration.handoff is not None
        # Only the detokenizer may use a suffix. The model, PD validation,
        # resume segments, usage accounting and logprobs still see the original input.
        detokenize_token_ids = (
            self.tokenizer.detokenize_context(input_ids, gen_config.skip_special_tokens)
            if pd_receive and isinstance(self.tokenizer, Tokenizer) else full_token_ids)
        state = DetokenizeState(len(detokenize_token_ids), emitted_prefix_chars=0 if content_stop is not None else None)
        response = ''
        response_chunks: list[str] = []
        finish_reason = None
        prompt_cached_tokens: int | None = None
        cached_tokens = 0
        gen_len = 0
        text_stop = None
        hit_stop_token = 0
        req_stats = RequestStats(prompt_tokens=input_len)
        req_stats.pd_import = migration is not None
        observe_output = request.trace.observe if request.trace is not None else None
        resolve_separator = content_stop.resolve_separator if content_stop else None
        first_segment = True
        weight_spans: list[list[int]] = []
        r3_keys: list[str] = []
        r3_arrays: list[Any] = []
        r3_committed_rows: list[int] = []
        captured_r3_end = gen_config.routed_experts_start_len
        r3_delivered = False
        aborted = False
        deferred_separator_outs: list[GenOut] = []

        async def _empty_following():
            if False:
                yield None

        async def rollback_deferred_tail(accepted_gen_len: int, seg_start_gen: int, handle) -> None:
            nonlocal gen_len, captured_r3_end
            deferred_separator_outs.clear()
            unyielded = gen_len - accepted_gen_len
            if unyielded <= 0:
                return
            gen_len = accepted_gen_len
            del full_token_ids[input_len + gen_len:]
            if detokenize_token_ids is not full_token_ids:
                del detokenize_token_ids[len(detokenize_token_ids) - unyielded:]
            rem = max(0, seg_start_gen - accepted_gen_len)
            while rem > 0 and weight_spans:
                take = min(rem, weight_spans[-1][1])
                weight_spans[-1][1] -= take
                rem -= take
                if weight_spans[-1][1] == 0:
                    weight_spans.pop()
            target_r3_end = max(gen_config.routed_experts_start_len, input_len + gen_len - 1)
            while r3_committed_rows and captured_r3_end > target_r3_end:
                drop = captured_r3_end - target_r3_end
                last_rows = r3_committed_rows[-1]
                idx = len(r3_committed_rows) - 1
                if drop >= last_rows:
                    r3_committed_rows.pop()
                    captured_r3_end -= last_rows
                    if r3_arrays:
                        r3_arrays.pop()
                    else:
                        old_key = r3_keys.pop(idx)
                        await asyncio.shield(self._discard_routed_experts_keys([old_key]))
                else:
                    keep = last_rows - drop
                    r3_committed_rows[-1] = keep
                    captured_r3_end -= drop
                    if r3_arrays:
                        r3_arrays[-1] = r3_arrays[-1][:keep]
                    else:
                        r3_keys[idx] = await handle.trim_routed_experts(r3_keys[idx], keep)

        def decode_batch(batch: EngineOutput, rows: slice | None = None) -> GenOut:
            nonlocal state, response, gen_len
            ids_offset = state.ids_offset
            new_tokens = batch.token_ids if rows is None else batch.token_ids[rows]
            full_token_ids.extend(new_tokens)
            if detokenize_token_ids is not full_token_ids:
                detokenize_token_ids.extend(new_tokens)
            gen_len = len(full_token_ids) - input_len
            response, state = self.tokenizer.detokenize_incrementally(
                detokenize_token_ids, state, skip_special_tokens=gen_config.skip_special_tokens,
                spaces_between_special_tokens=gen_config.spaces_between_special_tokens)
            response_chunks.append(response)
            out = GenOut(response, input_len, gen_len, token_ids=detokenize_token_ids[ids_offset:],
                         logprob_token_ids=logprob_token_ids, logprobs=batch.logprobs, logits=batch.logits,
                         last_hidden_state=batch.last_hidden_state, routed_experts=batch.routed_experts,
                         cache_block_ids=batch.cache_block_ids, pd_handoff=batch.pd_handoff,
                         cached_tokens=cached_tokens)
            if rows is not None:
                if out.logprobs is not None:
                    out.logprobs = out.logprobs[rows]
                if out.logits is not None:
                    out.logits = out.logits[rows]
                if out.last_hidden_state is not None:
                    out.last_hidden_state = out.last_hidden_state[rows]
            return out

        def record_span(version: int, count: int) -> None:
            if count <= 0:
                return
            if weight_spans and weight_spans[-1][0] == version:
                weight_spans[-1][1] += count
            else:
                weight_spans.append([int(version), int(count)])

        outcome_recorded = False

        def finish(outcome: str) -> None:
            nonlocal outcome_recorded
            # Closing the stream after its terminal yield must not count a cancellation.
            if outcome_recorded:
                return
            outcome_recorded = True
            if outcome == 'success':
                metrics_processor.increase_succeeded_requests()
            else:
                metrics_processor.increase_failed_requests(outcome)

        def record_output(output, iteration, specdecode):
            # Settle at the same boundary used by the latency and token counters.
            metrics_processor.queue_update((output, req_stats, iteration, specdecode))
            if output.status == ResponseType.FINISH:
                finish('success')
            elif output.status == ResponseType.CANCEL:
                finish('abort')

        @asynccontextmanager
        async def measured_handle(handle_scope):
            # Handle acquisition can fail before safe_run. Capture cancellation
            # inside the scope because request_handle consumes SafeRunException.
            try:
                async with handle_scope as handle:
                    try:
                        yield handle
                    except (asyncio.CancelledError, GeneratorExit, SafeRunException):
                        finish('error' if getattr(session, 'output_error', False) else 'cancel')
                        raise
            except (asyncio.CancelledError, GeneratorExit):
                finish('cancel')
                raise
            except Exception:
                finish('error')
                raise

        session._active_request = True
        try:
            while True:
                if not resume_event.is_set() and await self._wait_for_resume(resume_event, abort_event, session):
                    aborted = True
                    break
                if await self._check_aborted(session, abort_event):
                    aborted = True
                    break
                stale = self._if_session_stale(session, input_len)
                if stale is not None:
                    while deferred_separator_outs:
                        yield deferred_separator_outs.pop(0)
                    finish('abort')
                    yield stale
                    return
                handle_scope = (session.request_handle(pd_receive=True) if first_segment and pd_receive
                                else session.request_handle())
                async with measured_handle(handle_scope) as handle:
                    if not resume_event.is_set():
                        continue
                    if await self._check_aborted(session, abort_event):
                        aborted = True
                        break
                    is_first = first_segment
                    first_segment = False
                    seg_start_gen = gen_len
                    seg_version = self.policy_version or 0
                    seg_cfg = self._segment_gen_config(
                        gen_config,
                        is_first=is_first,
                        seg_start_gen=seg_start_gen,
                        orig_max_new_tokens=orig_max_new_tokens,
                        orig_min_new_tokens=orig_min_new_tokens,
                        captured_r3_end=captured_r3_end,
                    )
                    seg_inputs = dict(base_inputs)
                    seg_inputs['input_ids'] = list(full_token_ids)
                    if multimodal is not None:
                        seg_inputs['multimodal'] = multimodal
                    if is_first and request.trace is not None:
                        request.trace.handle_ready = time.monotonic()
                    if is_first:
                        logger.debug(f'[generate] session {session_id} started')
                    hit_stop_token = 0
                    read_ahead = None
                    seg_deferred = False
                    async with self.safe_run(handle,
                                             session=session,
                                             recompute_prompt=request.recompute_prompt if is_first else None,
                                             **seg_inputs,
                                             gen_config=seg_cfg,
                                             adapter_name=adapter_name,
                                             stream_output=stream_response) as gen:
                        # We use this as default outputs in case the async_stream_infer of the Engine yields
                        # empty generator.
                        outputs = EngineOutput(ResponseType.INTERNAL_ENGINE_ERROR, [])
                        gen_for_iter = gen
                        if resolve_separator is not None:
                            read_ahead = BufferedEngineStream(gen)
                            gen_for_iter = read_ahead
                        async for outputs in gen_for_iter:
                            if observe_output is not None:
                                observe_output(outputs)
                            if isinstance(getattr(outputs, 'routed_experts', None), str):
                                if outputs.routed_experts not in r3_keys:
                                    r3_keys.append(outputs.routed_experts)
                            req_metrics = outputs.req_metrics
                            if req_metrics is not None:
                                if prompt_cached_tokens is None:
                                    prompt_cached_tokens = req_metrics.cached_tokens or 0
                                if (req_metrics.cached_tokens or 0) != prompt_cached_tokens:
                                    req_metrics = copy(req_metrics)
                                    req_metrics.cached_tokens = prompt_cached_tokens
                                    if dataclasses.is_dataclass(outputs):
                                        outputs = dataclasses.replace(outputs, req_metrics=req_metrics)
                                    else:
                                        outputs = copy(outputs)
                                        outputs.req_metrics = req_metrics
                            cached_tokens = prompt_cached_tokens or 0
                            iteration_stats = IterationStats()  # per-iteration stats
                            specdecode_stats = SpeculativeDecodingStats(
                                self.num_spec_token) if self.num_spec_token > 0 else None
                            if content_stop is None:
                                record_output(outputs, iteration_stats, specdecode_stats)
                            metric_output = outputs
                            try:
                                if is_error(outputs.status):
                                    break
                                before_batch = gen_len
                                if deferred_separator_outs and not seg_deferred:
                                    assert resolve_separator is not None and read_ahead is not None
                                    seg_deferred = await read_ahead.resolve(
                                        resolve_separator, outputs, 0, stop_ids)
                                    if not seg_deferred:
                                        while deferred_separator_outs:
                                            prev_out = deferred_separator_outs.pop(0)
                                            yield prev_out
                                            if content_stop is not None and content_stop.matched:
                                                await rollback_deferred_tail(
                                                    prev_out.generate_token_len, seg_start_gen, handle)
                                                seg_start_gen = gen_len
                                                before_batch = gen_len
                                                break
                                if content_stop is None or not content_stop.matched:
                                    if hit_stop_token or not outputs.token_ids:
                                        continue
                                    hit_stop_token = outputs.token_ids[-1] in stop_ids
                                    visible_len = len(outputs.token_ids) - hit_stop_token
                                    before_batch = gen_len
                                    if (content_stop is not None and visible_len > 1
                                            and (state.prev_tokens is None
                                                 or state.read_offset != len(state.prev_tokens)
                                                 or not content_stop.can_skip_token_steps(
                                                     outputs.token_ids[:visible_len]))):
                                        steps = (slice(i, i + 1) for i in range(visible_len))
                                    else:
                                        steps = (slice(None, -1) if hit_stop_token else None,)
                                    for rows in steps:
                                        out = decode_batch(outputs, rows)
                                        if seg_deferred:
                                            deferred_separator_outs.append(out)
                                            continue
                                        if (resolve_separator is not None and read_ahead is not None and out.response
                                                and not out.response.strip('\n')
                                                and content_stop.can_match_separator()):
                                            offset = gen_len - before_batch
                                            if state.emitted_prefix_chars:
                                                # This ID already starts a non-newline UTF-8 character after separator.
                                                offset -= 1
                                            if await read_ahead.resolve(resolve_separator, outputs, offset, stop_ids):
                                                seg_deferred = True
                                                deferred_separator_outs.append(out)
                                                continue
                                        yield out
                                        if content_stop is not None and content_stop.matched:
                                            break

                                if (content_stop is None or not content_stop.matched
                                        or outputs.status == ResponseType.CANCEL):
                                    continue
                                text_stop = content_stop.matched
                                accepted = outputs.token_ids[:gen_len - before_batch]
                                if outputs.status == ResponseType.SUCCESS:
                                    await handle.async_cancel(session_id)
                                    if gen_config.return_routed_experts:
                                        # Expert data is published only on FINISH or CANCEL.
                                        async for terminal in gen_for_iter:
                                            if isinstance(getattr(terminal, 'routed_experts', None), str):
                                                if terminal.routed_experts not in r3_keys:
                                                    r3_keys.append(terminal.routed_experts)
                                            if terminal.status != ResponseType.SUCCESS:
                                                outputs = terminal
                                                break
                                        else:
                                            outputs = EngineOutput(ResponseType.INTERNAL_ENGINE_ERROR, [])
                                status = outputs.status if is_error(outputs.status) else ResponseType.FINISH
                                if len(accepted) < len(metric_output.token_ids) and req_metrics is not None:
                                    # The batch timestamp belongs to the discarded tail. Keep the first
                                    # boundary and prefill summary without mutating the engine's metrics.
                                    req_metrics = copy(req_metrics)
                                    req_metrics.token_timestamp = 0.0
                                metric_output = dataclasses.replace(
                                    metric_output, status=status, token_ids=accepted, req_metrics=req_metrics)
                                if request.trace is not None and status == ResponseType.FINISH:
                                    request.trace.terminal = True
                                break
                            finally:
                                if content_stop is not None:
                                    # One event per engine batch. A content stop completes the request at its
                                    # accepted prefix.
                                    record_output(metric_output, iteration_stats, specdecode_stats)
                    # end of generator loop
                    self.request_logger.log_response(session_id, response_chunks)
                    seg_outputs = outputs
                    seg_status = seg_outputs.status
                    if seg_status == ResponseType.SUSPENDED and await self._check_aborted(session, abort_event):
                        aborted = True
                        break
                    if is_error(seg_status):
                        logger.error('session %s finished with status %s: %s', session_id, seg_status,
                                     seg_outputs.error_msg or 'engine returned no error detail')
                        finish('error')
                        raise self._request_error_from_status(seg_status)
                    will_suspend = (seg_status == ResponseType.SUSPENDED
                                    and text_stop is None
                                    and not hit_stop_token
                                    and (input_logprobs_requested
                                         or orig_max_new_tokens is None
                                         or gen_len < orig_max_new_tokens))
                    if deferred_separator_outs and not will_suspend:
                        if resolve_separator is not None and seg_status != ResponseType.CANCEL:
                            await resolve_separator(_empty_following())
                        while deferred_separator_outs:
                            prev_out = deferred_separator_outs.pop(0)
                            yield prev_out
                            if content_stop is not None and content_stop.matched and seg_status != ResponseType.CANCEL:
                                text_stop = content_stop.matched
                                await rollback_deferred_tail(prev_out.generate_token_len, seg_start_gen, handle)
                                seg_start_gen = min(seg_start_gen, gen_len)
                                break
                    seg_count = gen_len - seg_start_gen
                    seg_finish = self._finish_reason(seg_outputs, hit_stop_token, text_stop, stop_ids)
                    extra_stop_token = int(
                        seg_finish == 'stop' and not input_logprobs_requested
                        and gen_config.include_stop_str_in_output
                        and not text_stop and bool(seg_outputs.token_ids))
                    suspended = (seg_status == ResponseType.SUSPENDED
                                 and text_stop is None
                                 and not hit_stop_token
                                 and (input_logprobs_requested
                                      or orig_max_new_tokens is None
                                      or gen_len < orig_max_new_tokens))
                    raw_routes = seg_outputs.routed_experts
                    if suspended:
                        seg_rows = 0 if seg_count == 0 else max(0, input_len + gen_len - 1 - captured_r3_end)
                        needs_trim = False
                    else:
                        seg_rows = max(0, input_len + gen_len + extra_stop_token - 1 - captured_r3_end)
                        needs_trim = bool(text_stop) or (seg_finish == 'stop' and not extra_stop_token)
                    if raw_routes is not None and seg_status in (
                            ResponseType.FINISH, ResponseType.CANCEL, ResponseType.SUSPENDED):
                        has_prior_r3 = bool(r3_arrays) or any(k != raw_routes for k in r3_keys)
                        discard_empty_r3 = seg_rows == 0 and (suspended or has_prior_r3)
                        if isinstance(raw_routes, str):
                            if discard_empty_r3:
                                await asyncio.shield(self._discard_routed_experts_keys([raw_routes]))
                                if raw_routes in r3_keys:
                                    r3_keys.remove(raw_routes)
                            else:
                                key = (await handle.trim_routed_experts(raw_routes, seg_rows)
                                       if needs_trim else raw_routes)
                                if raw_routes in r3_keys:
                                    r3_keys[r3_keys.index(raw_routes)] = key
                                elif key not in r3_keys:
                                    r3_keys.append(key)
                                r3_committed_rows.append(seg_rows)
                        elif not discard_empty_r3:
                            r3_arrays.append(raw_routes[:seg_rows] if (needs_trim or suspended) else raw_routes)
                            r3_committed_rows.append(seg_rows)
                    captured_r3_end += seg_rows
                    record_span(seg_version, seg_count + extra_stop_token)
                    if suspended:
                        continue
                    finish_reason = seg_finish
                    finish('abort' if finish_reason == 'abort' else 'success')

                    # utf-8 char at the end means it's a potential unfinished byte sequence
                    if content_stop is not None or not response.endswith('�'):
                        # avoid returning the last response twice
                        response = ''
                    token_ids_out = []
                    logits = None
                    last_hidden_state = None
                    logprobs = None
                    if input_logprobs_requested:
                        logprobs = seg_outputs.logprobs
                    elif (gen_config.include_stop_str_in_output and finish_reason == 'stop' and not text_stop):
                        # return the eos token id (MUST be in a list), eos string, eos token's logits and so on
                        token_ids_out = seg_outputs.token_ids[-1:] if seg_outputs.token_ids else []
                        response = (self.tokenizer.decode(token_ids_out, skip_special_tokens=False)
                                    if token_ids_out else '')
                        logits = (seg_outputs.logits[-1:]
                                  if seg_outputs.logits is not None and len(seg_outputs.logits) else None)
                        last_hidden_state = (seg_outputs.last_hidden_state[-1:]
                                             if seg_outputs.last_hidden_state else None)
                        logprobs = seg_outputs.logprobs[-1:] if seg_outputs.logprobs else None
                        gen_len += extra_stop_token

                    final_r3: Any = None
                    if r3_arrays:
                        final_r3 = r3_arrays[0] if len(r3_arrays) == 1 else np.concatenate(r3_arrays, axis=0)
                    elif r3_keys:
                        final_r3 = r3_keys[0] if len(r3_keys) == 1 else list(r3_keys)
                    logger.info(f'session {session_id} finished, reason '
                                f'"{finish_reason}", input_tokens '
                                f'{input_len}, output_tokens {gen_len}')
                    stop_sequence = text_stop
                    if finish_reason == 'stop' and stop_sequence is None:
                        # Match against the same token IDs used by GenerationConfig,
                        # before the terminal token is discarded from visible output.
                        last_token_id = (seg_outputs.token_ids[-1] if seg_outputs.token_ids
                                         else (full_token_ids[-1] if full_token_ids else None))
                        if last_token_id is not None:
                            stop_sequence = next((word for word in gen_config.stop_words or []
                                                  if last_token_id in
                                                  self.tokenizer.indexes_containing_token(word)), None)
                    emit_spans = weight_spans if weight_spans and self.policy_version is not None else None
                    yield GenOut(response,
                                 input_len,
                                 gen_len,
                                 finish_reason,
                                 token_ids=token_ids_out,
                                 logprob_token_ids=logprob_token_ids,
                                 logprobs=logprobs,
                                 logits=logits,
                                 last_hidden_state=last_hidden_state,
                                 routed_experts=final_r3,
                                 cache_block_ids=seg_outputs.cache_block_ids,
                                 pd_handoff=seg_outputs.pd_handoff,
                                 cached_tokens=cached_tokens,
                                 stop_sequence=stop_sequence,
                                 weight_version_spans=emit_spans)
                    r3_delivered = True
                    return
                # request_handle suppresses SafeRunException/CancelledError:
                # exit without resubmitting the cancelled request.
                return
            if aborted:
                while deferred_separator_outs:
                    yield deferred_separator_outs.pop(0)
                finish('abort')
                yield GenOut('', input_len, gen_len, 'abort', token_ids=[], cached_tokens=cached_tokens)
                return
        except (asyncio.CancelledError, GeneratorExit):
            finish('cancel')
            raise
        except Exception:
            finish('error')
            raise
        finally:
            if not outcome_recorded:
                finish('cancel')
            session._active_request = False
            if hasattr(session, 'unbind_abort'):
                session.unbind_abort(abort_event)
            elif (abort_event is not None and abort_event.is_set()
                    and getattr(session, 'abort_event', None) is abort_event):
                session.abort_event = asyncio.Event()
            multimodal = None
            if r3_keys and not r3_delivered:
                try:
                    await asyncio.shield(self._discard_routed_experts_keys(list(r3_keys)))
                except BaseException:
                    logger.exception('[generate] failed to discard undelivered routed-expert keys')
            remove_session_once()

    def start_loop(self, loop, use_async_api=False):
        """Start engine loop.

        When using pytorch backend with dp > 1, all dp_rank should receive at least one request before it can start
        processing (warmup). Since pytorch engine will bound to event loop, the pipeline can only choose either the
        synchronous apis(__call__, stream_infer, etc.) or the asynchronous api (generate) during its lifetime.

        The purpose of this function is to allow users to choose whether to use the synchronous interface or the
        asynchronous interface for the pipeline.
        """
        self.session_mgr.attach_event_loop(loop)
        if hasattr(self.engine, 'start_loop'):
            if use_async_api:
                return self.engine.start_loop()
            else:
                fut = concurrent.futures.Future()

                def _start_loop(fut):
                    res = self.engine.start_loop()
                    fut.set_result(res)

                loop.call_soon_threadsafe(_start_loop, fut)
                return fut.result()
        else:
            return True

    """ DistServe Async Engine API Begin """

    def free_cache(self, session_id: int):
        if self.engine.end_session(session_id):
            logger.debug(f'successfully free session {session_id}')
        else:
            logger.warning(f'Invalid Free session {session_id}.')

    def p2p_initialize(self, init_request: DistServeInitRequest):
        return self.engine.p2p_initialize(init_request)

    def p2p_connect(self, conn_request: list[DistServeConnectionRequest]):
        return self.engine.p2p_connect(conn_request)

    def p2p_drop_connect(self, drop_conn_request: list[DistServeDropConnectionRequest]):
        return self.engine.p2p_drop_connect(drop_conn_request)

    """ DistServe Async Engine API End """

    async def async_get_reward_score(self, input_ids: list) -> list[float]:
        """Async version of get_reward_score."""
        supported_reward_models = ['InternLM2ForRewardModel', 'Qwen2ForRewardModel']
        if self.arch not in supported_reward_models:
            raise ValueError(f'{self.arch} is not in reward model list: {supported_reward_models}')
        assert isinstance(input_ids, list)
        assert all(isinstance(x, int) for x in input_ids) or all(isinstance(x, list) for x in input_ids)
        # Make input_ids a list of token_id list
        input_ids = [input_ids] if isinstance(input_ids[0], int) else input_ids

        logits = await self.async_get_logits(input_ids=input_ids)

        logits = [x.squeeze() for x in logits]
        scores = [x[-1].cpu().item() for x in logits]
        return scores

    async def async_get_logits(self,
                               input_ids,
                               sessions: list['Session'] | None = None) -> list[torch.Tensor]:
        assert input_ids and all(isinstance(_, list) for _ in input_ids)
        assert sessions is None or (len(sessions) == len(input_ids))

        logits = [None] * len(input_ids)

        async def _proc(session, i):
            async with session.request_handle() as handle:
                input_len = len(input_ids[i])
                # TODO(lvhan): Fix the ugly code later on
                max_new_tokens = 1 if self.backend == 'turbomind' else 0
                # The reason to set `top_k=1` is that pt engine crashes at top_k sampling stage
                # when perform inference on a reward model.
                gen_config = GenerationConfig(max_new_tokens=max_new_tokens, output_logits='all', top_k=1)
                async with self.safe_run(handle,
                                         session=session,
                                         input_ids=input_ids[i],
                                         gen_config=gen_config,
                                         stream_output=False) as gen:
                    async for outputs in gen:
                        pass
                    logits[i] = outputs.logits[:input_len, :]

        create_sessions = False
        if sessions is None:
            create_sessions = True
            sessions = [self.session_mgr.get() for _ in range(len(input_ids))]
        tasks = [_proc(session, i) for i, session in enumerate(sessions)]
        await asyncio.gather(*tasks)
        if create_sessions:
            for session in sessions:
                self.session_mgr.remove(session)
        return logits

    async def async_get_ppl(self, input_ids: list[int]) -> float:
        """Get the perplexity (mean cross-entropy loss) of a single input
        prompt.

        Args:
            input_ids (list[int]): the input token ids to score.

        Returns:
            float: the mean cross-entropy loss of the input, matching
                ``Pipeline.get_ppl``.
        """
        if self.backend_config.enable_prefix_caching:
            raise ValueError('async_get_ppl is not supported when prefix caching is on.')
        if self.speculative_config is not None:
            raise ValueError('async_get_ppl is not supported when speculative decoding is on.')
        # position i predicts token i+1, so the last position has no target
        num_scored = len(input_ids) - 1
        if num_scored < 1:
            raise ValueError('input must have at least 2 tokens to compute ppl.')

        ce_loss = None
        session = self.session_mgr.get()
        try:
            async with session.request_handle() as handle:
                # The reason to set `top_k=1` is that pt engine crashes at top_k sampling stage
                # when perform inference on a reward model.
                gen_config = GenerationConfig(max_new_tokens=1, return_ppl=True, top_k=1)
                async with self.safe_run(handle,
                                         session=session,
                                         input_ids=input_ids,
                                         gen_config=gen_config,
                                         stream_output=False) as gen:
                    async for outputs in gen:
                        pass
                    ce_loss = outputs.ce_loss
        finally:
            self.session_mgr.remove(session)
        if ce_loss is None:
            raise ValueError('async_get_ppl failed to compute ce_loss.')
        # normalize the summed NLL by the number of scored tokens
        return ce_loss / num_scored
