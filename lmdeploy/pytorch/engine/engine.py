# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import ctypes
import gc
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from lmdeploy.messages import PytorchEngineConfig, RequestMetrics, ResponseType, SpeculativeConfig
from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.disagg.conn.engine_conn import EngineP2PConnection
from lmdeploy.pytorch.disagg.conn.protocol import (
    DistServeConnectionRequest,
    DistServeDropConnectionRequest,
    DistServeInitRequest,
)
from lmdeploy.utils import configure_runai_streamer, get_logger, get_model, is_runai_model

from ..adapter.adapter import AdapterManager
from ..config import CacheConfig, ModelConfig
from ..kv_connector import KVConnectorRole, build_kv_connector, prepare_kv_connector_config
from ..messages import MessageStatus, SchedulerSequence, UpdateTokenMode
from ..multimodal.data_type import ensure_multimodal_content_hashes
from ..paging import Scheduler
from ..strategies import build_strategy_factory
from .base import EngineBase
from .config_builder import ConfigBuilder
from .engine_checker import EngineChecker
from .executor import build_executor, get_distributed_executor_backend
from .request import Request, RequestManager, RequestType, Response

logger = get_logger('lmdeploy')

SeqList = list[SchedulerSequence]
_INPUT_REQUEST_TYPES = {RequestType.ADD_SESSION, RequestType.ADD_MESSAGE}
_SLEEPING_TAGS = {'weights', 'kv_cache'}


@dataclass
class InferOutput:
    """The output of the model inference."""

    session_id: int
    resp: Response
    token_ids: np.ndarray | list[int]
    meta: Any = None
    finish: bool = False
    logits: torch.Tensor = None
    logprobs: torch.Tensor = None

    # send cache blocks back for migration in Disaggregated LLM Serving
    # when Prefill Engine is Done.
    cache_block_ids: list[int] = None
    pd_handoff: dict | None = None

    # for logging
    req_metrics: RequestMetrics = None

    # expert ids
    routed_experts: np.ndarray = None

    # summed, unnormalized cross-entropy (NLL) of the input prompt
    ce_loss: float = None
    input_multimodals_request: int | None = None


def _build_seq_meta(model_config: ModelConfig, cache_config: CacheConfig, seq_strategy: Any, sampling_strategy: Any):
    from lmdeploy.pytorch.messages import SequenceMeta

    seq_meta = SequenceMeta(cache_config.block_size,
                            strategy=seq_strategy,
                            sampling_strategy=sampling_strategy,
                            use_mrope=model_config.use_mrope)
    return seq_meta


def response_reqs(req_manager: RequestManager,
                  resp: Response,
                  resp_type: ResponseType,
                  data: Any = None,
                  err_msg: str = ''):
    """response."""
    if resp.type in (ResponseType.FINISH, ResponseType.SUSPENDED):
        return
    resp.type = resp_type
    resp.data = data
    resp.err_msg = err_msg
    req_manager.response(resp)


def _validate_runai_speculative_loading(specdecode_config, dist_config, empty_init: bool):
    """Reject S3 draft loads that only a subset of target TP ranks enter."""
    if (not empty_init and specdecode_config is not None and specdecode_config.model
            and is_runai_model(specdecode_config.model) and dist_config.tp > 1
            and specdecode_config.dist_config.tp == 1):
        raise ValueError('Run:ai 0.17.0 S3 draft loading requires every target TP rank to participate; '
                         'a TP=1 draft with target TP>1 loads only on the leader and can deadlock. '
                         'Use target TP=1 or a draft method that loads on all target ranks.')


class Engine(EngineBase):
    """The inference engine of lmdeploy pytorch.

    Args:
        model_path (str): The hugging face model path.
        engine_config (PytorchEngineConfig): The config of the Engine.
        trust_remote_code (bool): Trust remote code.
    """

    def __init__(
        self,
        model_path: str,
        engine_config: PytorchEngineConfig = None,
        trust_remote_code: bool = False,
        speculative_config: SpeculativeConfig = None,
    ) -> None:
        engine_config = ConfigBuilder.update_engine_config(engine_config)
        dist_config = ConfigBuilder.build_dist_config(engine_config)

        # frequently gc would cause latency spike
        # default threshold (700, 10, 10)
        # WARNING: I don't know if it is a good idea to put gc setting here.
        gc.set_threshold(10000, 100, 100)

        # dist args
        logger.info('PyTorch parallel configuration: requested_tp=%d, world_size=%d, dp=%d, '
                    'attn_tp=%d, mlp_tp=%d, moe_tp=%d, ep=%d, dcp=%d',
                    engine_config.tp, dist_config.world_size, dist_config.dp, dist_config.attn_tp,
                    dist_config.mlp_tp, dist_config.moe_tp, dist_config.ep, dist_config.dcp)
        self.tp = engine_config.tp
        self.dp = engine_config.dp
        self.dp_rank = engine_config.dp_rank

        if is_runai_model(model_path):
            configure_runai_streamer(engine_config.model_loader_extra_config or {})

        # download models and adapters
        if not os.path.exists(model_path):
            model_path = get_model(model_path, engine_config.download_dir, engine_config.revision)

        adapters = engine_config.adapters
        if adapters is not None and len(adapters) > 0:
            adapters = self._download_adapters(adapters, engine_config)

        # check environment
        checker = EngineChecker(model_path=model_path,
                                engine_config=engine_config,
                                dist_config=dist_config,
                                trust_remote_code=trust_remote_code,
                                logger=logger)
        checker.handle()

        # build configs
        scheduler_config = ConfigBuilder.build_scheduler_config(engine_config)
        cache_config = ConfigBuilder.build_cache_config(engine_config)
        backend_config = ConfigBuilder.build_backend_config(engine_config)
        distributed_executor_backend = engine_config.distributed_executor_backend
        transfer_config = cache_config.kv_transfer_config
        if (distributed_executor_backend is None and transfer_config is not None
                and transfer_config.is_kv_transfer_instance):
            distributed_executor_backend = get_distributed_executor_backend(
                dist_config.world_size,
                dist_config.dp,
                engine_config.device_type,
                logger,
            )
        prepare_kv_connector_config(
            cache_config,
            model_path=model_path,
            dist_config=dist_config,
            distributed_executor_backend=distributed_executor_backend,
        )
        memdecode_config = ConfigBuilder.build_memdecode_config(model_path,
                                                                engine_config,
                                                                cache_config,
                                                                dist_config,
                                                                trust_remote_code=trust_remote_code,
                                                                )
        if memdecode_config is not None and speculative_config is not None:
            raise ValueError('MemDecode and speculative decoding cannot be enabled together.')
        misc_config = ConfigBuilder.build_misc_config(engine_config)
        misc_config.memdecode_config = memdecode_config
        # spec decode
        self.specdecode_config = ConfigBuilder.build_specdecode_config(model_path,
                                                                       speculative_config,
                                                                       engine_config,
                                                                       cache_config,
                                                                       dist_config,
                                                                       trust_remote_code=trust_remote_code,
                                                                       )
        _validate_runai_speculative_loading(self.specdecode_config, dist_config, engine_config.empty_init)

        # Mirror the scheduler reservation in both target and draft cache bounds.
        cache_config.decode_lookahead = scheduler_config.prefill_interval
        if self.specdecode_config is not None:
            if self.specdecode_config.method == 'deepseek_mtp':
                from lmdeploy.pytorch.strategies.ar_spec.engine import ARSpecEngineStrategy

                strategy = ARSpecEngineStrategy(scheduler_config, cache_config,
                                                self.specdecode_config.num_speculative_tokens)
                cache_config.decode_lookahead = strategy.get_prealloc_size(True)
            if self.specdecode_config.cache_config is not None:
                self.specdecode_config.cache_config.decode_lookahead = cache_config.decode_lookahead

        # build model agent
        self.executor = build_executor(
            model_path,
            cache_config=cache_config,
            backend_config=backend_config,
            dist_config=dist_config,
            misc_config=misc_config,
            adapters=adapters,
            device_type=engine_config.device_type,
            distributed_executor_backend=distributed_executor_backend,
            dtype=engine_config.dtype,
            specdecode_config=self.specdecode_config,
            trust_remote_code=trust_remote_code,
        )
        self.executor.init()

        # strategies
        self.strategy_factory = build_strategy_factory(self.model_config, self.executor.misc_config,
                                                       self.specdecode_config)
        self.sampling_strategy = self.strategy_factory.build_sampling_strategy()
        self.model_agent_strategy = self.strategy_factory.build_model_agent_strategy()
        self.engine_strategy = self.strategy_factory.build_engine_strategy(cache_config=cache_config,
                                                                           scheduler_config=scheduler_config)
        self.seq_strategy = self.strategy_factory.build_sequence_strategy()

        self.input_processor = self.executor.get_input_processor()
        cache_config = self.executor.cache_config
        self.adapter_manager = self._build_adapter_manager(adapters)
        self.seq_meta = _build_seq_meta(model_config=self.model_config,
                                        cache_config=cache_config,
                                        seq_strategy=self.seq_strategy,
                                        sampling_strategy=self.sampling_strategy)
        scheduler_connector = build_kv_connector(
            KVConnectorRole.SCHEDULER,
            cache_config,
            tp_size=dist_config.attn_tp,
            kv_head_replica_num=self.model_config.num_replicate_key_value_heads,
        )
        self.scheduler = Scheduler(
            scheduler_config,
            cache_config,
            seq_meta=self.seq_meta,
            kv_connector=scheduler_connector,
        )

        # engine args
        self.model_path = model_path
        self.engine_config = engine_config
        self.scheduler_config = scheduler_config
        self.cache_config = cache_config
        self.backend_config = backend_config
        self.dist_config = dist_config
        self.misc_config = self.executor.misc_config
        self.max_session_len = self._get_max_session_len()
        self.engine_config.num_cpu_blocks = self.cache_config.num_cpu_blocks
        self.engine_config.num_gpu_blocks = self.cache_config.num_gpu_blocks
        self.engine_config.max_prefill_token_num = self.cache_config.max_prefill_token_num

        self.req_manager = self._bind_request_manager()
        # Empty init deliberately omits weights and KV cache readiness. Keep
        # internal requests blocked until both resources have been completed.
        self._sleeping_tags = _SLEEPING_TAGS.copy() if self.misc_config.empty_init else set()
        if self._sleeping_tags:
            self._block_new_inputs()
        self._weights_update_lock: asyncio.Lock | None = None
        self._multimodal_session_trim_count = max(0, _envs.multimodal_session_trim_count)
        self._multimodal_session_end_count = 0

        # create main thread
        self.req_manager.set_main_loop_func(self.async_loop)
        self._loop_main = None
        self._engine_loop = None

        # for PD Disaggregation
        # For migrating prefill request to decode engine
        self.migration_event: asyncio.Event = None
        # For backpressure prefill request when cache is full
        self.perfill_watermark_event: asyncio.Event = None

        self.engine_conn = EngineP2PConnection(self)

    @classmethod
    def from_pretrained(cls,
                        pretrained_model_name_or_path: str,
                        engine_config: PytorchEngineConfig = None,
                        speculative_config: SpeculativeConfig = None,
                        trust_remote_code: bool = False,
                        **kwargs):
        """Lmdeploy python inference engine.

        Args:
            pretrained_model_name_or_path (str):
                It could be one of the following options:
                    - i) The model_id of a lmdeploy-quantized model hosted
                      inside a model repo on huggingface.co, such as
                      "lmdeploy/llama2-chat-70b-4bit", etc.
                    - ii) The model_id of a model hosted inside a model repo
                      on huggingface.co, such as "internlm/internlm2-chat-7b",
                      "Qwen/Qwen2.5-7B-Instruct"
                      and so on.
            engine_config (PytorchEngineConfig): Pytorch engine config.
            trust_remote_code (bool): Trust remote code
        """
        if engine_config is not None and engine_config.enable_mp_engine:
            # Reject an invalid layout in the caller before launching an engine process.
            engine_config = ConfigBuilder.normalize_dp(engine_config)
            dist_config = ConfigBuilder.build_dist_config(engine_config)
            if (speculative_config is not None and speculative_config.model
                    and is_runai_model(speculative_config.model)):
                cache_config = ConfigBuilder.build_cache_config(engine_config)
                specdecode_config = ConfigBuilder.build_specdecode_config(
                    pretrained_model_name_or_path, speculative_config, engine_config,
                    cache_config, dist_config, trust_remote_code=trust_remote_code)
                _validate_runai_speculative_loading(specdecode_config, dist_config, engine_config.empty_init)
            from .mp_engine import build_mp_engine
            backend = engine_config.mp_engine_backend
            return build_mp_engine(
                backend=backend,
                model_path=pretrained_model_name_or_path,
                engine_config=engine_config,
                speculative_config=speculative_config,
                trust_remote_code=trust_remote_code
            )
        if len(kwargs) > 0:
            logger.debug(f'Get unexpected kwargs: {kwargs}')
        return cls(
            model_path=pretrained_model_name_or_path,
            engine_config=engine_config,
            speculative_config=speculative_config,
            trust_remote_code=trust_remote_code
        )

    def _download_adapters(self, adapters: dict[str, str], engine_config: PytorchEngineConfig):
        """Download adapters."""
        download_dir = engine_config.download_dir
        revision = engine_config.revision
        new_adapters = dict()
        for name, path in adapters.items():
            if os.path.exists(path):
                new_adapters[name] = path
                continue
            new_path = get_model(path, download_dir=download_dir, revision=revision)
            new_adapters[name] = new_path

        return new_adapters

    def _build_adapter_manager(self, adapters):
        return AdapterManager(adapters)

    def _bind_request_manager(self):
        """Bind request manager."""
        req_manager = RequestManager()
        req_manager.bind_func(RequestType.ADD_SESSION, self._on_add_session)
        req_manager.bind_func(RequestType.STOP_SESSION, self._on_stop_session)
        req_manager.bind_func(RequestType.END_SESSION, self._on_end_session)
        req_manager.bind_func(RequestType.ADD_MESSAGE, self._on_add_message)
        req_manager.bind_func(RequestType.RESUME_MULTIMODAL, self._on_resume_multimodal)
        return req_manager

    def _response(self, resp: Response, resp_type: ResponseType, data: Any = None, err_msg: str = ''):
        """response."""
        return response_reqs(self.req_manager, resp, resp_type, data, err_msg)

    def _get_max_session_len(self):
        """Get max session len."""
        return self.cache_config.resolve_session_len(self.scheduler_config.max_session_len)

    def _on_add_session(self, reqs: list[Request], **kwargs):
        """On add session callback."""
        for req in reqs:
            session_id = req.data['session_id']
            resp = req.data.get('response', True)
            resp_type = ResponseType.SESSION_REPEAT
            if self.scheduler.get_session(session_id) is None:
                self.scheduler.add_session(session_id)
                resp_type = ResponseType.SUCCESS
            if resp:
                self._response(req.resp, resp_type)

    def _on_stop_session(self, reqs: list[Request], **kwargs):
        """On stop session callback."""
        for req in reqs:
            session_id = req.data['session_id']
            resp = req.data.get('response', True)
            resp_type = ResponseType.SESSION_NOT_EXIST
            session = self.scheduler.get_session(session_id)
            if session is not None:
                stopped_resp_ids = set()
                for seq in session.sequences.values():
                    if seq.status not in (MessageStatus.STOPPED, MessageStatus.TO_BE_MIGRATED):
                        continue
                    _resp: Response = getattr(seq, 'resp', None)
                    if _resp is not None:
                        stopped_resp_ids.add(id(_resp))
                self.scheduler.stop_session(session_id)
                for seq in session.sequences.values():
                    _resp: Response = getattr(seq, 'resp', None)
                    if _resp is not None and id(_resp) not in stopped_resp_ids:
                        self.req_manager.reject_request(_resp)
                resp_type = ResponseType.SUCCESS
            if resp:
                self._response(req.resp, resp_type)

    @staticmethod
    def _try_mem_trim():
        """Try to trim memory."""
        try:
            gc.collect()
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception as e:
            logger.debug(f'Memory trim failed: {e}')

    @staticmethod
    def _has_multimodal_session(session) -> bool:
        """Check whether session has multimodal history."""
        for seq in session.sequences.values():
            history_multimodals = getattr(seq, 'history_multimodals', None)
            if history_multimodals is not None and not history_multimodals.empty():
                return True
        return False

    def _maybe_trim_multimodal_session(self, has_multimodal: bool):
        """Trim host memory after enough multimodal sessions have ended."""
        trim_count = getattr(self, '_multimodal_session_trim_count', max(0, _envs.multimodal_session_trim_count))
        if not has_multimodal or trim_count <= 0:
            return

        self._multimodal_session_end_count = getattr(self, '_multimodal_session_end_count', 0) + 1
        if self._multimodal_session_end_count < trim_count:
            return

        self._multimodal_session_end_count = 0
        self._try_mem_trim()

    def _on_end_session(self, reqs: list[Request], **kwargs):
        """On end session callback."""
        for req in reqs:
            session_id = req.data['session_id']
            resp = req.data.get('response', True)
            resp_type = ResponseType.SESSION_NOT_EXIST
            session = self.scheduler.get_session(session_id)
            if session is not None:
                msgs = list(session.sequences.values())
                if len(msgs) > 0 and msgs[0].preserve_cache:
                    if not self.scheduler.pd_coordinator.holds(msgs[0]):
                        msgs[0].finish()
                else:
                    self.end_session(session_id)
                resp_type = ResponseType.SUCCESS
            if resp:
                self._response(req.resp, resp_type)

    def _on_add_message(self, reqs: list[Request], **kwargs):
        """On add message callback."""
        valid_reqs = []
        for req in reqs:
            req_data = req.data
            sampling_param = req_data['sampling_param']
            if self.specdecode_config is not None and getattr(sampling_param, 'logprob_start_len', -1) >= 0:
                self._response(req.resp, ResponseType.NOT_SUPPORTED,
                               err_msg='logprob_start_len is not supported with speculative decoding.')
                continue
            if self._is_dflash2():
                from lmdeploy.pytorch.spec_decode.dflash_utils import validate_dflash2_sampling
                try:
                    validate_dflash2_sampling(sampling_param)
                except ValueError as exc:
                    self._response(req.resp, ResponseType.NOT_SUPPORTED, err_msg=str(exc))
                    continue
            session_id = req_data['session_id']
            if self.scheduler and self.scheduler.get_session(session_id) is None:
                self._response(req.resp, ResponseType.SESSION_NOT_EXIST)
                continue
            if self.specdecode_config is not None and self.specdecode_config.method in ('dflash', 'dspark'):
                fmt = sampling_param.response_format
                if fmt and (not isinstance(fmt, dict) or fmt.get('type', 'text') != 'text'):
                    self._response(req.resp, ResponseType.NOT_SUPPORTED,
                                   err_msg=f'{self.specdecode_config.method} does not support guided decoding.')
                    continue
            valid_reqs.append(req)
            if req_data.get('input_multimodals', None) is None:
                continue
            elif self.input_processor is None:
                logger.warning('Do not support Multimodal inputs.')
                continue
            input_ids = req_data['token_ids']
            input_multimodals = req_data['input_multimodals']
            if len(input_multimodals) == 0:
                req_data['input_multimodals'] = None
                continue

            if self.engine_config.language_model_only:
                # ignore multimodal inputs
                req_data['input_multimodals'] = None
                logger.warning('Running in language-model-only mode; multimodal inputs will be ignored.')
                continue

            result = self.input_processor.preprocess_input(input_ids, input_multimodals)

            input_ids = result.input_ids
            input_multimodals = result.input_multimodals
            if self.cache_config.needs_prefix_cache_identity:
                input_multimodals = ensure_multimodal_content_hashes(input_multimodals)

            req_data['token_ids'] = input_ids
            req_data['input_multimodals'] = input_multimodals

        if len(valid_reqs) > 0:
            self._add_message(valid_reqs)

    def _on_resume_multimodal(self, reqs: list[Request], **kwargs):
        """Install deferred PD media on the original sequence, then allow local
        recomputation."""
        for req in reqs:
            data = req.data
            session = self.scheduler.get_session(data['session_id'])
            seq = session.sequences.get(data['seq_id']) if session is not None else None
            if seq is None or seq.status != MessageStatus.WAITING_FOR_MULTIMODALS:
                self._response(req.resp, ResponseType.SESSION_NOT_EXIST)
                continue
            try:
                result = self.input_processor.preprocess_input(data['input_ids'], data['multimodal'])
                seq.restore_pd_multimodals(result.input_ids, result.input_multimodals)
            except (ValueError, RuntimeError) as error:
                self._response(seq.resp, ResponseType.INTERNAL_ENGINE_ERROR, err_msg=str(error))
                self.scheduler.end_session(seq.session_id)
                self._response(req.resp, ResponseType.INTERNAL_ENGINE_ERROR, err_msg=str(error))
                continue
            seq.state.activate()
            logger.info('PD multimodal recompute ready: session=%s seq=%s generated=%s',
                        seq.session_id, seq.seq_id, seq.num_new_tokens)
            self._response(req.resp, ResponseType.SUCCESS)

    def _add_message(self, reqs: list[Request]):

        def __update_max_new_tokens(msg):
            """Update max new tokens."""
            max_session_len = self.max_session_len
            sampling_param = msg.sampling_param
            max_new_tokens = sampling_param.max_new_tokens
            num_all_tokens = msg.num_valid_ids
            if self.engine_config.role == EngineRole.Prefill and msg.pd_prompt_tokens is None:
                sampling_param.max_new_tokens = 1
            elif max_new_tokens + num_all_tokens > max_session_len:
                logger.warning(
                    f'session[{msg.session_id}]: num tokens is larger than max session len {max_session_len}. '
                    f'Update max_new_tokens={max_session_len - num_all_tokens}.')
                sampling_param.max_new_tokens = max_session_len - num_all_tokens

        scheduler = self.scheduler
        for req in reqs:
            session_id = req.data['session_id']
            sess = scheduler.get_session(session_id)
            if sess is None:
                self._response(req.resp, ResponseType.SESSION_NOT_EXIST)
                continue
            # TODO: support 1 session n sequence
            sampling_param = req.data['sampling_param']
            # Check the expanded prompt before allocating a sequence, including for direct Engine callers.
            if self.cache_config.requires_single_prefill and (
                    sess.sequences or sampling_param.max_new_tokens != 0
                    or len(req.data['token_ids']) > self.cache_config.max_prefill_token_num
                    or req.data.get('migration_request') is not None or req.data.get('preserve_cache')
                    or req.data.get('with_cache')):
                self._response(req.resp, ResponseType.NOT_SUPPORTED,
                               err_msg='Noncausal Decision requires a single prefill without history or decoding.')
                continue
            if len(sess.sequences) == 0:
                migration_request = req.data.get('migration_request')
                assert len(req.data['token_ids']) > 0, ('Empty input is not allowed.')
                sess.add_sequence(req.data['token_ids'],
                                  sampling_param=sampling_param,
                                  adapter_name=req.data['adapter_name'],
                                  multimodals=req.data.get('input_multimodals'),
                                  input_embeddings=req.data.get('input_embeddings', ),
                                  migration_request=migration_request,
                                  resp_cache=req.data.get('with_cache'),
                                  preserve_cache=req.data.get('preserve_cache'))
                msg = next(iter(sess.sequences.values()))
                if req.data.get('pd_prefill'):
                    if sampling_param.max_new_tokens == 0:
                        scheduler.end_session(session_id)
                        self._response(req.resp, ResponseType.INTERNAL_ENGINE_ERROR,
                                       err_msg='PD handoff requires at least one generated token.')
                        continue
                    if (self.engine_config.role != EngineRole.Prefill or not msg.preserve_cache
                            or not self.engine_conn.cache_schema):
                        scheduler.end_session(session_id)
                        self._response(req.resp, ResponseType.INTERNAL_ENGINE_ERROR,
                                       err_msg='pd_prefill requires a preserving Prefill request and v2 handshake.')
                        continue
                    msg.prepare_pd_prefill()
                if migration_request:
                    if migration_request.handoff is not None:
                        try:
                            scheduler.pd_coordinator.validate_receive(
                                msg, self.engine_conn.cache_schema, attn_tp=self.dist_config.attn_tp)
                            num_drafts = self.engine_strategy.get_num_decode_tokens() - 1
                            if len(migration_request.handoff.draft_token_ids) != num_drafts:
                                raise ValueError('PD draft count does not match the decode strategy.')
                            self._engine_loop.start_pd_receive(msg)
                        except (ValueError, RuntimeError) as error:
                            scheduler.end_session(session_id)
                            self._response(req.resp, ResponseType.INTERNAL_ENGINE_ERROR, err_msg=str(error))
                            continue
                        logger.info('PD receive queued: transfer_id=%s session_id=%s seq_id=%s '
                                    'remote_engine_id=%s migration_waiting=%s running=%s',
                                    migration_request.handoff.transfer_id, session_id, msg.seq_id,
                                    migration_request.remote_engine_id, len(scheduler.migration_waiting),
                                    scheduler.num_running())
                    self.migration_event.set()
            else:
                msg = next(iter(sess.sequences.values()))
                msg.update_token_ids(
                    req.data['token_ids'],
                    multimodals=req.data.get('input_multimodals'),
                    embeddings=req.data.get('input_embeddings'),
                    mode=UpdateTokenMode.INPUTS,
                )
                if self.model_config.enable_replayssm and self.model_config.model_paradigm == 'ar_spec':
                    # Admission owns reclamation: prefetched work may still
                    # reference the stopped row until the next scheduling turn.
                    msg.replayssm_recompute_pending = True
                msg.sampling_param = sampling_param
                msg.activate()

            __update_max_new_tokens(msg)
            msg.resp = req.resp

    @property
    def model_config(self) -> ModelConfig:
        """Model config."""
        return self.executor.model_config

    @property
    def vocab_size(self) -> int:
        """Output vocabulary size from the resolved model configuration."""
        return self.model_config.vocab_size

    def p2p_initialize(self, init_request: DistServeInitRequest):
        return self.engine_conn.p2p_initialize(init_request)

    def get_pd_engine_info(self):
        from lmdeploy.pytorch.disagg.config import DistServeEngineConfig, MigrationBackend
        cache, dist = self.cache_config, self.dist_config
        return DistServeEngineConfig(
            tp_size=dist.attn_tp, dp_size=dist.dp, ep_size=dist.ep, pp_size=None, dp_rank=dist.dp_rank,
            block_size=cache.block_size, num_cpu_blocks=cache.num_cpu_blocks, num_gpu_blocks=cache.num_gpu_blocks,
            engine_epoch=self.scheduler.pd_coordinator.epoch,
            control_batch_version=1,
            control_peers=self.engine_conn.connected_peer_epochs(),
            protocol_version=2 if cache.migration_backend == MigrationBackend.Mooncake else 1).model_dump()

    def pd_control(self, request):
        # Expected control conflicts must survive MP RPC, which otherwise
        # flattens remote exceptions and loses their HTTP status mapping.
        try:
            self.engine_conn.apply_control(request)
        except ValueError as error:
            return dict(status='CONFLICT', error=str(error))
        return dict(status='SUCCESS')

    def p2p_connect(self, conn_request: DistServeConnectionRequest):
        return self.engine_conn.p2p_connect(conn_request)

    def p2p_drop_connect(self, drop_conn_request: DistServeDropConnectionRequest):
        return self.engine_conn.p2p_drop_connect(drop_conn_request)

    def _loop_finally(self):
        """Finally process for dist."""
        self.scheduler.pd_coordinator.require_drained()
        logger.info('Cleanup executor.')
        self.migration_event = None
        try:
            self.scheduler.shutdown()
        except BaseException:
            try:
                self.executor.release()
            except BaseException:
                logger.exception('Executor release also failed after scheduler shutdown failure.')
            raise
        else:
            self.executor.release()

    def _is_dflash2(self):
        """Return whether the configured draft uses the DFlash2
        architecture."""
        from lmdeploy.pytorch.spec_decode.dflash_utils import is_dflash2
        spec = getattr(self, 'specdecode_config', None)
        return spec is not None and is_dflash2(spec.model_config.hf_config)

    def _check_dflash2_weight_update(self):
        """Reject live weight replacement for DFlash2; it requires engine
        recreation."""
        if self._is_dflash2():
            raise ValueError('DFlash2 live weight replacement is not supported; recreate the engine.')

    def update_params(self, request: Any):
        """Update params."""
        self._check_dflash2_weight_update()
        self.executor.update_params(request)

    def _get_weights_update_lock(self):
        """Get the disaggregated weights-update lock."""
        if self._weights_update_lock is None:
            self._weights_update_lock = asyncio.Lock()
        return self._weights_update_lock

    async def _run_weights_update(self, func, *args):
        """Run one serialized disaggregated weights-update operation."""
        self._check_dflash2_weight_update()
        async with self._get_weights_update_lock():
            return await asyncio.to_thread(func, *args)

    async def get_checkpoint_engine_status(self):
        """Get checkpoint-engine readiness from all local model workers."""
        statuses = await asyncio.to_thread(self.executor.get_checkpoint_engine_status)
        try:
            self._check_dflash2_weight_update()
        except ValueError as exc:
            statuses = [dict(status, ready=False, message=str(exc)) for status in statuses]
        return statuses

    async def update_weights_from_ipc(self, request: Any, reject_reason: str | None = None):
        """Receive weights through checkpoint-engine CUDA IPC."""
        return await self._run_weights_update(self.executor.update_weights_from_ipc,
                                              request, reject_reason)

    def complete_weights_update(self):
        """Record successful initialization/update without waking KV cache."""
        self._sleeping_tags.discard('weights')

    async def init_weights_update_group(self, request: Any):
        """Init disaggregated weights-update process group."""
        return await self._run_weights_update(self.executor.init_weights_update_group, request)

    async def update_weights_from_distributed(self, request: Any):
        """Receive weights through the disaggregated process group."""
        return await self._run_weights_update(self.executor.update_weights_from_distributed, request)

    async def destroy_weights_update_group(self, request: Any):
        """Tear down a previously initialized weights-update process group."""
        return await self._run_weights_update(self.executor.destroy_weights_update_group, request)

    def _block_new_inputs(self, suspend: bool = False):
        """Block new inference work from engine instances."""
        logger.info('PyTorch engine is blocking new inference requests.')
        self.req_manager.block_request_types(_INPUT_REQUEST_TYPES, suspend=suspend)

    def _unblock_new_inputs(self):
        """Allow inference work from engine instances."""
        logger.info('PyTorch engine is allowing new inference requests.')
        self.req_manager.unblock_request_types(_INPUT_REQUEST_TYPES)

    def _cancel_and_end_all_sessions(self):
        """Cancel active responses and remove all scheduler sessions."""
        self._end_all_sessions(suspend=False)

    def _end_all_sessions(self, suspend: bool = False):
        """End all scheduler sessions, cancelling or suspending active
        responses."""
        count = 0
        sessions = list(self.scheduler.get_sessions())
        session_ids = [session.session_id for session in sessions]
        for session in sessions:
            for seq in list(session.sequences.values()):
                resp: Response = getattr(seq, 'resp', None)
                if resp is None or resp.is_done:
                    continue
                if suspend:
                    if resp.type in (ResponseType.FINISH, ResponseType.CANCEL):
                        continue
                    self.req_manager.suspend_request(resp)
                else:
                    self.req_manager.reject_request(resp, reason='engine sleep')
                count += 1

        # Sleep releases KV cache, so every existing scheduler session becomes
        # invalid even when the original request asked to preserve cache.
        for session_id in session_ids:
            self.end_session(session_id)
        action = 'suspended' if suspend else 'cancelled'
        logger.info('PyTorch engine sleep cleanup %s %s active responses and ended %s sessions.',
                    action, count, len(session_ids))

    async def get_sleep_error(self, level: int = 1, mode: str = 'cancel') -> str | None:
        """Return an unsupported sleep reason without changing engine state."""
        if level != 1 and self._is_dflash2():
            return 'DFlash2 supports only level-1 sleep; level-2 storage replacement is not supported.'
        if mode == 'suspend' and not getattr(self.executor, 'supports_suspend_sleep', True):
            return 'Sleep mode="suspend" is not supported by the deprecated MP executor; use RayExecutor.'
        return None

    async def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Check whether the executor can reuse the requested Store version."""
        return await self.executor.can_reuse_weight_version(weight_version)

    async def discard_routed_experts_keys(self, keys: list[str]) -> None:
        """Release routed-expert registrations that were never delivered."""
        from .engine_instance import EngineInstance
        await EngineInstance.discard_routed_experts_keys(list(keys))

    async def sleep(self, level: int = 1, weight_version: str | None = None, mode: str = 'cancel'):
        """Sleep.

        ``mode='suspend'`` preserves active request frames as SUSPENDED
        responses so the frontend can continue them after wakeup.
        """
        if mode not in ('cancel', 'suspend'):
            raise ValueError(f'Unsupported sleep mode: {mode!r}')
        if mode == 'suspend' and weight_version is not None:
            raise ValueError('Sleep mode="suspend" does not accept a committed weight_version')
        error_kwargs = {'mode': mode} if mode != 'cancel' else {}
        if error := await self.get_sleep_error(level, **error_kwargs):
            raise ValueError(error)
        logger.info('PyTorch engine sleep requested: level=%s mode=%s.', level, mode)
        previous_tags = self._sleeping_tags.copy()
        previous_reject_type = self.req_manager._blocked_reject_type
        newly_blocked = {kind for kind in _INPUT_REQUEST_TYPES if not self.req_manager.is_request_blocked(kind)}
        # log sleep tags so we can resume at the right condition in wakeup.
        if weight_version is not None:
            if level != 1 or not weight_version:
                raise ValueError('Committed-weight reuse requires level 1 and a non-empty weight_version')
            if not await self.can_reuse_weight_version(weight_version):
                raise ValueError('Expected weight version is not committed on every worker')
        self._sleeping_tags = _SLEEPING_TAGS.copy()
        # block ADD_MESSAGE and ADD_SESSION
        self._block_new_inputs(suspend=(mode == 'suspend'))
        try:
            if self._engine_loop is not None:
                await self._engine_loop.drain_for_sleep()
                logger.info('PyTorch engine loop drained for sleep.')
            if mode == 'suspend':
                queue = getattr(getattr(self, '_engine_loop', None), 'resp_queue', None)
                if queue is not None:
                    for _ in range(16):
                        if queue.empty():
                            break
                        await asyncio.sleep(0)
                    if not queue.empty():
                        raise RuntimeError('Engine resp_queue did not drain before suspend')
                self._end_all_sessions(suspend=True)
            else:
                self._cancel_and_end_all_sessions()
            self.scheduler.pd_coordinator.require_drained()
        except BaseException:
            # Workers are still awake. A rejected drain must not leave an awake
            # engine permanently paused; existing PD holds remain authoritative.
            self._sleeping_tags = previous_tags
            self.req_manager.unblock_request_types(newly_blocked)
            self.req_manager._blocked_reject_type = previous_reject_type
            if self._engine_loop is not None and not previous_tags:
                self._engine_loop.resume_from_sleep()
            raise
        if weight_version is None:
            await self.executor.sleep(level)
        else:
            await self.executor.sleep(level, weight_version=weight_version)
        self.scheduler.reset_cache_after_worker_drain()
        self.engine_conn.reset()
        if self._engine_loop is not None:
            self._engine_loop.reset_runtime_state()
        logger.info('PyTorch engine entered sleep: level=%s, mode=%s, sleeping_tags=%s.',
                    level, mode, sorted(self._sleeping_tags))

    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        wakeup_tags = tags
        logger.info('PyTorch engine wakeup requested: tags=%s, sleeping_tags=%s.',
                    wakeup_tags, sorted(self._sleeping_tags))
        self.executor.wakeup(wakeup_tags)
        if wakeup_tags is None:
            self._sleeping_tags.clear()
        else:
            self._sleeping_tags.difference_update(wakeup_tags)
        # The engine would resume only when all sleep tags have been cleared.
        if not self._sleeping_tags:
            # enable ADD_MESSAGE and ADD_SESSION
            self._unblock_new_inputs()
            if self._engine_loop is not None:
                self._engine_loop.resume_from_sleep()
            logger.info('PyTorch engine wakeup complete; inference requests are enabled.')
        else:
            logger.info('PyTorch engine partial wakeup; blocked tags=%s.',
                        sorted(self._sleeping_tags))

    async def async_loop(self):
        engine_loop = None
        try:
            from lmdeploy.pytorch.engine.engine_loop import build_engine_loop
            self._loop_main = asyncio.current_task()
            event_loop = asyncio.get_event_loop()

            # create engine loop
            engine_loop = build_engine_loop(self)
            self._engine_loop = engine_loop
            self.migration_event = engine_loop.migration_event

            # start engine loop
            engine_loop.start(event_loop)
            await engine_loop.wait_tasks()
        except asyncio.CancelledError:
            logger.info('Engine main loop cancelled.')
            raise
        except BaseException:
            # since AsyncEngine will not wait for engine loop
            # we have to log it here.
            logger.exception('Engine main loop failed.')
            raise
        finally:
            logger.debug('Engine main loop finally cleanup.')
            original_error = sys.exc_info()[1]
            try:
                try:
                    needs_drain = self.scheduler.pd_coordinator.has_pending() or self.cache_config.use_mooncake_store
                    try:
                        if needs_drain:
                            self._block_new_inputs()
                            self._end_all_sessions(suspend=False)
                            if engine_loop is not None and self.scheduler.pd_coordinator.has_pending():
                                await engine_loop.drain_pd_transfers()
                            self.scheduler.pd_coordinator.require_drained()
                    finally:
                        if engine_loop is not None:
                            engine_loop.stop()
                    # Any speculative TP broadcast may outlive the last result.
                    # Drain all ranks before release tears down HCCL.
                    spec = getattr(self, 'specdecode_config', None)
                    drain_draft = (spec is not None and self.executor.device_type in ('ascend', 'npu')
                                   and self.executor.dist_config.attn_tp > 1)
                    if needs_drain or drain_draft:
                        await self.executor.drain_for_shutdown()
                    if needs_drain:
                        self.scheduler.finish_kv_transfers_after_worker_drain()
                except BaseException:
                    # A failed drain is not proof that scheduler leases can
                    # be released. Leave them intact while stopping workers.
                    try:
                        if self.scheduler.pd_coordinator.has_pending():
                            self.executor.terminate()
                        else:
                            self.executor.release()
                    except BaseException:
                        logger.exception('Executor release also failed after shutdown drain failed.')
                    raise
                else:
                    self._loop_finally()
            except BaseException:
                if original_error is None:
                    raise
                logger.exception('Cleanup failed; preserving the original engine loop error.')
            finally:
                self._engine_loop = None

    def close(self):
        if self.executor.device_type == 'cuda':
            # https://discuss.pytorch.org/t/how-to-delete-a-tensor-in-gpu-to-free-up-memory/48879/32
            # W/O this, repeatedly rebuilding and destroying engines within the same process
            # will cause more and more reserved CUDA memory.
            torch._C._cuda_clearCublasWorkspaces()
        if self._loop_main is not None:
            self._loop_main.cancel()
        else:
            self._loop_finally()

    def start(self):
        """Start engine loop tasks."""
        if self.req_manager.is_loop_alive():
            return True
        self.req_manager.create_loop_task()
        return True

    def stop(self):
        """Stop engine loop tasks."""
        if self._loop_main is not None:
            self._loop_main.cancel()

    async def wait_tasks(self):
        """Wait async tasks to finish."""
        if self._loop_main is None:
            logger.warning('No engine main loop to wait for.')
            return

        try:
            # await self._loop_main
            await self.req_manager.wait_tasks()
        except asyncio.CancelledError:
            logger.info('Engine main loop cancelled in wait_tasks.')
            raise

    def create_instance(self, cuda_stream_id=0):
        """Create a pytorch engine instance.

        Args:
            cuda_stream_id(int): identity of a cuda stream
        Returns:
            EngineInstance: an instance of pytorch engine
        """
        from .engine_instance import EngineInstance
        return EngineInstance(self)

    def start_loop(self):
        """Alias of start, API for AsyncEngine."""
        return self.start()

    def end_session(self, session_id: int):
        """End session."""
        session = self.scheduler.get_session(session_id)
        if session is not None:
            has_multimodal = self._has_multimodal_session(session)
            self.scheduler.end_session(session_id)
            self._maybe_trim_multimodal_session(has_multimodal)
            return True
        return False

    def get_engine_config(self):
        return self.engine_config

    def get_schedule_metrics(self):
        return self.scheduler.schedule_metrics

    @staticmethod
    def _health_check_tasks(tasks):
        done_tasks = []
        for task in list(tasks):
            if task.done():
                done_tasks.append(task.get_name())
        return len(done_tasks) == 0, done_tasks

    def get_local_health_status(self) -> dict:
        """Get a synchronous lightweight health snapshot.

        Scheduler metrics alone can still be readable after runtime failure, so this also checks Engine-owned loop tasks
        before returning metrics.
        """
        pd = self.scheduler.pd_coordinator.snapshot()
        if not self.req_manager.is_loop_alive():
            return dict(alive=False,
                        message='PyTorch engine request loop is not alive.',
                        schedule_metrics=None)

        if self._loop_main is not None:
            if self._loop_main.done():
                return dict(alive=False,
                            message='PyTorch engine main loop has stopped.',
                            schedule_metrics=None)

        if self._engine_loop is not None:
            started = self._engine_loop.forward_started_at
            # PD transfer deadlines do not bound Hybrid model execution.
            if (self.engine_config.role != EngineRole.Hybrid and started is not None
                    and time.monotonic() - started >= self.scheduler.pd_coordinator.transfer_timeout):
                return dict(alive=False, message='PyTorch model execution has stopped making progress.',
                            schedule_metrics=None, pd=pd)
            engine_loop_ok, done_tasks = self._health_check_tasks(self._engine_loop.tasks)
            if not engine_loop_ok:
                return dict(alive=False,
                            message=f'PyTorch engine loop task has stopped: {done_tasks}.',
                            schedule_metrics=None)

        return dict(alive=True,
                    message='PyTorch engine is healthy.',
                    schedule_metrics=self.get_schedule_metrics(), pd=pd,
                    sleeping_tags=sorted(self._sleeping_tags))

    async def get_health_status(self) -> dict:
        """Get backend health status."""
        return self.get_local_health_status()
