# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import importlib
import inspect
import itertools
import json
import logging
import os
import time
from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from functools import partial
from multiprocessing.reduction import ForkingPickler
from os import getenv
from typing import Any
from uuid import uuid4

import numpy as np
import pybase64
import torch
import torch.distributed as dist
from torch.profiler import record_function
from tqdm.auto import tqdm

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.graph_runner import prefill_preparation_scope
from lmdeploy.pytorch.config import BackendConfig, CacheConfig, MiscConfig, ModelConfig, SpecDecodeConfig
from lmdeploy.pytorch.consts import GDN_REPLAY_CURSOR_CACHE_NAME
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.distributed import DistContext, get_dist_manager
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
from lmdeploy.pytorch.engine.guided_process import GuidedDecodingManager
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs, _torch_topk
from lmdeploy.pytorch.kv_connector import KVConnectorOutput, KVConnectorRole, build_kv_connector
from lmdeploy.pytorch.memdecode import build_memdecode_agent
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, step_ctx_manager
from lmdeploy.pytorch.models.patch import BuildModelContext, add_adapters, build_patched_model, update_custom_module_map
from lmdeploy.pytorch.spec_decode import build_spec_agent
from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod
from lmdeploy.pytorch.strategies import build_strategy_factory
from lmdeploy.pytorch.strategies.base.model_agent import ExtraInputs, ExtraOutputs, StoppingCriteria
from lmdeploy.pytorch.utils import get_gpu_memory, monkey_patch_hf_modules_cache, wait_for_async_tasks
from lmdeploy.pytorch.weight_loader.model_weight_loader import (
    ModelWeightLoader,
    finalize_ct_weights,
    finalize_gptq_weights,
    load_model_weights,
    new_ct_normalize_state,
    new_gptq_normalize_state,
    normalize_ct_weights,
    normalize_gptq_weights,
    process_weights_after_loading,
)
from lmdeploy.serve.openai.protocol import (
    DestroyWeightsUpdateGroupRequest,
    InitWeightsUpdateGroupRequest,
    UpdateParamsRequest,
    UpdateWeightsFromDistributedRequest,
    UpdateWeightsFromIPCRequest,
)
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.utils import FlattenedTensorBucket, FlattenedTensorMetadata, get_logger, init_custom_process_group

from .dp_utils import DistGatherScalar, DPForwardMeta, GatheredDPForwardMeta
from .inputs_maker import build_inputs_maker
from .kv_connector import finish_kv_connector_step, start_kv_connector_save, start_kv_connector_step
from .profiler import AgentProfiler
from .scoring import compute_input_ce_loss

logger = get_logger('lmdeploy')

_H2D_TRANSFER_KEY = '_h2d_transfer'
_H2D_INPUT_KEYS = ('inputs', 'delta', 'cache_inputs', 'sampling_inputs', 'stopping_criteria', 'extra_inputs')
_MTP_CACHE_PREFIX = 'mtp.'


@dataclass
class _H2DTransfer:
    event: torch.cuda.Event
    refs: dict[str, Any]


@dataclass
class SleepWakeupState:
    to_sleep: asyncio.Event = field(default_factory=asyncio.Event)
    to_wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    is_sleeping: bool = False


@dataclass
class BatchedLogProbs:
    vals: torch.Tensor
    indices: torch.Tensor

    def to_cpu(self):
        """To cpu."""
        return BatchedLogProbs(vals=self.vals.cpu().detach(), indices=self.indices.cpu().detach())

    def to_numpy(self):
        """To numpy."""
        if self.vals.dtype == torch.bfloat16:
            np_vals = self.vals
        else:
            np_vals = self.vals.detach().numpy()
        return BatchedLogProbs(vals=np_vals, indices=self.indices.detach().numpy())

    def to_tensor(self):
        """To tensor."""
        if isinstance(self.vals, torch.Tensor):
            vals = self.vals
        else:
            vals = torch.from_numpy(self.vals)
        return BatchedLogProbs(vals=vals, indices=torch.from_numpy(self.indices))


@dataclass
class BatchedOutputs:
    """One worker step's model result and optional cache progress.

    ``next_token_ids`` and ``stopped`` are ``None`` for progress-only reports,
    including compact access completion from non-output TP ranks. The access
    identity is not consumable until get_output_async passes its CUDA event.
    """

    next_token_ids: torch.Tensor | None
    stopped: torch.Tensor | None
    stop_pos: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    model_metas: list[dict[str, Any]] = None
    logprobs: BatchedLogProbs | None = None
    new_token_timestamp: int = 0
    extra_outputs: ExtraOutputs | None = None
    all_routed_experts: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    kv_connector_output: KVConnectorOutput | None = None
    decode_checkpoint_mask: torch.Tensor | None = None
    ssm_state_access_id: int | None = None
    pd_state_ids: torch.Tensor | None = None
    dp_schedule_round: int | None = None

    @classmethod
    def connector_only(cls, output: KVConnectorOutput | None) -> 'BatchedOutputs':
        """Build a lightweight envelope for a no-model-forward step."""
        return cls(
            next_token_ids=None,
            stopped=None,
            kv_connector_output=output,
        )

    def to_cpu(self):
        """To cpu."""
        out = dict()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, torch.Tensor):
                v = v.cpu().detach()
            elif hasattr(v, 'to_cpu'):
                v = v.to_cpu()
            out[k] = v
        return BatchedOutputs(**out)

    def to_numpy(self):
        """To numpy."""
        out = dict()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, torch.Tensor) and v.dtype != torch.bfloat16:
                v = v.detach().numpy()
            elif hasattr(v, 'to_numpy'):
                v = v.to_numpy()
            out[k] = v
        return BatchedOutputs(**out)

    def to_tensor(self):
        """To tensor."""
        out = dict()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            elif hasattr(v, 'to_tensor'):
                v = v.to_tensor()
            out[k] = v
        return BatchedOutputs(**out)


def msg_with_rank(rank: int, msg: str):
    """Return message with rank."""
    return f'rank[{rank}] - {msg}'


def cache_swapping(cache_engine: CacheEngine, swap_in_map: dict, swap_out_map: dict):
    """Perform cache swapping."""
    issued_cache_op = False
    swap_in_map = swap_in_map or dict()
    swap_out_map = swap_out_map or dict()
    if len(swap_in_map) > 0:
        cache_engine.swap_in(swap_in_map)
        issued_cache_op = True
    if len(swap_out_map) > 0:
        cache_engine.swap_out(swap_out_map)
        issued_cache_op = True

    if issued_cache_op:
        cache_engine.swap_event.wait()


def _restore_cache_checkpoint(inputs: ModelInputs, cache_inputs: CacheCheckpointInputs | None,
                              cache_engine: CacheEngine, state_cache_engine: StateCacheEngine) -> None:
    """Restore one-forward KV and state checkpoints before model execution."""
    if cache_inputs is None or inputs.is_dummy:
        return

    if cache_inputs.kv_restore_plan is not None:
        cache_engine.copy_logical_blocks(cache_inputs.kv_restore_plan)
    if cache_inputs.state_restore_plan is not None:
        state_cache_engine.copy_slots(*cache_inputs.state_restore_plan, checkpoint_only=True)


def _save_cache_checkpoint(inputs: ModelInputs, cache_inputs: CacheCheckpointInputs | None,
                           cache_engine: CacheEngine, state_cache_engine: StateCacheEngine) -> None:
    """Save one-forward KV and state checkpoints after model execution."""
    if cache_inputs is None or inputs.is_dummy:
        return

    if cache_inputs.kv_save_plan is not None:
        cache_engine.copy_logical_blocks(cache_inputs.kv_save_plan)
    if cache_inputs.state_save_plan is not None:
        state_cache_engine.copy_slots(*cache_inputs.state_save_plan, checkpoint_only=True)


@torch.inference_mode()
def model_forward(
    model: torch.nn.Module,
    inputs: ModelInputs,
    model_config: ModelConfig,
    cache_engine: CacheEngine,
    state_cache_engine: StateCacheEngine,
    stream: torch.cuda.Stream = None,
    cache_inputs: CacheCheckpointInputs | None = None,
    *,
    decode_warmup_kwargs: dict | None = None,
):
    """Perform model forward."""
    compact = inputs.ssm_state_meta
    if compact is not None and inputs.is_decoding and compact.partial_bank:
        raise ValueError('Compact decode requires a fully admitted bank rebind after prefill.')
    plan = None if state_cache_engine is None else state_cache_engine.compact_plan
    uses_compact = plan is not None and bool(plan.unit_specs)
    if (compact is not None) != uses_compact:
        raise ValueError('Compact model inputs and state-cache allocation must select the same mode.')
    prefill = inputs.ssm_prefill_meta
    if (prefill is not None) != (compact is not None and not inputs.is_decoding):
        raise ValueError('A one-forward packed layout is required exactly for compact prefill.')
    if compact is not None and cache_inputs is not None and (
            cache_inputs.state_restore_plan is not None or cache_inputs.state_save_plan is not None):
        raise ValueError('Compact execution cannot use legacy state-copy plans.')
    stream = stream or torch.cuda.current_stream()
    with torch.cuda.stream(stream), step_ctx_manager(model.ctx_mgr):
        # forward
        ctx_mgr = model.ctx_mgr
        context = ctx_mgr.build_context(
            inputs=inputs,
            model_config=model_config,
            cache_config=cache_engine.cache_config,
            kv_caches=cache_engine.gpu_cache,
            state_caches=state_cache_engine.state_caches,
            kv_quant_policy=cache_engine.cache_config.quant_policy,
        )

        # Attach operator-owned block caches and configured state caches.
        context.block_caches = cache_engine.block_caches
        context.named_state_caches = state_cache_engine.named_state_caches
        replay_enabled = getattr(model_config, 'enable_replayssm', False)
        context.replayssm_force_flush = None
        if (replay_enabled and model_config.model_paradigm == 'ar' and context.is_decoding
                and cache_inputs is not None and cache_inputs.state_save_plan is not None):
            force_flush = cache_inputs.replayssm_force_flush
            if force_flush is None or force_flush.shape != inputs.state_offsets.shape:
                raise RuntimeError('Standard ReplaySSM decode checkpoint save requires one '
                                   'device force-flush flag per input row.')
            if force_flush.device != inputs.state_offsets.device:
                raise RuntimeError('ReplaySSM force-flush mask must be on the model input device.')
            context.replayssm_force_flush = force_flush

        if replay_enabled and context.ssm_state_meta is not None:
            if context.is_decoding and model_config.model_paradigm == 'ar':
                context.replayssm_force_flush = context.ssm_state_meta.output_state_ids[:, 0] > 0
            elif not context.is_decoding:
                from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm import reset_gdn_replayssm_cursor
                # Fresh/restore discards the previous slot occupant, but continuation must fold its accepted history.
                reset = (inputs.history_lengths == 0) | (context.ssm_state_meta.input_state_ids > 0)
                reset_gdn_replayssm_cursor(context.named_state_caches[GDN_REPLAY_CURSOR_CACHE_NAME],
                                           torch.where(reset, context.state_offsets, -1))

        with ctx_mgr.context(context):
            # Some backends synchronize while building context. Queue restore
            # afterward so that synchronization does not absorb copy latency;
            # forward-stream ordering still keeps every model consumer behind
            # the restore.
            _restore_cache_checkpoint(inputs, cache_inputs, cache_engine, state_cache_engine)
            model_metas = model.update_model_metas(
                past_key_values=cache_engine.gpu_cache,
                context=context,
            )
            input_dict = model.prepare_inputs_for_generation(
                past_key_values=cache_engine.gpu_cache,
                context=context,
            )
            if decode_warmup_kwargs:
                input_dict.update(decode_warmup_kwargs)
            output = model(**input_dict)
            if replay_enabled:
                from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm import (
                    advance_gdn_replayssm_standard_cursor,
                    reset_gdn_replayssm_cursor,
                )
                cursor = context.named_state_caches[GDN_REPLAY_CURSOR_CACHE_NAME]
                # All layers must consume the original cursor before it advances.
                if not context.is_decoding:
                    reset_gdn_replayssm_cursor(cursor, context.state_offsets)
                elif model_config.model_paradigm == 'ar':
                    advance_gdn_replayssm_standard_cursor(
                        cursor, context.state_offsets, model_config.replayssm_buffer_len,
                        force_flush=context.replayssm_force_flush)
            if not isinstance(output, dict):
                output = dict(hidden_states=output)
            routed_cache = cache_engine.routed_experts_cache
            if routed_cache is not None and not inputs.is_dummy:
                from lmdeploy.pytorch.kernels.cuda.routed_experts import scatter_routed_experts
                # Like KV, speculative rows remain private until acceptance.
                # Checkpoint copies and Store fences must follow this write.
                # Graph replay pads context lengths, but history and block
                # tables still describe only the real input sequences.
                scatter_routed_experts(output['all_routed_experts'], routed_cache,
                                      context.q_start_loc, inputs.seq_length, inputs.history_lengths,
                                      inputs.block_offsets, inputs.max_q_seqlen,
                                      cache_engine.cache_config.kernel_block_size)
            # InternVL-3.5-Flash will change the seqlen, model_metas during forward
            if getattr(context, 'is_model_meta_updated', False):
                model_metas = context.model_metas
            _save_cache_checkpoint(inputs, cache_inputs, cache_engine, state_cache_engine)
            output['model_metas'] = model_metas
            output['seq_length'] = context.q_seqlens[:len(inputs.seq_length)]
            # for draft model reuse
            output['position_ids'] = context.position_ids
            return output


def _try_to_cuda(val, non_blocking: bool = False):
    if val is None:
        return val
    elif isinstance(val, torch.Tensor):
        return val.cuda(non_blocking=non_blocking)
    elif hasattr(val, 'to_device'):
        return val.to_device('cuda', non_blocking=non_blocking)
    else:
        raise RuntimeError(f'Can not cast {type(val)} to cuda.')


def _record_forward_input_stream(forward_inputs: Mapping[str, Any], stream: torch.cuda.Stream) -> None:
    """Register the forward stream with each H2D payload owner."""
    for key in _H2D_INPUT_KEYS:
        value = forward_inputs.get(key)
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            if value.is_cuda:
                value.record_stream(stream)
            continue

        record_stream = getattr(value, 'record_stream', None)
        if not callable(record_stream):
            raise TypeError(f'H2D input {key!r} must be a tensor or implement record_stream().')
        record_stream(stream)


SwapMap = dict[int, int]


class BaseModelAgent:
    """Base model agent.

    load model on local gpu

    Args:
        model_path (str): The hugging face model path.
        model_config (ModelConfig): The config of the model.
        cache_config (CacheConfig): The config of the cache info.
        trust_remote_code (bool): Trust remote code
    """

    # ct staging across one update transaction (buckets until finished).
    # Class-level default so agents built through ``__new__`` (engine test
    # doubles) see ``None`` instead of missing the attribute.
    _ct_normalize_state: dict | None = None

    # gptq staging for the same transaction, paired with ct staging.
    _gptq_normalize_state: dict | None = None

    def __init__(
        self,
        model_path: str,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        backend_config: BackendConfig,
        misc_config: MiscConfig,
        dist_ctx: DistContext,
        device_ctx: DeviceContext,
        adapters: dict[str, str] = None,
        specdecode_config: SpecDecodeConfig = None,
        trust_remote_code: bool = False
    ):

        self.model_config = model_config
        self.cache_config = cache_config
        memdecode_config = misc_config.memdecode_config
        if memdecode_config is not None and specdecode_config is not None:
            raise ValueError('MemDecode and speculative decoding cannot be enabled together.')
        # use raw tokenizer
        if dist_ctx.dist_config.world_size > 1:
            monkey_patch_hf_modules_cache()
        self.tokenizer = Tokenizer(model_path, trust_remote_code=trust_remote_code).model.model

        # asyncio
        self._pre_in_que = None
        self._in_que = None
        self._out_que = None
        self._background_task = None
        self._preprocess_task = None
        self._postprocess_task = None
        self._pending_h2d_transfers = deque()
        self.tasks = set()

        # cuda stream
        self.stream = torch.cuda.Stream()
        self.out_stream = torch.cuda.Stream()
        self.cache_stream = torch.cuda.Stream()

        self.dist_ctx = dist_ctx
        self._dp_schedule_round = 0
        self.device_ctx = device_ctx

        device = 'cuda'
        self.backend_config = backend_config
        self.misc_config = misc_config
        self.dist_config = dist_ctx.dist_config
        rank = dist_ctx.rank

        self.model_path = model_path
        self.adapters = adapters
        self.device = device
        self.rank = rank

        tp = self.dist_config.tp
        world_size = self.dist_config.world_size
        self.tp = tp
        self.world_size = world_size
        self.need_output = rank % self.dist_config.attn_tp == 0

        self.patched_model = None
        self.cache_engine = None
        self.pd_runtime = None
        self.block_cache_plan = None
        self.compact_state_plan = None
        # Exact target/draft bytes used when cache capacity was calculated.
        self._cache_plan_block_nbytes: tuple[int, int]
        self.state_cache_engine = None
        self.kv_connector = None
        self.profiler: AgentProfiler = None
        try:
            self.guided_decoding_manager = GuidedDecodingManager(
                self.tokenizer, model_config.vocab_size, stop_token_ids=model_config.eos_token_id)
        except ValueError as e:
            logger.warning(f'Failed to create GuidedManager for tokenizer {type(self.tokenizer)}: {e}')
            self.guided_decoding_manager = None

        # update_params_ipc_buffer
        self._update_params_ipc_tensor: torch.Tensor | None = None
        self._update_params_ipc_event: torch.cuda.Event | None = None
        self._checkpoint_engine_zmq_ctx: Any = None
        # ct/gptq staging across one update transaction (buckets until
        # finished). States are keyed by the 'main'/'draft' destination tag:
        # each destination stages and flushes its own stream only.
        self._ct_normalize_state: dict[str, dict] | None = None
        self._gptq_normalize_state: dict[str, dict] | None = None

        # disaggregated weight-update process groups, keyed by group_name
        self._model_update_group: dict[str, dist.ProcessGroup] = {}

        # microbatch
        self.enable_microbatch = self.dist_config.enable_microbatch
        self.enable_microbatch_prefill_batchsize_threshold = \
            int(getenv('ENABLE_MICROBATCH_PREFILL_BATCHSIZE_THRESHOLD', 2))
        self.enable_microbatch_prefill_token_threshold = \
            int(getenv('ENABLE_MICROBATCH_PREFILL_TOKEN_THRESHOLD', 2))
        self.enable_microbatch_decode_batchsize_threshold = \
            int(getenv('ENABLE_MICROBATCH_DECODE_BATCHSIZE_THRESHOLD', 2))

        # strategy
        self.strategy_factory = build_strategy_factory(model_config, misc_config, specdecode_config=specdecode_config)
        self.inputs_strategy = self.strategy_factory.build_model_inputs_strategy()
        self.agent_strategy = self.strategy_factory.build_model_agent_strategy()
        self.sampling_strategy = self.strategy_factory.build_sampling_strategy()

        # spec decoding
        self.spec_agent = build_spec_agent(specdecode_config,
                                           backend_config,
                                           dist_ctx,
                                           self.inputs_strategy,
                                           self.agent_strategy,
                                           misc_config=misc_config,
                                           device=device,
                                           guided_decoding_manager=self.guided_decoding_manager)
        self.memdecode_agent = build_memdecode_agent(
            memdecode_config,
            backend_config,
            dist_ctx,
            device=device,
            base_model_config=model_config,
        )
        # sleep wakeup state
        self.state: SleepWakeupState = SleepWakeupState(is_sleeping=misc_config.empty_init)

        self._init_runtime_state()

        # make dummy meta
        self.make_dummy_meta = self.inputs_strategy.create_make_dummy_meta(model_config)

    def _init_runtime_state(self):
        """Initialize request-local decode and chunk state."""
        self.step_inputs = self.strategy_factory.build_step_inputs()
        self.ssm_state_cursor = None
        self._prev_chunk_output: dict = None
        # Last logit row of the previous chunk, used to score cross-chunk prompt tokens.
        self._prev_chunk_last_logit: torch.Tensor | None = None

    def reset_runtime_state(self):
        """Discard request-local decode and chunk state after sleep cancels
        sessions."""
        self.step_inputs = self.strategy_factory.build_step_inputs()
        self.ssm_state_cursor = None
        self._prev_chunk_output = None
        self._prev_chunk_last_logit = None
        self.spec_agent.reset_runtime_state()

    @contextmanager
    def all_context(self):
        device_mgr = get_device_manager()
        dist_mgr = get_dist_manager()
        with device_mgr.context(self.device_ctx), dist_mgr.context(self.dist_ctx), torch.inference_mode():
            yield

    def set_cache_config(self, cache_config: CacheConfig, spec_cache_config: CacheConfig = None):
        """Set all cache config."""
        old_transfer = self.cache_config.kv_transfer_config
        new_transfer = cache_config.kv_transfer_config
        if (old_transfer is not None and new_transfer is not None
                and old_transfer.kv_connector == new_transfer.kv_connector == 'MooncakeStoreConnector'):
            old_extra = old_transfer.kv_connector_extra_config
            new_extra = new_transfer.kv_connector_extra_config
            if (old_extra.get('rl_weight_versioning', False) and new_extra.get('rl_weight_versioning', False)
                    and old_extra.get('weight_version') is not None
                    and all(old_extra.get(key) == new_extra.get(key) for key in ('cache_prefix', 'model_name'))
                    and bool(old_extra.get('rl_share_across_engines', False))
                    == bool(new_extra.get('rl_share_across_engines', False))):
                # Driver layout refreshes must not roll back the worker's committed epoch.
                new_extra['weight_version'] = old_extra['weight_version']
        self.cache_config = cache_config
        self.spec_agent.set_cache_config(spec_cache_config)
        if self.memdecode_agent is not None:
            self.memdecode_agent.set_cache_config(cache_config)

    def set_model_config(self, model_config: ModelConfig, spec_model_config: ModelConfig | None = None):
        """Set model config."""
        self.model_config = model_config
        self.spec_agent.set_model_config(spec_model_config)
        self.make_dummy_meta = self.inputs_strategy.create_make_dummy_meta(model_config)

    def get_free_mem(self):
        """Gather available memory."""
        with self.all_context():
            torch.cuda.empty_cache()
            gpu_mem_physical_free, _ = get_gpu_memory()
            return gpu_mem_physical_free

    def _make_prefill_warmup_inputs(
        self, batch_size: int, max_q_seqlen: int = 1,
    ) -> ModelInputs:
        """Prepare uniform dummy inputs and their one-forward prefill
        layout."""
        inputs = self.inputs_strategy.make_dummy(batch_size, is_decoding=False, device='cuda',
                                                 vocab_size=self.model_config.vocab_size,
                                                 max_q_seqlen=max_q_seqlen, meta=self.make_dummy_meta)
        return inputs

    def _warmup_prefill(self) -> None:
        """Warm the prefill shapes requested by the active graph runner."""
        token_sizes = sorted(self.patched_model.get_prefill_warmup_token_sizes(), reverse=True)
        if token_sizes:
            with prefill_preparation_scope():
                for num_tokens in tqdm(token_sizes, desc='Warming up prefill', disable=self.rank != 0):
                    inputs = self._make_prefill_warmup_inputs(1, num_tokens)
                    if self.dist_config.dp > 1 and self.backend_config.moe_backend == 'deepgemm_mega_moe':
                        inputs.build_dp_meta([inputs.input_ids.numel()] * self.dist_config.world_size)
                    start = time.perf_counter()
                    logger.debug('Warmup prefill num_tokens=%d start.', num_tokens)
                    self._forward_impl(inputs)
                    torch.cuda.synchronize()
                    logger.debug('Warmup prefill num_tokens=%d done in %.2f seconds.', num_tokens,
                                 time.perf_counter() - start)
        else:
            batch_size = self.cache_config.max_batches
            if self.dist_config.dp > 1 and self.backend_config.moe_backend == 'deepgemm_mega_moe':
                batch_size = min(batch_size, self.cache_config.max_prefill_token_num)
            inputs = self._make_prefill_warmup_inputs(batch_size)
            if self.dist_config.dp > 1:
                num_tokens = inputs.input_ids.numel()
                inputs.build_dp_meta([num_tokens] * self.dist_config.world_size)
                inputs.dp_meta.dp_is_decoding = False
            logger.debug('Warmup prefill start.')
            self._forward_impl(inputs)
            torch.cuda.synchronize()
            logger.debug('Warmup prefill done.')

    def warmup(self):
        """warmup."""
        from lmdeploy.pytorch.envs import skip_warmup
        if skip_warmup:
            if self.rank == 0:
                logger.warning('Engine warmup is skipped. Set LMDEPLOY_SKIP_WARMUP=0 to enable warmup.')
            return
        warmup_start = time.perf_counter()
        if self.rank == 0:
            logger.info('Starting engine warmup. This may take a while...')

        with self.all_context(), torch.cuda.stream(self.stream):
            max_batches = self.cache_config.max_batches
            world_size = self.dist_config.world_size
            dp = self.dist_config.dp

            if dp > 1:
                # make sure warmup started together
                group = self.dist_ctx.cpu_group
                dist.barrier(group=group)

            self._tune_tm_kernels()
            self._warmup_prefill()

            # warmup decoding(with cuda graph)
            capture_batch_sizes = self.patched_model.get_capture_batch_sizes()
            capture_batch_sizes = sorted(capture_batch_sizes, reverse=True)
            if self.cache_config.role == EngineRole.Prefill:
                # do not warmup decoding for prefill engine
                capture_batch_sizes = []
            for num_tokens in tqdm(capture_batch_sizes, desc='Warming up decoding', disable=self.rank != 0):
                inputs = self.inputs_strategy.make_dummy(num_tokens,
                                                         is_decoding=True,
                                                         device='cuda',
                                                         vocab_size=self.model_config.vocab_size,
                                                         meta=self.make_dummy_meta)
                if dp > 1:
                    num_tokens = inputs.input_ids.numel()
                    inputs.build_dp_meta([num_tokens] * world_size)
                    inputs.dp_meta.dp_is_decoding = True
                logger.debug(f'Warmup decoding num_tokens={num_tokens} start.')
                for overrides in self.patched_model.get_decode_warmup_variants():
                    self._forward_impl(inputs, decode_warmup_kwargs=overrides)
                torch.cuda.synchronize()
                logger.debug(f'Warmup decoding num_tokens={num_tokens} done.')

            # warmup draft model
            self.spec_agent.warmup(max_batches, self.model_config)
        elapsed_seconds = time.perf_counter() - warmup_start
        if self.rank == 0:
            logger.info(f'Engine warmup completed in {elapsed_seconds:.2f} seconds.')

    def _slice_outs(self, inputs: torch.Tensor, seq_length: torch.LongTensor):
        """Slice outputs."""
        return self.agent_strategy.slice_outputs(inputs, seq_length)

    def _postprocess_forward_output(self, output: dict, inputs: ModelInputs):
        """Post process forward output."""
        hidden_states = output['hidden_states']
        seq_length = output.get('seq_length', inputs.seq_length)
        hidden_states = self._slice_outs(hidden_states[0], seq_length)[None]
        output['hidden_states'] = hidden_states
        return output

    def _get_input_logits(self, hidden_states: torch.Tensor, inputs: ModelInputs):
        """Project the selected scoring rows with at most one lm-head call."""
        if not self._is_prefill_input_logprobs(inputs):
            return None
        logits_indices = inputs.logits_indices
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        selected_hidden = flat_hidden.index_select(0, logits_indices)
        return self.get_logits(selected_hidden[None])[0]

    @staticmethod
    def _is_prefill_input_logprobs(inputs: ModelInputs | None) -> bool:
        """Whether this prefill step uses the V2 scoring-only input-logprob
        path."""
        return (inputs is not None and not inputs.is_dummy and not inputs.is_decoding
                and inputs.logits_indices is not None and inputs.seq_logit_length is not None)

    async def _async_model_forward(
        self,
        inputs: ModelInputs,
        return_logits: bool,
        cache_inputs: CacheCheckpointInputs | None = None,
    ):
        """Model forward."""
        memdecode_agent = getattr(self, 'memdecode_agent', None)
        if memdecode_agent is not None and return_logits:
            raise RuntimeError('MemDecode does not support returned prompt logits yet.')

        ret = await self.async_forward(inputs, cache_inputs=cache_inputs)
        if self._is_prefill_input_logprobs(inputs):
            # This is the only lm-head projection for scoring: return before
            # the ordinary all/sampling-logits projection below.
            ret['logits'] = self._get_input_logits(ret['hidden_states'][0], inputs)
            return ret

        if not return_logits:
            ret = self._postprocess_forward_output(ret, inputs)

        if memdecode_agent is not None:
            base_hidden_states = ret['hidden_states']
            base_logits = self.get_logits(base_hidden_states)

            return await memdecode_agent.fuse_with_base(
                inputs=inputs,
                base_output=ret,
                base_logits=base_logits,
                postprocess_output=self._postprocess_forward_output,
            )

        hidden_states, ret = self.spec_agent.update_main_model_outputs(ret, inputs)

        logits = self.get_logits(hidden_states)
        ret['logits'] = logits
        return ret

    def _get_outputs_with_logprobs(
        self,
        input_logits: torch.Tensor | None,
        inputs: ModelInputs,
        num_logprobs: int,
        model_metas: list[dict[str, Any]] | None,
        logprob_extra_token_ids: torch.Tensor | None = None,
    ):
        """Build the scoring-only output without generation modifiers."""
        input_logprobs = None
        if input_logits is not None:
            source_indices = inputs.logits_indices
            input_ids = inputs.input_ids.flatten()
            if inputs.is_chunk:
                prev_chunk_last_logit = None if inputs.is_first_chunk else self._prev_chunk_last_logit
                if source_indices.numel() > 0 and not inputs.is_last_chunk:
                    self._prev_chunk_last_logit = input_logits[-1:].clone()
                    input_logits = input_logits[:-1]
                    source_indices = source_indices[:-1]
                else:
                    self._prev_chunk_last_logit = None
            else:
                prev_chunk_last_logit = None

            targets = input_ids.index_select(0, source_indices + 1)
            if prev_chunk_last_logit is not None:
                input_logits = torch.cat([prev_chunk_last_logit, input_logits], dim=0)
                targets = torch.cat([input_ids[:1], targets])
            if self.misc_config.logprobs_mode == 'raw_logprobs':
                input_logits = input_logits.log_softmax(dim=-1)
            target_indices = targets[:, None]
            vals = input_logits.gather(-1, target_indices)
            if num_logprobs > 0:
                topk_vals, topk_indices = _torch_topk(input_logits, num_logprobs, dim=-1)
                vals = torch.cat([vals, topk_vals], dim=-1)
                target_indices = torch.cat([target_indices, topk_indices], dim=-1)
            if logprob_extra_token_ids is not None:
                cand_indices = logprob_extra_token_ids.to(input_logits.device)[None].expand(input_logits.size(0), -1)
                vals = torch.cat([vals, input_logits.gather(-1, cand_indices)], dim=-1)
                target_indices = torch.cat([target_indices, cand_indices], dim=-1)
            input_logprobs = BatchedLogProbs(vals=vals, indices=target_indices.to(torch.int32))

        batch_size = inputs.seq_length.numel()
        device = inputs.input_ids.device
        return BatchedOutputs(
            next_token_ids=torch.zeros(batch_size,
                                       dtype=inputs.input_ids.dtype,
                                       device=device),
            stopped=torch.ones(batch_size, dtype=torch.bool, device=device),
            stop_pos=torch.full((batch_size,),
                                -1,
                                dtype=torch.long,
                                device=device),
            model_metas=model_metas,
            logprobs=input_logprobs,
        )

    async def async_sampling_logits(self, logits: torch.Tensor, inputs: ModelInputs,
                                    extra_inputs: ExtraInputs, sampling_inputs: SamplingInputs):
        """Sampling logits."""
        if self.spec_agent.is_enabled():
            target_logits = getattr(extra_inputs, 'target_logits', None)
            if target_logits is not None and target_logits.device.type == 'npu':
                extra_inputs.target_logits = target_logits.to(torch.float32)
            extra_inputs = await self.spec_agent.async_sampling_logits(inputs, extra_inputs, sampling_inputs)
            return extra_inputs.next_token_ids, extra_inputs.logprobs, extra_inputs.output_token_ids, extra_inputs
        # record function does not support async function
        # so we can not decorate it on async_sampling_logits
        with record_function('sampling_logits'):
            if logits.device.type == 'npu':
                logits = logits.to(torch.float32)
            logits_processor = FusedLogitsProcessor(
                sampling_inputs,
                logprobs_mode=self.misc_config.logprobs_mode,
                guided_decoding_manager=self.guided_decoding_manager,
            )
            emits_token = not inputs.is_chunk or inputs.is_last_chunk
            logits, raw_logprobs = await logits_processor(logits, apply_custom_processors=emits_token)
            next_token_ids = logits_processor.sampling(logits)
            # A non-final prefill chunk generates nothing: committing its sampled
            # token would advance the guided-decoding grammar and constrain the
            # real last chunk. Compact-state paths never sample a mid chunk.
            if emits_token:
                await logits_processor.accept_guided_tokens(next_token_ids)
            logprobs = logits_processor.compute_logprobs(raw_logprobs, next_token_ids)
            if logprobs is not None:
                logprobs = BatchedLogProbs(
                    vals=logprobs[0],
                    indices=logprobs[1],
                )
        # post sampling
        next_token_ids, extra_inputs = self.agent_strategy.post_sampling(inputs, logits, next_token_ids,
                                                                             extra_inputs)
        return next_token_ids, logprobs, next_token_ids, extra_inputs

    def _push_output(self, output: BatchedOutputs):
        """Push output."""
        if _envs.dp_prefill_period > 1 and self.dist_config.dp > 1:
            # Last nonempty collective, including when this reply only
            # reports connector progress. All-dummy polls leave it unchanged.
            output.dp_schedule_round = self._dp_schedule_round
        event = torch.cuda.Event()
        event.record()
        self._out_que.put_nowait((output, event))

    @contextmanager
    def _broadcast_next_token(self, next_token_ids: torch.Tensor, extra_inputs: ExtraInputs, enable: bool = True):
        if not enable:
            yield
            return

        dist_ctx = self.dist_ctx
        with self.agent_strategy.broadcast_next_token(next_token_ids, extra_inputs, dist_ctx) as handle:
            yield handle

    @record_function('prepare_dp')
    async def _prepare_dp_v1(self, inputs: ModelInputs):
        """Prepare dp.

        If all inputs are dummy inputs, skip forward. If any of the inputs is prefill, then do prefill. Set padding
        batch size for decoding.
        """
        world_size = self.dist_config.world_size
        is_decoding = inputs.is_decoding
        num_tokens = inputs.input_ids.numel()
        is_dummy = inputs.is_dummy
        is_spec_enabled = self.spec_agent.is_enabled()
        is_microbatch_enabled = self.enable_microbatch

        # gather dp forward metadata
        batch_size = inputs.seq_length.numel()
        is_sleeping = self.state.is_sleeping
        is_block_spec_enabled = self.spec_agent.get_proposal_method() == ProposalMethod.DIFFUSION
        draft_num_tokens = num_tokens if is_spec_enabled else None

        dp_forward_meta = DPForwardMeta(is_decoding=is_decoding,
                                        is_dummy=is_dummy,
                                        num_tokens=num_tokens,
                                        is_sleeping=is_sleeping,
                                        batch_size=batch_size,
                                        max_kv_seqlen=inputs.max_kv_seqlen,
                                        draft_num_tokens=draft_num_tokens,
                                        block_query_ready=(not is_dummy
                                                           and not self._is_prefill_input_logprobs(inputs)
                                                           and (not inputs.is_chunk or inputs.is_last_chunk)))
        # check enable_microbatch
        if is_microbatch_enabled:
            tokens_num = inputs.input_ids.numel()
            if is_decoding:
                enable_microbatch = batch_size >= \
                    self.enable_microbatch_decode_batchsize_threshold
            else:
                enable_microbatch = batch_size >= \
                    self.enable_microbatch_prefill_batchsize_threshold and \
                    tokens_num >= self.enable_microbatch_prefill_token_threshold
            dp_forward_meta.enable_microbatch = enable_microbatch
        group = self.dist_ctx.cpu_group
        device = 'cpu'
        gathered_meta = DistGatherScalar(
            dp_forward_meta.values(
                is_spec_enabled=is_spec_enabled,
                is_microbatch_enabled=is_microbatch_enabled,
                is_block_spec_enabled=is_block_spec_enabled,
            ),
            world_size,
            device=device,
            group=group,
        )
        gathered_meta = GatheredDPForwardMeta.from_values(
            (await gathered_meta.async_wait()).cpu(),
            is_spec_enabled=is_spec_enabled,
            is_microbatch_enabled=is_microbatch_enabled,
            is_block_spec_enabled=is_block_spec_enabled,
        )

        # check is_decoding
        # if any one of the rank is prefill, then all ranks are prefill
        global_is_decoding = gathered_meta.global_is_decoding

        # check if all inputs are dummy inputs
        is_all_dummy = gathered_meta.is_all_dummy
        is_all_sleeping = gathered_meta.is_all_sleeping
        all_batch_sizes = gathered_meta.all_batch_sizes
        if is_all_dummy:
            return None, is_all_sleeping

        # pad batch size for decoding
        all_num_tokens = gathered_meta.all_num_tokens
        trace_admission = self.rank == 0 and logger.isEnabledFor(logging.DEBUG)
        if _envs.dp_prefill_period > 1 or trace_admission:
            # Alignment counts the same collective on every rank, including
            # locally dummy ranks. Rank zero can also trace a baseline run.
            self._dp_schedule_round += 1
            if trace_admission and not global_is_decoding:
                prefill = (~gathered_meta.is_dummy.bool() & ~gathered_meta.is_decoding.bool()).tolist()
                logger.debug('DP admission round=%d time=%.6f prefill_ranks=%d tokens=%s',
                             self._dp_schedule_round, time.time(), sum(prefill), all_num_tokens)
        if global_is_decoding:
            padding_batch_size = max(all_num_tokens)
            padding_batch_size = self.spec_agent.get_padding_batch_size(padding_batch_size)
            meta = self.patched_model.get_meta()
            meta.padding_batch_size = padding_batch_size
            logger.debug(f'padding_batch_size={padding_batch_size}')

        # update if enable_microbatch
        if is_microbatch_enabled:
            inputs.enable_microbatch = gathered_meta.global_enable_microbatch

        # update dp meta
        inputs.build_dp_meta(all_num_tokens)
        inputs.dp_meta.dp_batches = all_batch_sizes
        inputs.dp_meta.dp_is_decoding = global_is_decoding
        inputs.dp_meta.max_kv_seqlen = int(gathered_meta.max_kv_seqlen.max())
        if is_spec_enabled:
            inputs.dp_meta.dp_draft_num_tokens = gathered_meta.all_draft_num_tokens
        if is_block_spec_enabled:
            from lmdeploy.pytorch.spec_decode.block_parallel import BlockDraftStepPlan
            inputs.dp_meta.block_plan = BlockDraftStepPlan(
                tuple(all_batch_sizes),
                tuple(gathered_meta.block_query_ready.tolist()), global_is_decoding)
        inputs = self.patched_model.update_inputs(inputs)
        return inputs, is_all_sleeping

    def _get_inputs_from_delta(
        self,
        delta: ModelInputsDelta,
        sampling_inputs: SamplingInputs,
    ):
        """Get inputs from delta."""
        self.step_inputs.apply_delta(delta)
        inputs = self.step_inputs.model_inputs
        extra_inputs = self.step_inputs.extra_inputs
        stopping_criteria = self.step_inputs.stopping_criteria
        sampling_inputs.update_delta(self.step_inputs.sampling_delta)
        return inputs, extra_inputs, stopping_criteria, sampling_inputs

    def _prepare_inputs_prefill(
        self,
        inputs: ModelInputs,
        delta: ModelInputsDelta,
    ):
        """Prepare prefill inputs."""

        if delta is not None:
            # update decoding inputs with delta
            # for second round chat
            self.step_inputs.reindex(delta)

        if inputs.is_first_chunk:
            self._prev_chunk_output = None

        cursor = self.ssm_state_cursor
        if inputs.ssm_source_state_ids is not None and (cursor is None or inputs.ssm_state_meta is None):
            raise ValueError('Explicit compact source binding requires the worker current-state cursor.')
        if inputs.ssm_state_meta is not None and cursor is None:
            raise ValueError('Compact serving requires the worker current-state cursor.')
        if cursor is not None and inputs.ssm_state_meta is not None:
            state = cursor.bind(inputs.ssm_state_meta, inputs.state_offsets, inputs.history_lengths,
                                inputs.ssm_source_state_ids, prefill=inputs.ssm_prefill_meta)
            inputs = inputs.clone(ssm_state_meta=state, ssm_source_state_ids=None)

        if (inputs.is_chunk and not inputs.is_first_chunk and inputs.ssm_state_meta is not None
                and self._prev_chunk_output is None):
            raise ValueError('Compact continuation requires the preceding chunk output.')

        # check long context
        if inputs.is_chunk and self._prev_chunk_output is not None:
            # update model metas
            model_metas = self._prev_chunk_output.get('model_metas')
            inputs.model_metas = model_metas

            if inputs.is_last_chunk:
                # remove _prev_chunk_output
                self._prev_chunk_output = None

        return inputs

    async def _step_postprocess_with_output(self,
                                            last_logits: torch.Tensor,
                                            logits: torch.Tensor,
                                            inputs: ModelInputs,
                                            sampling_inputs: SamplingInputs,
                                            stopping_criteria: StoppingCriteria,
                                            model_metas: Any,
                                            need_broadcast_next: bool,
                                            return_logits: bool = False,
                                            return_ce_loss: bool = False,
                                            seq_length: torch.Tensor = None,
                                            all_routed_experts: Any = None,
                                            extra_inputs: ExtraInputs = None):
        """Step postprocess with output."""
        rank = self.rank
        logger.debug(f'<ForwardTask> rank[{rank}]: Sampling.')
        # Compute prompt CE before sampling, which may update last_logits in place.
        ce_loss = None
        if return_ce_loss and logits is not None and not inputs.is_dummy and not inputs.is_decoding:
            prev_last_logit = self._prev_chunk_last_logit if (inputs.is_chunk and not inputs.is_first_chunk) else None
            ce_loss = compute_input_ce_loss(logits, inputs.input_ids, seq_length, prev_last_logit=prev_last_logit)
            if inputs.is_chunk:
                self._prev_chunk_last_logit = None if inputs.is_last_chunk else logits[-1:].clone()

        (next_token_ids, logprobs, output_token_ids, extra_inputs) = await self.async_sampling_logits(
            last_logits, inputs, extra_inputs, sampling_inputs)
        with self._broadcast_next_token(next_token_ids, extra_inputs, enable=need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        extra_inputs = await self.spec_agent.async_model_forward(inputs, extra_inputs, sampling_inputs)

        if inputs.is_dummy:
            return inputs, extra_inputs, stopping_criteria, None, next_token_ids, None

        # post broadcast for spec agent
        with self.spec_agent.post_broadcast(extra_inputs, self.dist_ctx, need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        self._commit_mtp_replayssm(inputs, extra_inputs)

        if self.spec_agent.is_enabled():
            logits = None

        # stopping criteria
        stopped, stop_pos, stopping_criteria = stopping_criteria.step(
            next_token_ids,
            sampling_inputs.stop_words,
            inputs=inputs,
            extra_inputs=extra_inputs,
        )

        # send output
        logger.debug(f'<ForwardTask> rank[{rank}]: Output')
        extra_outputs = self.agent_strategy.make_extra_outputs(extra_inputs)

        # Delay enqueueing until _async_step has attached this rank's connector
        # progress. Distributed executors aggregate that field across TP ranks.
        batched_output = BatchedOutputs(next_token_ids=output_token_ids,
                                        logits=logits if return_logits else None,
                                        stopped=stopped,
                                        stop_pos=stop_pos,
                                        model_metas=model_metas,
                                        logprobs=logprobs,
                                        all_routed_experts=all_routed_experts,
                                        extra_outputs=extra_outputs,
                                        ce_loss=ce_loss)

        return inputs, extra_inputs, stopping_criteria, extra_outputs, next_token_ids, batched_output

    async def _step_postprocess_without_output(
        self,
        inputs: ModelInputs,
        last_logits: torch.Tensor,
        extra_inputs: ExtraInputs,
        sampling_inputs: SamplingInputs,
        need_broadcast_next: bool,
    ):
        rank = self.rank
        # Avoid adding the ADInplaceOrView dispatch key to `next_token_ids`,
        # as it can trigger recompilation on different ranks when using torch.compile.
        next_token_ids, extra_inputs = self.agent_strategy.make_dummy_next_token(inputs, last_logits, extra_inputs)

        # broadcast next token for TP > 1
        with self._broadcast_next_token(next_token_ids, extra_inputs, enable=need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        extra_inputs = await self.spec_agent.async_model_forward(inputs, extra_inputs, sampling_inputs)

        if inputs.is_dummy:
            return inputs, next_token_ids, extra_inputs,  None

        # post broadcast for spec agent
        with self.spec_agent.post_broadcast(extra_inputs, self.dist_ctx, need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        self._commit_mtp_replayssm(inputs, extra_inputs)

        if self.spec_agent.is_enabled():
            next_token_ids = extra_inputs.next_token_ids

        extra_outputs = self.agent_strategy.make_extra_outputs(extra_inputs)

        return inputs, next_token_ids, extra_inputs, extra_outputs

    def _commit_mtp_replayssm(self, inputs: ModelInputs, extra_inputs: ExtraInputs) -> None:
        """Commit accepted target-input prefixes after rejection broadcast."""
        if (not self.model_config.enable_replayssm or self.spec_agent.num_spec_tokens == 0
                or not inputs.is_decoding or inputs.is_dummy):
            return
        rejected = getattr(extra_inputs, 'num_rejected_tokens', None)
        if rejected is None:
            raise RuntimeError('MTP ReplaySSM requires broadcast rejection counts before commit.')
        from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm_spec import commit_gdn_replayssm_spec_cursor
        commit_gdn_replayssm_spec_cursor(
            self.state_cache_engine.named_state_caches[GDN_REPLAY_CURSOR_CACHE_NAME], inputs.state_offsets,
            inputs.seq_length, rejected, self.model_config.replayssm_buffer_len,
            self.spec_agent.num_spec_tokens + 1)


    def _save_decode_checkpoints(self, cache_inputs: CacheCheckpointInputs, inputs: ModelInputs,
                                 output: BatchedOutputs | None) -> None:
        """Freeze states on the forward stream using one TP-consistent
        acceptance mask."""
        plan = cache_inputs.decode_save_plan
        if self.need_output:
            cache_backend = get_backend().get_cache_backend()
            mask = cache_backend.get_decode_save_mask(
                plan, inputs.history_lengths, inputs.seq_length, output.next_token_ids, output.stop_pos,
                is_decoding=inputs.is_decoding, lookahead=self.cache_config.prefix_cache_token_lookahead)
        else:
            mask = torch.empty(plan.size(1), dtype=torch.bool, device=plan.device)
        dist_ctx = get_dist_manager().current_context()
        if dist_ctx.dist_config.attn_tp > 1:
            group = dist_ctx.attn_tp_group.gpu_group
            # Stopping criteria are leader-owned. Broadcast their final decision
            # on the GPU so every rank saves exactly the same accepted prefix.
            dist.broadcast(mask, src=dist.get_global_rank(group, 0), group=group)
        if inputs.ssm_state_meta is not None:
            outputs = inputs.ssm_state_meta.output_state_ids
            rows = plan[0]
            offsets = (plan[1] - inputs.history_lengths[rows] - 1).clamp(0, outputs.shape[1] - 1)
            plan[2].copy_(outputs[rows, offsets])
        self.state_cache_engine.copy_decode_slots(plan, mask)
        if output is not None:
            output.decode_checkpoint_mask = mask

    async def _async_step(
        self,
        inputs: ModelInputs,
        delta: ModelInputsDelta = None,
        swap_in_map: dict = None,
        swap_out_map: dict = None,
        sampling_inputs: SamplingInputs = None,
        stopping_criteria: StoppingCriteria = None,
        return_logits: bool = False,
        return_routed_experts: bool = False,
        return_ce_loss: bool = False,
        extra_inputs: ExtraInputs = None,
        cache_inputs: CacheCheckpointInputs | None = None,
        kv_connector_metadata=None,
    ):
        """Asyc forward task."""

        dist_ctx = get_dist_manager().current_context()
        dist_config = dist_ctx.dist_config
        rank = self.rank
        tp = dist_config.attn_tp
        need_broadcast_next = (tp > 1)
        dp = dist_config.dp
        need_update_inputs = False
        ssm_state_access_id = cache_inputs.ssm_state_access_id if cache_inputs is not None else None
        if ssm_state_access_id is not None and inputs is None and delta is None:
            raise ValueError('Compact access completion requires model work, not a connector-only step.')
        # Connector metadata can describe either work for this forward or a
        # polling-only step. Its presence also tells distributed executors to
        # collect connector progress from every TP worker.
        connector_step = start_kv_connector_step(
            self.kv_connector,
            kv_connector_metadata,
        )
        if inputs is None and delta is None:
            assert dp == 1, 'DP connector-only steps must carry dummy model inputs.'
            # Loads and saves finish asynchronously, so progress must still be
            # returned when the scheduler has no model work to dispatch.
            start_kv_connector_save(self.kv_connector, connector_step)
            connector_output = finish_kv_connector_step(self.kv_connector, connector_step)
            if connector_output is not None:
                self._push_output(BatchedOutputs.connector_only(connector_output))
            return

        if inputs is None:
            # decoding step, update prev_inputs with delta
            need_update_inputs = True
            assert delta is not None
            (
                inputs,
                extra_inputs,
                stopping_criteria,
                sampling_inputs,
            ) = self._get_inputs_from_delta(
                delta,
                sampling_inputs,
            )
        elif not inputs.is_dummy:
            # prefill step
            inputs = self._prepare_inputs_prefill(
                inputs,
                delta,
            )
        if ssm_state_access_id is not None:
            if inputs.is_dummy or inputs.ssm_state_meta is None:
                raise ValueError('Compact access identity requires real compact model inputs.')
        elif not inputs.is_dummy and inputs.ssm_state_meta is not None:
            raise ValueError('Compact model work requires an owner access identity on every dispatch.')

        if dp > 1:
            # update inputs for dp
            inputs, is_all_sleeping = await self._prepare_dp_v1(inputs)
            # skip dummy forward.
            if inputs is None:
                start_kv_connector_save(self.kv_connector, connector_step)
                connector_output = finish_kv_connector_step(self.kv_connector, connector_step)
                if connector_output is not None:
                    self._push_output(BatchedOutputs.connector_only(connector_output))
                if is_all_sleeping:
                    self.state.to_sleep.set()
                    await self.state.to_wakeup.wait()
                    self.state.to_wakeup.clear()
                    # sync after wakeup
                    dist.barrier()
                logger.debug(f'<ForwardTask> rank[{rank}]: all inputs are dummy, skip forward.')
                await asyncio.sleep(0.01)
                return

        # swap caches
        cache_swapping(self.cache_engine, swap_in_map=swap_in_map, swap_out_map=swap_out_map)
        if self.memdecode_agent is not None:
            cache_swapping(self.memdecode_agent.cache_engine, swap_in_map=swap_in_map, swap_out_map=swap_out_map)

        # inference
        logger.debug(f'<ForwardTask> rank[{rank}]: model forward. '
                     f'batch_size={inputs.seq_length.size(0)} '
                     f'num_tokens={inputs.input_ids.size(-1)} '
                     f'is_dummy={inputs.is_dummy} '
                     f'is_chunk={inputs.is_chunk} '
                     f'is_first_chunk={inputs.is_first_chunk} '
                     f'is_last_chunk={inputs.is_last_chunk} '
                     f'dp_meta={inputs.dp_meta} '
                     f'is_decoding={inputs.is_decoding}')
        prefill_input_logprobs = self._is_prefill_input_logprobs(inputs)
        mtp_cache_engine = None
        if cache_inputs is not None and not inputs.is_dummy:
            mtp_cache_engine = self.spec_agent.cache_engine
            if mtp_cache_engine is not None and cache_inputs.kv_restore_plan is not None:
                mtp_cache_engine.copy_logical_blocks(cache_inputs.kv_restore_plan)
        output = await self._async_model_forward(
            inputs,
            return_logits=return_logits or return_ce_loss,
            cache_inputs=cache_inputs,
        )

        if inputs.is_dummy and not self.spec_agent.is_enabled():
            # skip dummy forward output
            # There is no speculative forward on this path, so the target
            # model's KV writes are the complete payload for this step.
            start_kv_connector_save(self.kv_connector, connector_step)
            connector_output = finish_kv_connector_step(self.kv_connector, connector_step)
            if connector_output is not None:
                self._push_output(BatchedOutputs.connector_only(connector_output))
            return

        all_routed_experts = output.get('all_routed_experts') if self.need_output and return_routed_experts else None

        # input-logprob mode is scoring-only: this branch emits compact
        # logprob rows, and falling through would wrongly run sampling /
        # sequence-update on a max_tokens=0 request.
        if prefill_input_logprobs:
            cursor = self.ssm_state_cursor
            if cursor is not None and inputs.ssm_state_meta is not None:
                cursor.advance(inputs.ssm_state_meta, inputs.state_offsets, (inputs.seq_length > 0).long(), width=1)
            if inputs.dp_meta is not None and self.spec_agent.get_proposal_method() == ProposalMethod.DIFFUSION:
                from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
                dummy_extra = ARSpecExtraInputs(
                    next_token_ids=inputs.input_ids.new_zeros(inputs.seq_length.numel()),
                    # Scoring returns before update_main_model_outputs swaps in aux.
                    target_hidden_states=output['aux_hidden_states'])
                await self.spec_agent.async_model_forward(inputs.clone(is_dummy=True), dummy_extra, None)
            # Scoring-only requests do not publish proposals. Collective-only
            # dummy participation above still bypasses normal postprocessing,
            # so record target KV writes here rather than in that hook.
            start_kv_connector_save(self.kv_connector, connector_step)
            model_metas = output.get('model_metas')
            connector_output = finish_kv_connector_step(self.kv_connector, connector_step)
            if self.need_output:
                output = self._get_outputs_with_logprobs(output.get('logits'), inputs,
                                                         sampling_inputs.max_num_logprobs, model_metas,
                                                         logprob_extra_token_ids=sampling_inputs.logprob_extra_token_ids)
                output.all_routed_experts = all_routed_experts
            else:
                output = BatchedOutputs(next_token_ids=None, stopped=None)
            if self.need_output or connector_output is not None or ssm_state_access_id is not None:
                output.kv_connector_output = connector_output
                output.ssm_state_access_id = ssm_state_access_id
                self._push_output(output)
            if inputs.is_chunk and not inputs.is_last_chunk:
                self._prev_chunk_output = {'model_metas': model_metas}

            return

        logits = output['logits'][0]  # [bs, seq, prob] -> [seq, prob]
        seq_length = output.get('seq_length', inputs.seq_length)
        last_logits = self._slice_outs(logits, seq_length)
        extra_inputs = self.agent_strategy.slice_extra_inputs(extra_inputs, inputs, output)
        model_metas = output.get('model_metas')

        if self.need_output:
            logger.debug(f'<ForwardTask> rank[{rank}]: Sampling.')

            (
                inputs,
                extra_inputs,
                stopping_criteria,
                extra_outputs,
                next_token_ids,
                batched_output,
            ) = await self._shield_postprocess(
                self._step_postprocess_with_output(
                    last_logits,
                    logits,
                    inputs,
                    sampling_inputs,
                    stopping_criteria,
                    model_metas,
                    need_broadcast_next,
                    return_logits=return_logits,
                    return_ce_loss=return_ce_loss,
                    seq_length=seq_length,
                    all_routed_experts=all_routed_experts,
                    extra_inputs=extra_inputs,
                ))
        else:
            batched_output = None
            (
                inputs,
                next_token_ids,
                extra_inputs,
                extra_outputs,
            ) = await self._shield_postprocess(
                self._step_postprocess_without_output(
                    inputs,
                    last_logits,
                    extra_inputs,
                    sampling_inputs,
                    need_broadcast_next,
                ))

        if cache_inputs is not None and cache_inputs.decode_save_plan is not None:
            self._save_decode_checkpoints(cache_inputs, inputs, batched_output)

        # Partial checkpoints share logical block IDs across target and MTP.
        # Copy the MTP rows only after its prefill writes have completed.
        if mtp_cache_engine is not None and cache_inputs.kv_save_plan is not None:
            mtp_cache_engine.copy_logical_blocks(cache_inputs.kv_save_plan)

        # The speculative model writes the MTP cache during postprocess.  The
        # readiness event must be recorded only after that work has been
        # queued, otherwise Mooncake may read stale MTP rows.
        start_kv_connector_save(self.kv_connector, connector_step)

        if inputs.is_dummy:
            # skip dummy forward output
            connector_output = finish_kv_connector_step(self.kv_connector, connector_step)
            if connector_output is not None:
                self._push_output(BatchedOutputs.connector_only(connector_output))
            return

        # This is a non-blocking progress poll. The TP leader carries model and
        # connector output together; other TP ranks emit a connector-only
        # envelope so the executor can wait for all-rank completion.
        connector_output = finish_kv_connector_step(self.kv_connector, connector_step)
        pd_export = cache_inputs is not None and cache_inputs.pd_export
        if batched_output is None and (connector_output is not None or ssm_state_access_id is not None or pd_export):
            batched_output = BatchedOutputs(next_token_ids=None, stopped=None)
        if batched_output is not None:
            batched_output.kv_connector_output = connector_output
            batched_output.ssm_state_access_id = ssm_state_access_id
            if pd_export:
                ids = (inputs.ssm_state_meta.output_state_ids[:, 0] if inputs.ssm_state_meta is not None
                       else torch.empty(0, dtype=torch.long, device=self.device))
                batched_output.pd_state_ids = ids.unsqueeze(0)
            if ssm_state_access_id is None:
                self._push_output(batched_output)

        sampling_delta = sampling_inputs.get_delta()
        if need_update_inputs:
            self.step_inputs.step_decode(
                inputs,
                extra_inputs,
                stopping_criteria,
                sampling_delta,
                next_token_ids,
                model_metas,
                extra_outputs,
            )
        elif inputs.is_chunk and not inputs.is_last_chunk:
            cursor = self.ssm_state_cursor
            if cursor is not None and inputs.ssm_state_meta is not None:
                cursor.advance(inputs.ssm_state_meta, inputs.state_offsets, (inputs.seq_length > 0).long(), width=1)
            # Retain only continuation metadata, not logits/hidden activations.
            # Unit ownership must independently survive actual GPU completion.
            if inputs.ssm_state_meta is not None:
                self._prev_chunk_output = dict(model_metas=model_metas)
            else:
                self._prev_chunk_output = output
        elif self.cache_config.role != EngineRole.Prefill:
            self.step_inputs.merge_prefill(
                inputs,
                extra_inputs,
                stopping_criteria,
                sampling_delta,
                next_token_ids,
                model_metas,
                extra_outputs,
            )

        if ssm_state_access_id is not None and batched_output is not None:
            # Include current-ID writes in the completion event before the host
            # may recycle this auxiliary slot for another request.
            self._push_output(batched_output)

    async def _async_loop_background(self, forward_event: asyncio.Event = None):
        """Async loop background."""
        with self.all_context(), torch.cuda.stream(self.stream), torch.inference_mode():

            # for dp
            input_maker = build_inputs_maker(self)

            while True:
                forward_inputs = await input_maker.get()
                h2d_transfer = forward_inputs.pop(_H2D_TRANSFER_KEY, None)
                if h2d_transfer is not None:
                    self._keep_h2d_transfer(h2d_transfer)
                    self.stream.wait_event(h2d_transfer.event)
                    _record_forward_input_stream(forward_inputs, self.stream)

                await self._async_step(**forward_inputs, )
                if forward_event is not None:
                    forward_event.set()

                input_maker.step()
                self._release_completed_h2d_transfers()

    def _keep_h2d_transfer(self, transfer: _H2DTransfer | None):
        """Keep H2D source refs alive until their async copies finish."""
        self._release_completed_h2d_transfers()
        if transfer is None or transfer.event.query():
            return
        self._pending_h2d_transfers.append(transfer)

    def _release_completed_h2d_transfers(self):
        """Release CPU-side H2D source refs after their async copies finish."""
        while len(self._pending_h2d_transfers) > 0:
            transfer = self._pending_h2d_transfers[0]
            if not transfer.event.query():
                break
            self._pending_h2d_transfers.popleft()

    async def _async_loop_inputs_preprocess(self, forward_event: asyncio.Event = None):
        """Move queued CPU-side forward inputs to the CUDA-ready queue.

        ``set_forward_inputs`` writes to ``_pre_in_que``. Until this coroutine
        finishes H2D/preprocessing and pushes the item to ``_in_que``, the DP
        input maker treats ``_pre_in_que`` as pending real work and avoids
        falling back to dummy inputs.
        """
        non_blocking = True
        while True:
            forward_inputs = await self._pre_in_que.get()
            forward_inputs_cuda = {}
            forward_inputs_cuda.update(forward_inputs)
            h2d_refs = {
                key: forward_inputs_cuda[key]
                for key in _H2D_INPUT_KEYS if forward_inputs_cuda.get(key) is not None
            }
            logger.debug('preprocessing forward inputs.')
            with torch.cuda.stream(self.out_stream), torch.inference_mode(), record_function('inputs_H2D'):
                for key in _H2D_INPUT_KEYS:
                    if key not in forward_inputs_cuda:
                        continue
                    forward_inputs_cuda[key] = _try_to_cuda(forward_inputs_cuda[key], non_blocking=non_blocking)
                h2d_event = torch.cuda.Event()
                h2d_event.record()
                forward_inputs_cuda[_H2D_TRANSFER_KEY] = _H2DTransfer(h2d_event, h2d_refs)
            logger.debug('preprocessing forward inputs done.')
            self._in_que.put_nowait(forward_inputs_cuda)
            if forward_event is not None:
                forward_event.clear()

    def start(self, forward_event: asyncio.Event = None):
        """Start event loop."""
        event_loop = asyncio.get_event_loop()
        self._pre_in_que = asyncio.Queue()
        self._in_que = asyncio.Queue()
        self._out_que = asyncio.Queue()

        # forward task
        logger.debug('Create task ModelAgentLoop.')
        self._background_task = event_loop.create_task(self._async_loop_background(forward_event),
                                                       name='ModelAgentLoop')
        self.tasks.add(self._background_task)
        self._background_task.add_done_callback(self.tasks.discard)

        # preprocess inputs task
        logger.debug('Create task ModelAgentPreprocess.')
        self._preprocess_task = event_loop.create_task(self._async_loop_inputs_preprocess(forward_event),
                                                       name='ModelAgentPreprocess')
        self.tasks.add(self._preprocess_task)
        self._preprocess_task.add_done_callback(self.tasks.discard)

        # profiler
        self.profiler = AgentProfiler(self.dist_ctx, self.stream)
        self.profiler.create_task()

    async def wait_tasks(self):
        """Wait tasks."""
        if len(self.tasks) == 0:
            return
        try:
            await wait_for_async_tasks(self.tasks)
        except asyncio.CancelledError:
            logger.debug(f'ModelAgent rank[{self.rank}] wait_tasks cancelled.')
            raise
        except BaseException as e:
            raise e from None
        finally:
            logger.debug(f'ModelAgent rank[{self.rank}] wait_tasks cleanup.')

    def stop(self):
        """Stop task."""
        if self.dist_config.dp > 1:
            return

        if self.profiler is not None:
            self.profiler.dump()

        for task in self.tasks:
            if not task.done():
                task.cancel()

        if self.guided_decoding_manager:
            self.guided_decoding_manager.clear()

    async def stop_async(self):
        """Stop task."""
        if self.dist_config.dp > 1:
            return

        if self.profiler is not None:
            # dirty hack for profiler
            while not self.stream.query():
                logger.debug('Profiler waiting for stream finish.')
                await asyncio.sleep(1)
            self.profiler.dump()

        for task in self.tasks:
            if not task.done():
                task.cancel()

        try:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        except asyncio.CancelledError:
            logger.debug(f'ModelAgent {task.get_name()} task cancelled.')
        self._release_completed_h2d_transfers()

        if self.guided_decoding_manager:
            self.guided_decoding_manager.clear()

    def set_forward_inputs(self, inputs):
        """Set forward inputs."""
        assert self._pre_in_que is not None, ('Please start backendground task before forward.')
        self._pre_in_que.put_nowait(inputs)

    def _drain_queues(self):
        """Drain all internal queues to discard stale forward data."""
        for q in (self._pre_in_que, self._in_que, self._out_que):
            if q is None:
                continue
            while not q.empty():
                try:
                    item = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if isinstance(item, dict):
                    self._keep_h2d_transfer(item.pop(_H2D_TRANSFER_KEY, None))

    async def get_output_async(self):
        """Async get output."""
        assert self._out_que is not None, ('Please start backendground task before forward.')
        out = await self._out_que.get()
        if out is None:
            return dict()

        out, event = out
        if not event.query():
            # Avoid timer-based polling while keeping the event loop responsive.
            await asyncio.to_thread(event.synchronize)
        with torch.cuda.stream(self.out_stream), torch.inference_mode(), record_function('outputs_D2H'):
            event.wait()
            out = out.to_cpu()
            out.new_token_timestamp = time.time()
        self._release_completed_h2d_transfers()
        return out

    def _build_model(self):
        """Build patched model."""
        model_path = self.model_path
        adapters = self.adapters
        device = self.device
        if self.model_config.enable_replayssm:
            capability = torch.cuda.get_device_capability(device)
            if capability[0] != 9:
                raise ValueError(f'ReplaySSM requires SM90 on every worker, got SM{capability[0]}{capability[1]}.')
        rank = self.rank
        custom_module_map = self.model_config.custom_module_map
        if custom_module_map is not None:
            update_custom_module_map(custom_module_map)
        logger.debug(msg_with_rank(rank, 'build model.'))
        # for router replay
        transfer = self.cache_config.kv_transfer_config
        store_routes = transfer is not None and transfer.kv_connector_extra_config.get('store_routed_experts', False)
        enable_return_routed_experts = ((self.misc_config.enable_return_routed_experts or store_routes)
                                       and self.need_output)

        spec_model_ctx = self.spec_agent.build_model_context()

        moe_backend = self.backend_config.moe_backend
        if moe_backend != 'default' and self.model_config.hf_config.model_type != 'glm5_next':
            raise ValueError('SM90 MegaMoE is supported for GLM-5.3-Flash block-FP8 weights.')

        build_model_ctx = BuildModelContext(language_model_only=self.misc_config.language_model_only,
                                            state_cache_is_indexed=self.model_config.state_cache_is_indexed,
                                            enable_deterministic=self.backend_config.enable_deterministic,
                                            dllm_config=self.misc_config.dllm_config,
                                            strategy_factory=self.strategy_factory,
                                            enable_return_routed_experts=enable_return_routed_experts,
                                            quant_config=self.model_config.quant_config,
                                            fp32_lm_head=self.model_config.fp32_lm_head,
                                            tie_word_embeddings=self.model_config.tie_word_embeddings,
                                            num_spec_tokens=self.spec_agent.num_spec_tokens,
                                            max_batch_size=self.cache_config.max_batches,
                                            moe_backend=moe_backend,
                                            max_prefill_token_num=self.cache_config.max_prefill_token_num,
                                            spec_model_ctx=spec_model_ctx,
                                            replayssm_buffer_len=self.model_config.replayssm_buffer_len)
        patched_model = build_patched_model(self.model_config, device=device, build_model_ctx=build_model_ctx)
        logger.debug(msg_with_rank(rank, 'loading weights.'))
        if not self.misc_config.empty_init:
            quant_config = self.model_config.quant_config
            normalize_quant = self._load_normalize()
            normalize_ct = (normalize_quant
                            and getattr(quant_config, 'quant_method', None) == 'compressed-tensors')
            load_model_weights(patched_model,
                               model_path,
                               device=device,
                               runai_config=self.backend_config.model_loader_extra_config,
                               normalize_ct=normalize_ct,
                               normalize_quant=normalize_quant and not normalize_ct,
                               checkpoint_format=self._gptq_checkpoint_format(),
                               sym=self._gptq_is_symmetric())
        if adapters is not None:
            logger.debug(msg_with_rank(rank, 'loading adapters.'))
            add_adapters(patched_model, adapters, dtype=self.model_config.dtype, device=device)
        self.patched_model = patched_model
        self.build_model_ctx = build_model_ctx
        if not self.misc_config.empty_init:
            self._release_tm_cpu_weights()

    def build_model(self):
        """Build model api."""
        with self.all_context():
            self._build_model()
            self.spec_agent.build_model(self.misc_config.empty_init,
                                        self.patched_model,
                                        build_model_ctx=self.build_model_ctx)
            if not self.misc_config.empty_init:
                self._release_tm_cpu_weights()
            if self.memdecode_agent is not None:
                self.memdecode_agent.build_model(self.misc_config.empty_init, build_model_ctx=self.build_model_ctx)

    def build_cache_plans(self, cache_config: CacheConfig,
                          spec_cache_config: CacheConfig | None = None) -> tuple[int, ...]:
        """Return target/spec/memdecode bytes per logical KV block.

        Compact mode appends a fourth item: total pool plus cursor-ledger bytes,
        not bytes per KV block. Non-compact mode returns only three items.
        """
        with self.all_context():
            from lmdeploy.pytorch.engine.cache_engine.state import SSMStatePlan

            capacity = cache_config.compact_state_capacity
            self.compact_state_plan = (SSMStatePlan.from_model_config(self.model_config, capacity)
                                       if capacity is not None else None)
            tp = self.dist_config.attn_tp
            cache_request_model = self.patched_model
            # Ray may recollect plans after the model has been graph-wrapped.
            if not isinstance(cache_request_model, torch.nn.Module):
                cache_request_model = cache_request_model.get_model()
            request_collector = partial(collect_block_cache_requests, cache_request_model)
            transfer = cache_config.kv_transfer_config
            store_routes = (transfer is not None
                            and transfer.kv_connector_extra_config.get('store_routed_experts', False))
            routed_shape = cache_request_model.routed_experts_shape if store_routes and self.need_output else None
            self.block_cache_plan = build_block_cache_plan(
                self.model_config,
                cache_config,
                tp,
                request_collector=request_collector,
                routed_experts_shape=routed_shape,
            )
            target_nbytes = self.block_cache_plan.logical_block_nbytes
            spec_nbytes = self.spec_agent.build_cache_plan(spec_cache_config)
            memory_nbytes = 0
            if self.memdecode_agent is not None:
                memory_nbytes = self.memdecode_agent.build_cache_plan(cache_config)
            self._cache_plan_block_nbytes = (target_nbytes, spec_nbytes)
            if self.compact_state_plan is not None:
                state_nbytes = sum(self.compact_state_plan.get_nbytes()) + 8 * capacity.request_slots
                return target_nbytes, spec_nbytes, memory_nbytes, state_nbytes
            return target_nbytes, spec_nbytes, memory_nbytes

    def build_graph_runner(self):
        """Build graph runner."""
        with self.all_context():
            backend = get_backend()
            self.patched_model = backend.build_graph_runner(self.patched_model,
                                                            model_config=self.model_config,
                                                            cache_config=self.cache_config,
                                                            backend_config=self.backend_config,
                                                            device=self.device)
            self.spec_agent.build_graph_runner()
            if self.memdecode_agent is not None:
                self.memdecode_agent.build_graph_runner()

    async def _shield_postprocess(self, coroutine):
        # Parent cancellation must not orphan a producer still using cache storage.
        task = self._postprocess_task = asyncio.create_task(coroutine)
        try:
            return await asyncio.shield(task)
        finally:
            if task.done():
                self._postprocess_task = None

    async def drain_for_shutdown(self):
        """Stop model producers before draining connector I/O on this rank."""
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._postprocess_task is not None:
            # Keep collective postprocess alive even if shutdown itself times out.
            await asyncio.shield(self._postprocess_task)
            self._postprocess_task = None
        self.shutdown_kv_connector()

    def shutdown_kv_connector(self):
        """Drain and close the local connector without releasing the model."""
        self._drain_queues()
        torch.cuda.synchronize()
        self._release_completed_h2d_transfers()
        self._shutdown_kv_connector()

    def _shutdown_kv_connector(self):
        """Shutdown the connector before releasing its registered caches."""
        if self.kv_connector is None:
            return
        self.kv_connector.shutdown()
        self.kv_connector = None

    def _close_pd_runtime(self):
        if self.pd_runtime is not None:
            self.pd_runtime.close()
            self.pd_runtime = None

    def _validate_mtp_parallel_config(self) -> None:
        """Validate target and draft shards used by Store and PD."""
        transfer_config = self.cache_config.kv_transfer_config
        if (self.cache_config.role == EngineRole.Hybrid and (transfer_config is None
                or transfer_config.kv_connector != 'MooncakeStoreConnector'
                or not transfer_config.is_kv_transfer_instance)):
            return

        specdecode_config = self.spec_agent.specdecode_config
        if specdecode_config is None or specdecode_config.cache_config is None:
            return

        target_config = self.dist_config
        mtp_config = specdecode_config.dist_config
        target_parallel = (
            target_config.attn_tp,
            target_config.dp,
            target_config.ep,
            target_config.world_size,
        )
        mtp_parallel = (
            mtp_config.attn_tp,
            mtp_config.dp,
            mtp_config.ep,
            mtp_config.world_size,
        )
        if target_parallel != mtp_parallel:
            raise ValueError(
                'Mooncake cache transfer requires target and MTP parallel configs to match: '
                f'target=(attn_tp={target_parallel[0]}, dp={target_parallel[1]}, '
                f'ep={target_parallel[2]}, world_size={target_parallel[3]}), '
                f'mtp=(attn_tp={mtp_parallel[0]}, dp={mtp_parallel[1]}, '
                f'ep={mtp_parallel[2]}, world_size={mtp_parallel[3]})')

    def _get_connector_kv_caches(self) -> dict[str, torch.Tensor]:
        """Collect target and MTP cache rows in registration order."""
        connector_caches = dict(self.cache_engine.connector_kv_caches)
        mtp_cache_engine = self.spec_agent.cache_engine
        if mtp_cache_engine is None:
            return connector_caches

        for name, cache in mtp_cache_engine.connector_kv_caches.items():
            connector_caches[f'{_MTP_CACHE_PREFIX}{name}'] = cache
        return connector_caches

    def _get_connector_cache_schema(self) -> str:
        """Include logical dtypes/rows hidden by packed uint8 transfer
        pools."""
        engines = (self.cache_engine, self.spec_agent.cache_engine)
        schema = dict(
            # R3 is transferred under its own key and is allocated only on the output rank.
            block=[[asdict(spec) for spec in engine.block_cache_plan.tensor_specs if spec.name != 'routed_experts']
                   if engine is not None else None for engine in engines],
            state=[asdict(spec) for spec in self.model_config.state_cache_specs],
        )
        return json.dumps(schema, sort_keys=True, default=str)

    def _get_compact_store_schema(self) -> str | None:
        """Fingerprint retained layouts and execution contracts, not weights.

        Weight versions remain isolated by the caller's model_name/cache_prefix.
        """
        cache = self.cache_config
        if cache.compact_state_capacity is None or not cache.use_mooncake_store:
            return None
        import json

        from lmdeploy.pytorch.kv_connector.mooncake.store.data import build_compact_store_schema

        spec = self.spec_agent.specdecode_config
        plans = [self.block_cache_plan]
        def config_identity(config):
            fields = config.to_dict()
            # Only opt into mount-independent keys with a caller-owned weight
            # namespace. Keep nested configs, revisions and all execution fields.
            if cache.kv_transfer_config.kv_connector_extra_config.get('cache_prefix'):
                fields = {k: v for k, v in fields.items() if k != '_name_or_path'}
            return fields

        contract = dict(target_config=config_identity(self.model_config.hf_config),
                        target_dtype=str(self.model_config.dtype), method='ar')
        if spec is not None:
            contract.update(method=spec.method, width=spec.num_speculative_tokens,
                            draft_config=config_identity(spec.model_config.hf_config),
                            draft_dtype=str(spec.model_config.dtype))
            plans.append(self.spec_agent.cache_engine.block_cache_plan)
        spec_identity = json.dumps(contract, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
        return build_compact_store_schema(self.state_cache_engine.compact_plan.unit_specs, block_plans=plans,
                                           spec_identity=spec_identity,
                                           tp_size=self.dist_config.attn_tp, block_size=cache.block_size,
                                           quant_policy=cache.quant_policy)

    def build_cache_engine(self):
        """Build cache engine."""
        with self.all_context():
            self._validate_mtp_parallel_config()
            self._shutdown_kv_connector()
            self._close_pd_runtime()
            dist_ctx = get_dist_manager().current_context()
            dist_cfg = self.dist_config
            tp = dist_cfg.attn_tp
            tp_rank = dist_ctx.attn_tp_group.rank

            plan = self.compact_state_plan
            capacity = self.cache_config.compact_state_capacity
            if (plan is None) != (capacity is None) or (plan is not None and plan.capacity != capacity):
                raise ValueError('Compact allocation requires the exact retained worker sizing plan.')
            # StateCacheEngine validates model bindings before either compact or KV allocation.
            state_cache_engine = (StateCacheEngine(self.cache_config, self.model_config, compact_plan=plan)
                                  if plan is not None else None)

            self.cache_engine = CacheEngine(self.cache_config,
                                            rank=self.rank,
                                            tp_rank=tp_rank,
                                            cache_stream=self.cache_stream,
                                            block_cache_plan=self.block_cache_plan)
            self.state_cache_engine = (state_cache_engine if state_cache_engine is not None else
                                       StateCacheEngine(self.cache_config, self.model_config))
            plan = self.state_cache_engine.compact_plan
            if plan is not None and plan.unit_specs:
                from lmdeploy.pytorch.compact_state import SSMStateCursor
                self.ssm_state_cursor = SSMStateCursor(plan.capacity.request_slots, self.device)
                self.step_inputs.ssm_state_cursor = self.ssm_state_cursor
                self.make_dummy_meta.compact_bank_width = plan.capacity.bank_width
                self.make_dummy_meta.compact_auxiliary_runtime = plan.capacity.runtime_is_auxiliary
            self.spec_agent.build_cache_engine(self.cache_stream)
            from lmdeploy.pytorch.disagg.config import MigrationBackend
            if self.cache_config.migration_backend == MigrationBackend.Mooncake:
                from lmdeploy.pytorch.disagg.runtime import PDWorkerRuntime
                self.pd_runtime = PDWorkerRuntime(self.cache_engine, self.spec_agent.cache_engine,
                                                  self.state_cache_engine, self.model_config, self.dist_config,
                                                  self.spec_agent.specdecode_config)
            schema = self._get_compact_store_schema()

            self.kv_connector = build_kv_connector(
                KVConnectorRole.WORKER,
                self.cache_config,
                global_rank=self.rank,
                tp_rank=tp_rank,
                tp_size=tp,
                kv_head_replica_num=self.model_config.num_replicate_key_value_heads,
            )
            if self.kv_connector is not None:
                self.kv_connector.register_kv_caches(
                    self._get_connector_kv_caches(),
                    state_cache_pools=self.state_cache_engine.connector_state_cache_pools,
                    **({'cache_schema': self._get_connector_cache_schema()}
                       if self.model_config.enable_replayssm else {}),
                    **({'state_cache_schema': schema} if schema is not None else {}),
                    **({'routed_experts_cache': self.cache_engine.routed_experts_cache}
                       if self.cache_engine.routed_experts_cache is not None else {}),
                )

            if self.memdecode_agent is not None:
                self.memdecode_agent.set_cache_config(self.cache_config)
                self.memdecode_agent.build_cache_engine(self.cache_stream)

    def _forward_impl(self, inputs: ModelInputs, cache_inputs: CacheCheckpointInputs | None = None,
                      *, decode_warmup_kwargs: dict | None = None):
        output = model_forward(
            self.patched_model,
            inputs,
            self.model_config,
            self.cache_engine,
            state_cache_engine=self.state_cache_engine,
            stream=self.stream,
            cache_inputs=cache_inputs,
            decode_warmup_kwargs=decode_warmup_kwargs,
        )
        return output

    async def async_forward(self, inputs: ModelInputs, cache_inputs: CacheCheckpointInputs | None = None):
        """Model forward.

        Args:
            inputs (ModelInputs): Persistent model execution inputs.
            cache_inputs (CacheCheckpointInputs | None): One-forward cache
                checkpoint operations.
        """
        output = self._forward_impl(inputs, cache_inputs=cache_inputs)
        await asyncio.sleep(0)
        return output

    @record_function('get_logits')
    def get_logits(self, hidden_states: torch.Tensor):
        """Get logits of model output."""
        return self.patched_model.get_logits(hidden_states)

    def get_input_processor(self):
        """Get input processor."""
        return self.patched_model.get_input_processor()

    def reset_graph_runner(self):
        """Reset graph runner to prevent tp hanging."""
        with self.all_context():
            self._prev_chunk_output = None
            self._prev_chunk_last_logit = None
            if hasattr(self.patched_model, 'reset'):
                self.patched_model.reset()

            # Minimal engine doubles in the unit suite carry no spec or
            # memdecode graph machinery; dispatch defensively so hot-update
            # finalization may reset graphs on any agent shape.
            spec_reset = getattr(self.spec_agent, 'reset_graph_runner', None)
            if spec_reset is not None:
                spec_reset()
            if getattr(self, 'memdecode_agent', None) is not None:
                self.memdecode_agent.reset_graph_runner()

    def _split_updated_weights(self, weights: list[tuple[str, torch.Tensor]]):
        """Route HF-named update tensors before model-specific renaming."""
        return self.spec_agent.split_updated_weights(weights)

    def _rl_store_versioning_enabled(self) -> bool:
        transfer = self.cache_config.kv_transfer_config
        return (transfer is not None and transfer.kv_connector == 'MooncakeStoreConnector'
                and transfer.kv_connector_extra_config.get('rl_weight_versioning', False))

    def _check_rl_store_weights_update(self):
        """Reject writes before a drained Store worker has released its
        caches."""
        if self._rl_store_versioning_enabled() and self.kv_connector is not None:
            raise RuntimeError('RL Mooncake Store weight updates require sleep before updating weights')

    def _advance_rl_store_weight_version(self, reason: str = 'weights', version: str | None = None,
                                         local_error: str | None = None) -> None:
        """Publish only if every rank finalized successfully and agreed on the
        version."""
        if not self._rl_store_versioning_enabled():
            return
        if local_error is None:
            self._check_rl_store_weights_update()
        transfer = self.cache_config.kv_transfer_config
        shared = transfer.kv_connector_extra_config.get('rl_share_across_engines', False)
        if reason == 'weights':
            vote = (version, local_error)
            votes = [vote] * self.dist_config.world_size
            if self.dist_config.world_size > 1:
                dist.all_gather_object(votes, vote, group=self.dist_ctx.cpu_group)
            for rank, (_, error) in enumerate(votes):
                if error is not None:
                    raise RuntimeError(f'RL Store weight update failed on rank {rank}: {error}')
            versions = [v for v, _ in votes]
            # Include None in consensus so every rank takes the same commit path.
            if any(value != versions[0] for value in versions):
                raise ValueError('RL Store final weight versions disagree within the engine')
            version = versions[0]
            if version is not None and (not isinstance(version, str) or not version):
                raise ValueError('RL Store weight_version must be a non-empty string or None')
        if reason != 'weights' or version is None:
            # Sleep and unversioned updates use a fresh engine-private generation.
            values = [uuid4().hex if self.dist_ctx.rank == 0 else None]
            if self.dist_config.world_size > 1:
                dist.broadcast_object_list(values, src=0, group=self.dist_ctx.cpu_group)
            version = values[0]
        transfer.kv_connector_extra_config['weight_version'] = version
        self._rl_store_needs_shared_commit = bool(shared and reason == 'sleep')
        logger.info('RL Mooncake Store namespace invalidated: reason=%s version=%s', reason, version)

    def _update_quant_config(self, tag: str = 'main'):
        """Return the quantization config owned by an update destination."""
        if tag == 'main':
            # Engine test doubles may omit model_config; resolve defensively.
            model_config = getattr(self, 'model_config', None)
        elif tag == 'draft':
            model_config = getattr(self.spec_agent, 'model_config', None)
        else:
            raise ValueError(f'unknown weight-update destination: {tag!r}')
        return getattr(model_config, 'quant_config', None)

    def _load_normalize(self, tag: str = 'main') -> bool:
        quant_config = self._update_quant_config(tag)
        return quant_config is not None and quant_config.load_normalize()

    def _gptq_checkpoint_format(self, tag: str = 'main') -> str:
        """Checkpoint format the destination's GPTQ repack must assume."""
        quant_config = self._update_quant_config(tag)
        if quant_config is None or quant_config.quant_method != 'gptq':
            return 'gptq'
        return quant_config.checkpoint_format

    def _gptq_is_symmetric(self, tag: str = 'main') -> bool:
        """Whether missing GPTQ/CT zero points are valid for the destination."""
        quant_config = self._update_quant_config(tag)
        if quant_config is None:
            return True
        if getattr(quant_config, 'quant_method', None) == 'compressed-tensors':
            return bool(getattr(quant_config, 'ct_symmetric', True))
        return bool(quant_config.get('sym', True))

    def _abandon_update_staging(self):
        """Discard staged ct/gptq state from a failed update transaction.

        A transaction repacks whole modules, so leftovers from a failed stream must not mix with the next checkpoint's
        tensors: abandon the staging states so the next update starts from a clean slate.
        """
        self._ct_normalize_state = None
        self._gptq_normalize_state = None

    def _renamed_update_weights(self, weights, target, tag: str):
        """Rename one update stream for ``target``, repacking quant keys."""
        if self._load_normalize(tag):
            # One staging state per destination spans the whole update
            # transaction: a module may arrive split across buckets, and each
            # destination must only see its own stream. Hot-update buckets may
            # alias reused IPC buffers, so clone_staged=True ensures staged
            # tensors own their storage. _finalize_updated_weights validates
            # the leftovers and resets the states when the update finishes.
            quant_config = self._update_quant_config(tag)
            if getattr(quant_config, 'quant_method', None) == 'compressed-tensors':
                if self._ct_normalize_state is None:
                    self._ct_normalize_state = {}
                ct_state = self._ct_normalize_state.setdefault(tag, new_ct_normalize_state())
                if self._gptq_is_symmetric(tag):
                    renamed = normalize_ct_weights(weights, ct_state, clone_staged=True)
                else:
                    renamed = normalize_ct_weights(weights, ct_state, clone_staged=True, symmetric=False)
            else:
                if self._gptq_normalize_state is None:
                    self._gptq_normalize_state = {}
                gptq_state = self._gptq_normalize_state.setdefault(tag, new_gptq_normalize_state())
                renamed = normalize_gptq_weights(
                    weights,
                    gptq_state,
                    self._gptq_checkpoint_format(tag),
                    self._gptq_is_symmetric(tag),
                    clone_staged=True)
            renamed = ModelWeightLoader._rename_weights_iterator(renamed, target)
        else:
            renamed = ModelWeightLoader._rename_weights_iterator(weights, target)
        return list(renamed)

    def _load_updated_weight_bucket(self, weights: list[tuple[str, torch.Tensor]], op_name: str):
        """Load one externally supplied bucket into the target and draft
        models.

        The initial load runs under ``torch.inference_mode()`` and its
        parameter storages are inference tensors; a hot update runs outside
        that mode, where mutating them is illegal. Wrap the loader writes in
        the same mode so the update lands regardless of which engine flow
        created the storages.
        """
        self._check_rl_store_weights_update()
        model = self.patched_model.get_model() if self.patched_model is not None else None
        spec_model = self.spec_agent.get_model()
        main_weights, draft_weights = self._split_updated_weights(weights)
        for target, target_weights, tag in [(model, main_weights, 'main'),
                                            (spec_model, draft_weights, 'draft')]:
            if target is None or not target_weights:
                continue
            renamed = self._renamed_update_weights(target_weights, target, tag)
            logger.info(f'{op_name}: {tag}_num_tensors={len(renamed)}')
            with torch.inference_mode():
                target.load_weights(iter(renamed))

    def _finalize_updated_weights(self, *, reset_graph: bool = True):
        """Finalize module-specific weights and invalidate captured graphs."""
        # An update transaction that ends with a staged-but-incomplete module
        # is a corrupt bucket sequence: raise instead of leaving state behind.
        try:
            if self._ct_normalize_state is not None:
                for state in self._ct_normalize_state.values():
                    finalize_ct_weights(state)
                self._ct_normalize_state = None
            if self._gptq_normalize_state is not None:
                # Stream flushed leftovers through the per-destination rename
                # pass instead of materializing a full list across the model.
                states = self._gptq_normalize_state
                self._gptq_normalize_state = None
                model = self.patched_model.get_model() if self.patched_model is not None else None
                spec_model = self.spec_agent.get_model()
                targets = {'main': model, 'draft': spec_model}
                for tag, state in states.items():
                    leftover = finalize_gptq_weights(
                        state,
                        checkpoint_format=self._gptq_checkpoint_format(tag),
                        sym=self._gptq_is_symmetric(tag))
                    target = targets[tag]
                    if target is None:
                        for _ in leftover:
                            pass
                        continue
                    first = next(leftover, None)
                    if first is None:
                        continue
                    renamed = ModelWeightLoader._rename_weights_iterator(
                        itertools.chain((first, ), leftover), target)
                    with torch.inference_mode():
                        target.load_weights(renamed)
        except Exception:
            # A finalize failure must not leave the staging armed: the next
            # transaction would reuse the stale state (setdefault) and fail
            # on every subsequent update until engine reload.
            self._abandon_update_staging()
            raise
        model = self.patched_model.get_model() if self.patched_model is not None else None
        spec_model = self.spec_agent.get_model()
        targets = list(filter(None, [model, spec_model]))

        def _cuda_param_ptrs(target):
            named_params = getattr(target, 'named_parameters', None)
            if named_params is None:
                return None
            ptrs = {
                ('p', name): param.data_ptr()
                for name, param in named_params()
                if param is not None and not param.is_meta and getattr(param, 'is_cuda', False)
            }
            named_bufs = getattr(target, 'named_buffers', None)
            if named_bufs is not None:
                for name, buf in named_bufs():
                    if buf is not None and not buf.is_meta and getattr(buf, 'is_cuda', False):
                        ptrs[('b', name)] = buf.data_ptr()
            return ptrs

        before_ptrs = None if reset_graph else [_cuda_param_ptrs(t) for t in targets]
        try:
            # Release existing TurboMind packed handles up front with one
            # device-wide sync (retire_sync=False per module) instead of
            # syncing before each module retires its old handle during
            # process_weights_after_loading.
            self._tm_sleep_release(1, skip_meta_sources=True)
            for target in targets:
                process_weights_after_loading(target)
                torch.cuda.synchronize()
        except Exception:
            # A mid-walk failure leaves modules that already re-packed holding
            # closed native allocations the captured graphs still reference.
            # Invalidate the graphs before raising so a failed update can
            # never replay freed memory; serving falls back to eager on the
            # mixed per-layer state until the operator discards or reloads.
            if not reset_graph and before_ptrs is not None:
                reset_graph = any(
                    bp is not None and _cuda_param_ptrs(t) != bp for t, bp in zip(targets, before_ptrs))
            if reset_graph:
                self.reset_graph_runner()
            raise
        if not reset_graph and before_ptrs is not None:
            reset_graph = any(
                bp is not None and _cuda_param_ptrs(t) != bp for t, bp in zip(targets, before_ptrs))
        self._release_tm_cpu_weights()
        # FusedMoE finalization may replace Parameter storage pointers, and
        # TurboMind repacking closes the native allocations that captured
        # graphs still reference, so graphs must be dropped and recaptured
        # before the next replay.
        if reset_graph:
            self.reset_graph_runner()
        return reset_graph

    def _advance_version_and_warmup(self, reason: str = 'weights', version: str | None = None,
                                    local_error: str | None = None, *, warmup: bool = True):
        """Publish the RL Store weight version, then refresh PCG warmup.

        All engine-owned update channels (checkpoint-engine IPC, the NCCL
        distributed flow, and the ``update_params`` tail) publish here so a
        PCG runner never serves from cleared plans: replays of missing plans
        fall through to eager decode.

        dp>1 deployments must deliver the same finished update to every DP
        replica: ``warmup()`` opens with a DP-wide barrier (pre-existing
        collective semantics), so a replica whose update finished while
        another replica's update is missing or failed earlier waits at that
        barrier indefinitely.
        """
        self._advance_rl_store_weight_version(reason=reason, version=version, local_error=local_error)
        if local_error is not None or not warmup:
            return
        # PCG serving never captures missing plans. An active PCG runner must
        # be refreshed here; a sleeping runner has no cache arena and is
        # warmed by KV-cache wakeup instead.
        state = getattr(self, 'state', None)
        warmup_sizes = getattr(getattr(self, 'patched_model', None), 'get_prefill_warmup_token_sizes', None)
        if ((state is None or not state.is_sleeping) and warmup_sizes is not None and warmup_sizes()):
            self.warmup()

    def get_checkpoint_engine_status(self) -> dict[str, Any]:
        """Return local readiness for checkpoint-engine CUDA IPC updates."""
        with self.all_context():
            model = self.patched_model.get_model() if self.patched_model is not None else None
            spec_model = self.spec_agent.get_model()
            devices = set()
            for target in filter(None, [model, spec_model]):
                try:
                    devices.add(next(target.parameters()).device.type)
                except StopIteration:
                    continue

            device_id = torch.cuda.current_device()
            device_uuid = f'GPU-{torch.cuda.get_device_properties(device_id).uuid!s}'
            version = None
            import_error = None
            try:
                checkpoint_engine = importlib.import_module('checkpoint_engine')
                importlib.import_module('checkpoint_engine.worker')
                version = str(getattr(checkpoint_engine, '__version__', 'unknown'))
            except Exception as e:  # noqa: BLE001
                import_error = str(e)

            ready = import_error is None and devices == {'cuda'} and self.memdecode_agent is None
            if import_error is not None:
                message = ('checkpoint-engine is unavailable; install '
                           "'checkpoint-engine==0.4.2': " + import_error)
            elif self.memdecode_agent is not None:
                message = 'checkpoint-engine weight updates do not support MemDecode.'
            elif devices != {'cuda'}:
                message = f'model weights must be on CUDA before IPC update, got {sorted(devices)}'
            else:
                message = 'checkpoint-engine worker is ready.'
            return {
                'ready': ready,
                'message': message,
                'checkpoint_engine_version': version,
                'device_uuid': device_uuid,
                'weight_devices': sorted(devices),
                'rank': self.rank,
            }

    @torch.inference_mode()
    def update_weights_from_ipc(self,
                                request: UpdateWeightsFromIPCRequest,
                                reject_reason: str | None = None):
        """Receive weight buckets through checkpoint-engine CUDA IPC."""
        with self.all_context():
            try:
                zmq = importlib.import_module('zmq')
                worker = importlib.import_module('checkpoint_engine.worker')
                if self._checkpoint_engine_zmq_ctx is None:
                    self._checkpoint_engine_zmq_ctx = zmq.Context()

                device_id = torch.cuda.current_device()
                device_uuid = f'GPU-{torch.cuda.get_device_properties(device_id).uuid!s}'
                try:
                    zmq_handle = request.zmq_handles[device_uuid]
                except KeyError as e:
                    raise ValueError(
                        f'No checkpoint-engine ZMQ handle for local device {device_uuid}. '
                        f'Available devices: {sorted(request.zmq_handles)}') from e

                def _load_weights(weights: list[tuple[str, torch.Tensor]]):
                    if reject_reason is not None:
                        raise RuntimeError(reject_reason)
                    try:
                        self._load_updated_weight_bucket(weights, 'update_weights_from_ipc')
                    except Exception:
                        self._abandon_update_staging()
                        raise

                def _post_hook():
                    self._finalize_updated_weights()
                    self._advance_version_and_warmup()

                worker.update_weights_from_ipc(
                    self._checkpoint_engine_zmq_ctx,
                    zmq_handle,
                    device_id=device_id,
                    run=_load_weights,
                    post_hook=_post_hook,
                )
                torch.cuda.empty_cache()
                return True, 'Succeeded to update weights from checkpoint-engine IPC.'
            except Exception as e:  # noqa: BLE001
                msg = (f'Failed to update weights from checkpoint-engine IPC: {e}. '
                       'The model weights may be partially updated; discard this instance and reload it.')
                logger.exception(msg)
                return False, msg

    @torch.inference_mode()
    def update_params(self, request: UpdateParamsRequest):
        """Update params."""

        # modified from https://github.com/vllm-project/vllm/blob/v0.8.5/examples/offline_inference/rlhf_utils.py#L82
        def _construct(item, require_clone: bool = True):
            func, args = item
            args = list(args)
            args[6] = torch.cuda.current_device()  # device id.
            ipc_tensor = func(*args)
            return ipc_tensor.clone() if require_clone else ipc_tensor

        def _deserialize_weights(serialized_data):
            weights = ForkingPickler.loads(pybase64.b64decode(serialized_data))
            if request.load_format == 'flattened_bucket':
                metadata: list[FlattenedTensorMetadata] = weights['metadata']
                if not metadata:
                    return []
                if 'flattened_tensor' in weights:
                    # Determine if clone is required
                    require_clone = weights.get('require_clone', True)
                    if 'event_ipc_handle' in weights and not hasattr(torch.cuda.Event, 'from_ipc_handle'):
                        # Force clone when IPC event is provided but cannot be used
                        require_clone = True
                    self._update_params_ipc_tensor = _construct(weights['flattened_tensor'],
                                                                require_clone=require_clone)
                elif self._update_params_ipc_tensor is None:
                    raise ValueError(
                        'flattened_tensor is not provided in weights and no cached ipc tensor is available. '
                        'Please provide flattened_tensor on the first update_params call.')
                if 'event_ipc_handle' in weights and hasattr(torch.cuda.Event, 'from_ipc_handle'):
                    self._update_params_ipc_event = torch.cuda.Event.from_ipc_handle(
                        device=torch.cuda.current_device(),
                        handle=weights['event_ipc_handle'],
                    )
                flattened_tensor: torch.Tensor = self._update_params_ipc_tensor
                if self._update_params_ipc_event is not None:
                    self._update_params_ipc_event.wait()
                bucket = FlattenedTensorBucket(flattened_tensor=flattened_tensor, metadata=metadata)
                return list(bucket.reconstruct_tensors())
            return [(k, _construct(v)) for k, v in weights]

        needs_graph_rebuild = False

        def _apply_bucket():
            nonlocal needs_graph_rebuild
            self._check_rl_store_weights_update()
            # A second update can start after a successful commit but before KV wakeup.
            if (self._rl_store_versioning_enabled()
                    and self.cache_config.kv_transfer_config.kv_connector_extra_config.get('rl_share_across_engines')):
                self._rl_store_needs_shared_commit = True
            # After deserialization, weights is a dict with following keys:
            # - metadata: List[FlattenedTensorMetadata]
            # - flattened_tensor: the flattened tensor for weights, optional
            # - event_ipc_handle: the ipc handle of the event
            #   that used to sync stream across processes, optional
            serialized_data = request.serialized_named_tensors
            if isinstance(serialized_data, list):
                serialized_data = serialized_data[self.dist_ctx.tp_group.rank]

            model = self.patched_model.get_model()
            spec_model = self.spec_agent.get_model()

            weights = _deserialize_weights(serialized_data)
            main_weights, draft_weights = self._split_updated_weights(weights)

            for m, w, tag in [(model, main_weights, 'main'), (spec_model, draft_weights, 'draft')]:
                if m is None or not w:
                    continue

                w = self._renamed_update_weights(w, m, tag)
                logger.debug(f'Update_params: {tag}_num_tensors={len(w)}')
                m.load_weights(iter(w))

                if self._update_params_ipc_event is not None:
                    self._update_params_ipc_event.record()

            if request.finished:
                # Only models with TurboMind modules drop native allocations on
                # repack and need captured graphs invalidated/re-warmed here;
                # plain BF16/FP8 models keep the pre-stack path.
                needs_graph_rebuild = bool(self._tm_sleep_modules(filter(None, [model, spec_model])))
                try:
                    needs_graph_rebuild = bool(self._finalize_updated_weights(reset_graph=needs_graph_rebuild))
                finally:
                    self._update_params_ipc_event = None
                    self._update_params_ipc_tensor = None

            torch.cuda.empty_cache()

        with self.all_context():
            local_error = None
            try:
                _apply_bucket()
            except Exception as e:
                # A failed transaction leaves half-staged modules behind;
                # abandon them so the next transaction cannot repack a module
                # from two different checkpoints.
                self._abandon_update_staging()
                if not (request.finished and self._rl_store_versioning_enabled() and self.dist_config.world_size > 1):
                    raise
                # Peers may already be waiting to commit. Vote even if this rank
                # failed before loading a tensor (e.g. malformed per-rank IPC).
                local_error = f'{type(e).__name__}: {e}'
            if request.finished:
                self._advance_version_and_warmup(version=request.weight_version,
                                                 local_error=local_error,
                                                 warmup=needs_graph_rebuild)

    def init_weights_update_group(self, request: InitWeightsUpdateGroupRequest):
        """Create a NCCL process group with an external trainer for the
        disaggregated weight-update path.

        rank 0 is the trainer; this engine's local TP ranks fill `rank_offset .. rank_offset + tp - 1`.
        """
        with self.all_context():
            group_name = request.group_name
            if not group_name:
                return False, 'group_name cannot be empty'
            if group_name in self._model_update_group:
                return False, f'group {group_name!r} already initialized'

            local_rank = self.dist_ctx.tp_group.rank
            rank = request.rank_offset + local_rank
            init_method = f'tcp://{request.master_address}:{request.master_port}'
            logger.info(f'init weights update group: master={request.master_address}:{request.master_port}, '
                        f'rank_offset={request.rank_offset}, rank={rank}, world_size={request.world_size}, '
                        f'group_name={group_name}, backend={request.backend}')
            try:
                pg = init_custom_process_group(
                    backend=request.backend,
                    init_method=init_method,
                    world_size=request.world_size,
                    rank=rank,
                    group_name=group_name,
                )
                self._model_update_group[group_name] = pg
                return True, 'Succeeded to initialize weights update group.'
            except Exception as e:
                msg = f'Failed to initialize weights update group: {e}'
                logger.exception(msg)
                return False, msg

    @torch.inference_mode()
    def update_weights_from_distributed(self, request: UpdateWeightsFromDistributedRequest):
        """Receive a bucket of weights through the previously initialized NCCL
        group and load them into the running model."""
        with self.all_context():
            group_name = request.group_name
            pg = self._model_update_group.get(group_name)
            if pg is None:
                return False, (f'group {group_name!r} not initialized. '
                               'Call init_weights_update_group first.')

            device = torch.cuda.current_device()
            try:
                if request.names:
                    named_tensors = []
                    for name, dtype_str, shape in zip(request.names, request.dtypes, request.shapes):
                        target_dtype = getattr(torch, dtype_str) if isinstance(dtype_str, str) else dtype_str
                        named_tensors.append((name, torch.empty(shape, dtype=target_dtype, device=device)))

                    if request.load_format == 'flattened_bucket':
                        bucket = FlattenedTensorBucket(named_tensors=named_tensors)
                        flattened_tensor = bucket.get_flattened_tensor()
                        dist.broadcast(flattened_tensor, src=0, group=pg)
                        weights = list(bucket.reconstruct_tensors())
                    else:
                        handles = []
                        for _, tensor in named_tensors:
                            handles.append(dist.broadcast(tensor, src=0, group=pg, async_op=True))
                        for handle in handles:
                            handle.wait()
                        weights = named_tensors
                else:
                    weights = []

                self._load_updated_weight_bucket(weights, 'update_weights_from_distributed')

                if request.finished:
                    self._finalize_updated_weights()
                    self._advance_version_and_warmup()

                torch.cuda.empty_cache()
                return True, 'Succeeded to update parameter online.'
            except Exception as e:
                self._abandon_update_staging()
                msg = (f'Failed to update parameter online: {e}. The model weights are partially updated; '
                       'please discard them and reload.')
                logger.exception(msg)
                return False, msg

    def destroy_weights_update_group(self, request: DestroyWeightsUpdateGroupRequest):
        """Destroy a previously initialized weights-update process group."""
        group_name = request.group_name
        pg = self._model_update_group.get(group_name)
        if pg is None:
            return False, f'group {group_name!r} not initialized'
        try:
            dist.destroy_process_group(pg)
            self._model_update_group.pop(group_name)
            return True, f'Succeeded to destroy group {group_name!r}.'
        except Exception as e:
            msg = f'Failed to destroy weights update group {group_name!r}: {e}'
            logger.exception(msg)
            return False, msg

    @staticmethod
    def _unwrap_model(model):
        """Return the underlying module when wrapped by a graph runner."""
        if model is None:
            return None
        get_model = getattr(model, 'get_model', None)
        return get_model() if callable(get_model) else model

    def _tm_target_models(self) -> list[Any]:
        """Return loaded main and draft models (raw or graph-wrapped)."""
        targets = []
        main_model = self._unwrap_model(getattr(self, 'patched_model', None))
        if main_model is not None:
            targets.append(main_model)
        spec_agent = getattr(self, 'spec_agent', None)
        if spec_agent is not None:
            proposer = getattr(spec_agent, 'proposer', None)
            if 'get_model' in getattr(spec_agent, '__dict__', ()):
                spec_model = spec_agent.get_model()
            elif proposer is not None:
                spec_model = self._unwrap_model(getattr(proposer, 'model', None))
            else:
                get_model = getattr(spec_agent, 'get_model', None)
                spec_model = get_model() if callable(get_model) else None
            if spec_model is not None:
                targets.append(spec_model)
        return targets

    def _tune_tm_kernels(self) -> None:
        """Autotune unique TurboMind GEMM shapes before warmup and capture.

        Returns immediately with zero TurboMind imports or synchronization when
        the model has no TurboMind modules or when tuning is disabled.
        """
        tm_modules = self._tm_sleep_modules(self._tm_target_models())
        if not tm_modules:
            return
        if not _envs.tm_tune_enabled():
            return

        impls = []
        seen_impls: set[int] = set()
        unique_targets: dict[Any, dict] = {}
        for mod in tm_modules:
            impl = getattr(mod, 'impl', None)
            if impl is None:
                continue
            targets_fn = getattr(impl, 'tm_tune_targets', None)
            if not callable(targets_fn):
                continue
            impl_id = id(impl)
            if impl_id not in seen_impls:
                seen_impls.add(impl_id)
                impls.append(impl)
            for target in targets_fn():
                dedup_key = (id(target['linear']), target['key'])
                if dedup_key not in unique_targets:
                    unique_targets[dedup_key] = target

        if not unique_targets:
            return

        groups: dict[int, tuple[Any, list[dict]]] = {}
        for target in unique_targets.values():
            linear = target['linear']
            lid = id(linear)
            if lid not in groups:
                groups[lid] = (linear, [])
            groups[lid][1].append(target)

        import_path = (os.getenv('TM_GEMM_IMPORT') or '').strip() or _envs.tm_tune_cache_path()
        export_path = (os.getenv('TM_GEMM_EXPORT') or '').strip() or _envs.tm_tune_cache_path()
        rank = getattr(self, 'rank', 0)

        cache_config = getattr(self, 'cache_config', None)
        max_m = max(
            getattr(cache_config, 'max_prefill_token_num', 0) or 0,
            getattr(cache_config, 'max_batches', 0) or 0,
            64,
        )
        buckets = [m for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096) if m <= max_m]
        if max_m not in buckets and max_m <= 8192:
            buckets.append(max_m)
        max_slots_cap = 16384

        tuned_keys = getattr(self, '_tm_tuned_keys', None)
        if tuned_keys is None:
            tuned_keys = set()
            self._tm_tuned_keys = tuned_keys

        start = time.perf_counter()
        tuned_any = False
        imported_any = False
        multi_group = len(groups) > 1
        buffers: dict[tuple[torch.dtype, Any], torch.Tensor] = {}

        def _get_flat_buf(numel: int, dtype: torch.dtype, device) -> torch.Tensor:
            buf_key = (dtype, device)
            buf = buffers.get(buf_key)
            if buf is None or buf.numel() < numel:
                buf = torch.zeros(numel, dtype=dtype, device=device)
                buffers[buf_key] = buf
            return buf

        with torch.inference_mode():
            for group_idx, (linear, targets) in enumerate(groups.values()):
                lid = id(linear)
                pending = [t for t in targets if (lid, t['key'], max_m) not in tuned_keys]
                if not pending:
                    continue
                if multi_group:
                    dev_obj = getattr(linear, 'device', None)
                    dev_idx = getattr(dev_obj, 'index', None)
                    suffix = f'.dev{dev_idx}' if dev_idx is not None else f'.g{group_idx}'
                else:
                    suffix = ''
                grp_import = f'{import_path}{suffix}' if import_path else None
                grp_export = f'{export_path}{suffix}' if export_path else None
                if grp_import and os.path.isfile(grp_import):
                    try:
                        n_imported = linear.import_records(grp_import)
                    except Exception as e:
                        logger.warning('Failed to import TurboMind GEMM tuning cache %s: %s', grp_import, e)
                        n_imported = 0
                    if n_imported > 0:
                        linear.set_measure(False)
                        imported_any = True
                        for t in pending:
                            tuned_keys.add((lid, t['key'], max_m))
                        if rank == 0:
                            logger.info('Imported %d TurboMind GEMM tuning records from %s.', n_imported, grp_import)
                        continue

                tuned_any = True
                device = getattr(linear, 'device', None)
                if device is None:
                    device = getattr(self, 'device', 'cuda')

                max_numel_by_dtype: dict[torch.dtype, int] = {}
                for target in pending:
                    dtype = target['dtype']
                    k = int(target['k'])
                    if target['kind'] == 'moe' and not target['indexed']:
                        top_k = int(target['top_k'])
                        max_rows = max((m * top_k for m in buckets if m * top_k <= max_slots_cap), default=0)
                    else:
                        max_rows = max(buckets)
                    needed = max_rows * k
                    if needed > max_numel_by_dtype.get(dtype, 0):
                        max_numel_by_dtype[dtype] = needed
                for dtype, needed in max_numel_by_dtype.items():
                    if needed > 0:
                        try:
                            _get_flat_buf(needed, dtype, device)
                        except Exception as e:
                            logger.warning('Failed to pre-allocate TurboMind tune buffer (%s, %d): %s',
                                           dtype, needed, e)

                for target in pending:
                    kind = target['kind']
                    weight = target['weight']
                    k = int(target['k'])
                    dtype = target['dtype']
                    if kind == 'dense':
                        for m in buckets:
                            try:
                                x = _get_flat_buf(m * k, dtype, device)[:m * k].view(m, k)
                                linear.tune(x, weight)
                            except Exception as e:
                                logger.warning('TurboMind GEMM dense tune failed for key=%s m=%d: %s',
                                               target['key'], m, e)
                    elif kind == 'moe':
                        num_e = int(target['num_experts'])
                        top_k = int(target['top_k'])
                        ep = max(1, int(target.get('ep', 1)))
                        indexed = bool(target['indexed'])
                        if num_e <= 0 or top_k <= 0:
                            continue
                        for m in buckets:
                            slots = m * top_k
                            if not indexed and slots > max_slots_cap:
                                continue
                            eff_slots = max(1, (slots + ep - 1) // ep) if ep > 1 else slots
                            try:
                                offsets = torch.tensor(
                                    [(e * eff_slots) // num_e for e in range(num_e + 1)],
                                    dtype=torch.int32,
                                    device=device,
                                )
                                if indexed:
                                    x = _get_flat_buf(m * k, dtype, device)[:m * k].view(m, k)
                                    indices = torch.arange(slots, dtype=torch.int32, device=device) % m
                                    linear.tune(x, weight, offsets=offsets, indices=indices)
                                else:
                                    x = _get_flat_buf(slots * k, dtype, device)[:slots * k].view(slots, k)
                                    linear.tune(x, weight, offsets=offsets)
                            except Exception as e:
                                logger.warning('TurboMind GEMM MoE tune failed for key=%s m=%d: %s',
                                               target['key'], m, e)
                    else:
                        logger.warning('Ignoring unknown TurboMind tune target kind=%r', kind)

                for t in pending:
                    tuned_keys.add((lid, t['key'], max_m))
                linear.set_measure(False)
                if grp_export and rank == 0:
                    tmp_path = f'{grp_export}.tmp.{os.getpid()}'
                    try:
                        parent = os.path.dirname(grp_export)
                        if parent:
                            os.makedirs(parent, exist_ok=True)
                        n_exported = linear.export_records(tmp_path)
                        os.replace(tmp_path, grp_export)
                        logger.info('Exported %d TurboMind GEMM tuning records to %s.', n_exported, grp_export)
                    except Exception as e:
                        logger.warning('Failed to export TurboMind GEMM tuning cache %s: %s', grp_export, e)
                        if os.path.exists(tmp_path):
                            try:
                                os.unlink(tmp_path)
                            except OSError:
                                pass

        if tuned_any or imported_any:
            for impl in impls:
                clear_fn = getattr(impl, 'clear_exec_plan_cache', None)
                if callable(clear_fn):
                    clear_fn()
        buffers.clear()
        if tuned_any:
            stream = getattr(self, 'stream', None)
            if stream is not None and callable(getattr(stream, 'synchronize', None)):
                stream.synchronize()
            else:
                torch.cuda.synchronize()
            if rank == 0:
                logger.info('TurboMind GEMM autotuning completed (%d unique shapes) in %.2f seconds.',
                            len(unique_targets), time.perf_counter() - start)

    def _release_tm_cpu_weights(self) -> int:
        """Release CPU-resident TurboMind source weights after GPU packing.

        Returns the count of modules released. Performs zero synchronization
        when kept via env, while sleeping, or when no module holds CPU-resident
        source weights.
        """
        if _envs.tm_keep_cpu_weights() or getattr(getattr(self, 'state', None), 'is_sleeping', False):
            return 0
        candidates = []
        seen: set[int] = set()
        for target in self._tm_target_models():
            modules_fn = getattr(target, 'modules', None)
            if modules_fn is None:
                continue
            for mod in modules_fn():
                mid = id(mod)
                if mid in seen:
                    continue
                if callable(getattr(mod, 'release_cpu_weights', None)) and getattr(mod, 'cpu_resident', False):
                    seen.add(mid)
                    candidates.append(mod)
        if not candidates:
            return 0
        torch.cuda.synchronize()
        released = 0
        for mod in candidates:
            if mod.release_cpu_weights():
                released += 1
        if released:
            self._tm_cpu_weights_released = True
            if getattr(self, 'rank', 0) == 0:
                logger.info('Released CPU-resident source weights for %d TurboMind modules.', released)
        return released

    @staticmethod
    def _tm_sleep_modules(targets):
        """Return modules exposing a TurboMind ``sleep_release`` hook."""
        modules = []
        for target in targets:
            modules_fn = getattr(target, 'modules', None)
            if modules_fn is None:
                continue
            for mod in modules_fn():
                if getattr(mod, 'sleep_release', None) is not None:
                    modules.append(mod)
        return modules

    @staticmethod
    def _has_published_tm_weight(mod) -> bool:
        """Return whether a TM module may still own a live native handle."""
        impl = getattr(mod, 'impl', None)
        if impl is None:
            return True
        return bool(getattr(impl, '_published', False) or getattr(impl, '_weight', None) is not None)

    @staticmethod
    def _call_sleep_release(hook, level: int, retire_sync: bool):
        """Invoke ``sleep_release`` passing ``retire_sync`` when accepted."""
        params = inspect.signature(hook).parameters
        if 'retire_sync' in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            hook(level, retire_sync=retire_sync)
        else:
            hook(level)

    @staticmethod
    def _has_meta_tm_source(mod) -> bool:
        """Return True if a TM module's source parameters are all released to meta."""
        named_params = getattr(mod, 'named_parameters', None)
        if named_params is None:
            return False
        saw_source = False
        for name, param in named_params():
            if param is None or name == 'bias' or name.endswith('.bias'):
                continue
            saw_source = True
            if not getattr(param, 'is_meta', False):
                return False
        return saw_source

    def _tm_sleep_release(self, level: int, *, skip_meta_sources: bool = False):
        """Release TurboMind packing resources before the model moves.

        Level 1 retains host packing buffers for wakeup. Level 2 rebuilds the model and therefore releases them with the
        packed native handles.
        """
        model = self.patched_model.get_model() if self.patched_model is not None else None
        spec_model = self.spec_agent.get_model()
        mods = self._tm_sleep_modules(filter(None, [model, spec_model]))
        if skip_meta_sources:
            mods = [m for m in mods if not self._has_meta_tm_source(m)]
        if not mods:
            return
        if any(self._has_published_tm_weight(mod) for mod in mods):
            torch.cuda.synchronize()
        for mod in mods:
            self._call_sleep_release(mod.sleep_release, level, retire_sync=False)

    def _tm_sleep_wakeup(self):
        """Restore and re-pack TurboMind weights after the model is back."""
        model = self.patched_model.get_model()
        spec_model = self.spec_agent.get_model()
        for target in filter(None, [model, spec_model]):
            for mod in target.modules():
                hook = getattr(mod, 'sleep_wakeup', None)
                if hook is not None:
                    hook()

    @torch.inference_mode()
    async def sleep(self, level: int = 1):
        """Sleep."""
        if self.memdecode_agent is not None:
            raise NotImplementedError('MemDecode sleep/wakeup is not supported yet.')
        if level == 1 and getattr(self, '_tm_cpu_weights_released', False):
            raise RuntimeError(
                'Level-1 sleep requires CPU-resident TurboMind weights; '
                'set LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1 before loading.'
            )
        self.state.is_sleeping = True
        if self.dist_config.dp > 1:
            await self.state.to_sleep.wait()
        # PyTorch's ``@torch.inference_mode()`` decorator wraps coroutine
        # creation rather than execution; enter the context explicitly after
        # ``await`` so inference mode is active during offload without leaking
        # across concurrent event-loop tasks.
        with torch.inference_mode():
            device = 'cpu' if level == 1 else 'meta'
            # Stop producers of GPU work and wait for queued work before closing the
            # connector threads that still reference registered cache addresses.
            self.shutdown_kv_connector()
            self._close_pd_runtime()
            self._advance_rl_store_weight_version(reason='sleep')
            self.cache_engine = None
            self.pd_runtime = None
            self.state_cache_engine = None
            self.reset_graph_runner()
            self._tm_sleep_release(level)
            model = self.patched_model.get_model()
            model.to(device=device, non_blocking=True)

            spec_model = self.spec_agent.get_model()
            if spec_model is not None:
                self.spec_agent.cache_engine = None
                spec_model.to(device=device, non_blocking=True)

            torch.cuda.synchronize()
            mega_moe = getattr(model, 'mega_moe', None)
            if mega_moe is not None:
                mega_moe.release_workspaces()
            self.reset_runtime_state()
            # force clean _update_params_ipc tensor and event after all gpu jobs done
            self._update_params_ipc_tensor = None
            self._update_params_ipc_event = None
            torch.cuda.empty_cache()
            self.state.to_sleep.clear()

    def _rebuild_models_after_level2_sleep(self):
        """Rebuild models, cache bindings, and graph runners in that order."""
        expected_block_nbytes = self._cache_plan_block_nbytes
        old_empty_init = self.misc_config.empty_init
        self.misc_config.empty_init = True
        try:
            self.build_model()
            target_nbytes, spec_nbytes, *_ = self.build_cache_plans(
                self.cache_config,
                self.spec_agent.cache_config,
            )
            actual_block_nbytes = (target_nbytes, spec_nbytes)
            if actual_block_nbytes != expected_block_nbytes:
                raise RuntimeError(
                    'Level-2 wakeup rebuilt cache plans with different logical-block sizes: '
                    f'expected target/draft {expected_block_nbytes}, got {actual_block_nbytes}.')
            self.build_graph_runner()
        finally:
            self.misc_config.empty_init = old_empty_init

    @torch.inference_mode()
    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        if self.memdecode_agent is not None:
            raise NotImplementedError('MemDecode sleep/wakeup is not supported yet.')
        if tags is None:
            tags = ['weights', 'kv_cache']

        if 'kv_cache' in tags and getattr(self, '_rl_store_needs_shared_commit', False):
            raise RuntimeError('Shared RL Store KV wakeup requires a successful full IPC weight commit')

        if 'weights' in tags:
            device = next(self.patched_model.get_model().parameters()).device
            assert device.type in ['cpu', 'meta']
            spec_model =  self.spec_agent.get_model()

            if device.type == 'cpu':
                self.patched_model.get_model().to(torch.cuda.current_device())
                if spec_model is not None:
                    spec_model.to(torch.cuda.current_device())
                self._tm_sleep_wakeup()
            else:
                # user should update weights after wakeup
                self._tm_cpu_weights_released = False
                self._rebuild_models_after_level2_sleep()

        if 'kv_cache' in tags:
            mega_moe = getattr(self.patched_model.get_model(), 'mega_moe', None)
            if mega_moe is not None:
                mega_moe.restore_workspaces()
            self.build_cache_engine()
            self.warmup()
            self.state.is_sleeping = False
            # wake up signal
            if self.dist_config.dp > 1:
                self.state.to_wakeup.set()

    def release(self):
        """release."""
        self._shutdown_kv_connector()
        self._close_pd_runtime()
        self.reset_graph_runner()
        if self._checkpoint_engine_zmq_ctx is not None:
            self._checkpoint_engine_zmq_ctx.destroy(linger=0)
            self._checkpoint_engine_zmq_ctx = None
        if self.memdecode_agent is not None:
            self.memdecode_agent.release()
        self.patched_model = None
        self.cache_engine = None
        self.pd_runtime = None
        self.block_cache_plan = None
        self.state_cache_engine = None
        self.spec_agent.cache_engine = None
        self.compact_state_plan = None
        self.ssm_state_cursor = None
        if self.cache_config.compact_state_capacity is not None:
            self.step_inputs = None
        torch.cuda.empty_cache()
