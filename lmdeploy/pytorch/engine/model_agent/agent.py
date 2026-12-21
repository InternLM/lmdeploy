# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import hashlib
import importlib
import itertools
import json
import logging
import os
import time
from collections import deque
from collections.abc import Iterable, Mapping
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
import zmq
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
from lmdeploy.pytorch.engine.weight_update import WeightUpdateRejected
from lmdeploy.pytorch.kv_connector import KVConnectorOutput, KVConnectorRole, build_kv_connector
from lmdeploy.pytorch.memdecode import build_memdecode_agent
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, step_ctx_manager
from lmdeploy.pytorch.models.patch import BuildModelContext, add_adapters, build_patched_model, update_custom_module_map
from lmdeploy.pytorch.spec_decode import build_spec_agent
from lmdeploy.pytorch.spec_decode.packed_verification import PackedBatch
from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod, ProposalWarmupPlan
from lmdeploy.pytorch.strategies import build_strategy_factory
from lmdeploy.pytorch.strategies.base.model_agent import ExtraInputs, ExtraOutputs, StoppingCriteria
from lmdeploy.pytorch.utils import get_gpu_memory, monkey_patch_hf_modules_cache, wait_for_async_tasks
from lmdeploy.pytorch.weight_loader.model_weight_loader import (
    ModelWeightLoader,
    finalize_ct_weights,
    finalize_gptq_weights,
    get_load_weight_calls,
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
from lmdeploy.utils import (
    FlattenedTensorBucket,
    FlattenedTensorMetadata,
    get_logger,
    get_runai_model_uri,
    init_custom_process_group,
)

from .dp_utils import DistGatherScalar, DPForwardMeta, GatheredDPForwardMeta
from .inputs_maker import build_inputs_maker
from .kv_connector import finish_kv_connector_step, start_kv_connector_save, start_kv_connector_step
from .profiler import AgentProfiler
from .scoring import compute_input_ce_loss

logger = get_logger('lmdeploy')

_H2D_TRANSFER_KEY = '_h2d_transfer'
_H2D_INPUT_KEYS = ('inputs', 'delta', 'cache_inputs', 'sampling_inputs', 'stopping_criteria', 'extra_inputs')
_MTP_CACHE_PREFIX = 'mtp.'


class _CheckpointReplyMonitor:
    """Observe CE bucket acknowledgments without changing its ZMQ handshake."""

    def __init__(self, context):
        """Scope errors to this one update, not the reusable worker context."""
        self.context = context
        self.error = None

    def socket(self, socket_type):
        """Keep the first error even if the parameter server ignores the last
        reply."""
        monitor = self

        class ReplySocket(zmq.Socket):
            """CE acknowledges success with empty bytes and failure with a
            traceback."""

            def send(self, data, *args, **kwargs):
                """Forward the reply, including failures before the load
                callback."""
                if data and monitor.error is None:
                    monitor.error = bytes(data).decode(errors='replace')
                return super().send(data, *args, **kwargs)

        return self.context.socket(socket_type, socket_class=ReplySocket)


def _should_reload_engram_on_wakeup() -> bool:
    """Return whether level-2 wakeup should reload external weights (e.g.
    Engram tables)."""
    if getenv('LMDEPLOY_ENGRAM_RELOAD_ON_WAKEUP') is not None:
        return _envs.env_to_bool('LMDEPLOY_ENGRAM_RELOAD_ON_WAKEUP', True)
    return bool(_envs.engram_reload_on_wakeup)


def _should_load_engram_on_empty_init() -> bool:
    """Return whether ``empty_init=True`` startup should pre-load external
    weights (e.g. Engram tables)."""
    if getenv('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT') is not None:
        return _envs.env_to_bool('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', True)
    return bool(_envs.engram_load_on_empty_init)


def _has_external_weights_source(model_path: str | None, runai_uri: str | None) -> bool:
    """Return whether ``model_path`` / ``runai_uri`` provides checkpoint shards
    for external weight loading."""
    if runai_uri:
        return True
    if not model_path or not os.path.isdir(model_path):
        return False
    if os.path.isfile(os.path.join(model_path, 'model.safetensors.index.json')):
        return True
    if os.path.isfile(os.path.join(model_path, 'model.safetensors')):
        return True
    try:
        return any(name.endswith('.safetensors') for name in os.listdir(model_path))
    except OSError:
        return False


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

    @torch.inference_mode()
    def mask_invalid_(self, invalid: torch.Tensor):
        """Exclude a complete sampled row, including its top-k alternatives."""
        self.indices.masked_fill_(invalid[:, None], -1)
        self.vals.masked_fill_(invalid[:, None], -float('inf'))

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
    pd_forward_id: int | None = None
    verified_lengths: torch.Tensor | None = None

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


def _split_state_save_plan(
    cache_inputs: CacheCheckpointInputs | None,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]] | None, tuple[tuple[int, ...], tuple[int, ...]] | None]:
    """Split ``state_save_plan`` into ``(internal_plan, exact_end_plan)``."""
    if cache_inputs is None or cache_inputs.state_save_plan is None:
        return None, None
    end_offsets = cache_inputs.state_save_end_offsets
    if end_offsets is None:
        return None, cache_inputs.state_save_plan
    src_slots, dst_slots = cache_inputs.state_save_plan
    int_src: list[int] = []
    int_dst: list[int] = []
    end_src: list[int] = []
    end_dst: list[int] = []
    for src, dst, tail in zip(src_slots, dst_slots, end_offsets):
        if tail > 0:
            int_src.append(src)
            int_dst.append(dst)
        else:
            end_src.append(src)
            end_dst.append(dst)
    internal_plan = (tuple(int_src), tuple(int_dst)) if int_src else None
    exact_end_plan = (tuple(end_src), tuple(end_dst)) if end_src else None
    return internal_plan, exact_end_plan


def _restore_cache_checkpoint(inputs: ModelInputs, cache_inputs: CacheCheckpointInputs | None,
                              cache_engine: CacheEngine, state_cache_engine: StateCacheEngine) -> None:
    """Restore one-forward KV and state checkpoints before model execution."""
    if cache_inputs is None or inputs.is_dummy:
        return

    if cache_inputs.kv_restore_plan is not None:
        cache_engine.copy_logical_blocks(cache_inputs.kv_restore_plan)
    if state_cache_engine is not None and cache_inputs.state_restore_plan is not None:
        state_cache_engine.copy_slots(*cache_inputs.state_restore_plan, checkpoint_only=True)
    # Pre-seed strictly internal checkpoint destination slots from each sequence's
    # live slot (after any prefix-cache restore) so < start state is inherited.
    internal_plan, _ = _split_state_save_plan(cache_inputs)
    if state_cache_engine is not None and internal_plan is not None:
        state_cache_engine.copy_slots(*internal_plan, checkpoint_only=True)


def _save_cache_checkpoint(inputs: ModelInputs, cache_inputs: CacheCheckpointInputs | None,
                           cache_engine: CacheEngine, state_cache_engine: StateCacheEngine) -> None:
    """Save one-forward KV and state checkpoints after model execution."""
    if cache_inputs is None or inputs.is_dummy:
        return

    if cache_inputs.kv_save_plan is not None:
        cache_engine.copy_logical_blocks(cache_inputs.kv_save_plan)
    _, exact_end_plan = _split_state_save_plan(cache_inputs)
    if state_cache_engine is not None and exact_end_plan is not None:
        state_cache_engine.copy_slots(*exact_end_plan, checkpoint_only=True)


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
    require_all_logits: bool = False,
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
            require_all_logits=require_all_logits,
        )

        # Attach operator-owned block caches and configured state caches.
        context.block_caches = cache_engine.block_caches
        context.named_state_caches = state_cache_engine.named_state_caches
        hot = getattr(state_cache_engine, 'hot_swa', None)
        if hot is not None and not inputs.is_decoding and not inputs.is_dummy:
            context.swa_replica_buf = hot.replica_buf
            if cache_inputs is not None:
                hot.wait_replica_d2h(cache_inputs.hot_swa_write_slots, stream)
                if cache_inputs.hot_swa_restore_plan:
                    from lmdeploy.pytorch.consts import V41_WINDOW_KV_CACHE_NAME
                    restores = cache_inputs.hot_swa_restore_plan
                    hot.restore_to_ring(restores, context.named_state_caches[V41_WINDOW_KV_CACHE_NAME], stream,
                                        also_seed_replica=cache_inputs.hot_swa_seed_plan)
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
            if hot is not None and cache_inputs is not None and not inputs.is_dummy and not inputs.is_decoding:
                hot.commit_replica(cache_inputs.hot_swa_commit_plan, stream)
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


@dataclass(frozen=True)
class _WarmupPlan:
    """Ordered inputs for the target and draft warmup loops."""

    dp: int
    skip_warmup: bool
    piecewise: bool
    adaptive: bool
    eager_mode: bool
    moe_backend: str
    custom_decode: bool
    max_batches: int
    prefill_sizes: list[int]
    decode_sizes: list[int]
    decode_variants: tuple[dict, ...]
    draft: tuple[list[int], ProposalWarmupPlan | None] | None
    capture_dp_plan: bool = False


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
    # States are keyed by the 'main'/'draft' destination tag: each
    # destination stages and flushes its own stream only. Class-level
    # default so agents built through ``__new__`` (engine test doubles)
    # see ``None`` instead of missing the attribute.
    _ct_normalize_state: dict[str, dict] | None = None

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
        self._dp_plan_graph = None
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
        self._update_params_pending = False
        self._weight_round_aborted = False
        self._weight_update_dirty = False
        self._weights_offloaded = False
        self._pending_offloaded_restore = False
        self._pending_weight_version: str | None = None
        self._engram_mutated_online = False
        self._rl_store_needs_commit = misc_config.empty_init and self._rl_store_versioning_enabled()
        self._checkpoint_engine_zmq_ctx: Any = None
        # ct/gptq staging across one update transaction (buckets until
        # finished). States are keyed by the 'main'/'draft' destination tag:
        # each destination stages and flushes its own stream only.
        self._ct_normalize_state: dict[str, dict] | None = None
        self._gptq_normalize_state: dict[str, dict] | None = None

        # disaggregated weight-update process groups, keyed by group_name
        self._pending_weight_group: str | None = None
        self._pending_weight_group_mutated = False
        self._pending_weight_group_pre_commit = False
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
        self._external_weights_ctx: dict[str, Any] | None = None
        self._in_level2_wakeup_rebuild: bool = False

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

    def _propagate_cache_config_to_model(self) -> None:
        """Forward active cache_config to models that inspect block limits
        before StepContext exists."""
        patched = getattr(self, 'patched_model', None)
        if patched is None:
            return
        target = patched.get_model() if hasattr(patched, 'get_model') else patched
        setter = getattr(target, 'set_cache_config', None)
        if setter is not None:
            setter(self.cache_config)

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
        self._propagate_cache_config_to_model()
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

    def _build_warmup_plan(self, include_draft: bool) -> _WarmupPlan:
        cache = self.cache_config
        backend = getattr(self, 'backend_config', None)
        runner = self.patched_model
        prefill = sorted(runner.get_prefill_warmup_token_sizes(), reverse=True)
        decode = [] if cache.role == EngineRole.Prefill else sorted(runner.get_capture_batch_sizes(), reverse=True)
        adaptive = getattr(self.spec_agent, 'packed_verification', None) is not None
        if adaptive and not decode and cache.role != EngineRole.Prefill:
            decode = sorted({1, cache.max_batches}, reverse=True)
        variants = self._decode_warmup_variants() if decode else ()
        draft = self.spec_agent.get_warmup_plan(cache.max_batches, self.model_config) if include_draft else None
        # Graph selection is collective. Agree on its transport before any
        # participant enters NCCL, including independently started frontends.
        piecewise = getattr(cache, 'dflash2_piecewise', False)
        eager_mode = getattr(backend, 'eager_mode', False)
        moe_backend = getattr(backend, 'moe_backend', 'default')
        group = getattr(self.dist_ctx, 'ep_gpu_group', None) if include_draft else None
        capture_dp_plan = (include_draft and adaptive and piecewise and self.dist_config.dp == 8
                           and moe_backend == 'deepgemm_mega_moe'
                           and getattr(self.spec_agent.packed_verification, 'width', None) == 8
                           and group is not None and dist.get_backend(group) == 'nccl')
        # AV profiles a different set of target shapes in eager mode even
        # when the request buckets and KPool variants are identical.
        return _WarmupPlan(dp=self.dist_config.dp,
                           skip_warmup=_envs.skip_warmup,
                           piecewise=piecewise,
                           adaptive=adaptive,
                           eager_mode=eager_mode,
                           moe_backend=moe_backend,
                           custom_decode=adaptive and getattr(cache, 'cudagraph_capture_batch_sizes', None) is not None,
                           max_batches=cache.max_batches,
                           prefill_sizes=prefill,
                           decode_sizes=decode,
                           decode_variants=variants,
                           draft=draft,
                           capture_dp_plan=capture_dp_plan)

    def _is_dflash2_ep8(self) -> bool:
        from lmdeploy.pytorch.spec_decode.dflash_utils import is_dflash2, is_dflash2_ep8_topology

        return (getattr(self.spec_agent, 'method', None) == 'dflash'
                and is_dflash2_ep8_topology(self.dist_config)
                and is_dflash2(self.spec_agent.model_config.hf_config))

    def _get_warmup_plan(self) -> _WarmupPlan | None:
        """Agree on all EP steps before any rank can skip or start warmup."""
        cfg = self.dist_config
        if not self._is_dflash2_ep8():
            return None if _envs.skip_warmup else self._build_warmup_plan(include_draft=False)

        # Independent DP frontends can disagree. Even a skipped rank or a
        # rank with invalid local sizes must participate in this collective.
        try:
            local = self._build_warmup_plan(include_draft=True)
        except (AssertionError, ValueError, RuntimeError) as exc:
            local = f'{type(exc).__name__}: {exc}'
        plans = [None] * cfg.world_size
        dist.all_gather_object(plans, local, group=self.dist_ctx.cpu_group)
        if isinstance(local, str) or any(plan != local for plan in plans):
            raise RuntimeError('DFlash2 ranks require identical warmup plans (DP, LMDEPLOY_SKIP_WARMUP, max_batches, '
                               f'PCG, AV, eager mode, MoE, prefill, decode and draft). Plans by rank: {plans}')
        # Lazy decode still uses these batch limits and graph sizes on every EP rank.
        if local.skip_warmup:
            return None
        if local.piecewise and not local.prefill_sizes:
            raise RuntimeError('DFlash2 piecewise warmup requires nonempty prefill plans.')
        return local

    def _warmup_prefill(self, token_sizes: list[int] | None = None) -> None:
        """Warm the prefill shapes requested by the active graph runner."""
        patched_model = getattr(self, 'patched_model', None)
        target_model = patched_model
        if patched_model is not None and callable(getattr(patched_model, 'get_model', None)):
            try:
                target_model = patched_model.get_model()
            except AttributeError:
                target_model = None
        warmup_kernels = getattr(target_model, 'warmup_kernels', None)
        if callable(warmup_kernels):
            warmup_kernels(torch.device('cuda') if torch.cuda.is_available() else None)
        if token_sizes is None:
            token_sizes = sorted(self.patched_model.get_prefill_warmup_token_sizes(), reverse=True)
        dflash2_piecewise = getattr(self.cache_config, 'dflash2_piecewise', False)
        if token_sizes:
            # Large eager warmups leave cached segments that a new private
            # pool cannot reclaim during capture. Trim between synchronized
            # plans as the descending token budget halves.
            trim_at = token_sizes[0] // 2
            with prefill_preparation_scope():
                for num_tokens in tqdm(token_sizes, desc='Warming up prefill', disable=self.rank != 0):
                    if dflash2_piecewise and num_tokens <= trim_at:
                        torch.cuda.empty_cache()
                        trim_at = num_tokens // 2
                    inputs = self._make_prefill_warmup_inputs(1, num_tokens)
                    if self.dist_config.dp > 1 and (dflash2_piecewise
                                                   or self.backend_config.moe_backend == 'deepgemm_mega_moe'):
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
            get_extra_shapes = getattr(target_model, 'get_extra_prefill_warmup_shapes', None)
            if callable(get_extra_shapes):
                for extra_bs, extra_q in get_extra_shapes(self.cache_config):
                    extra_inputs = self._make_prefill_warmup_inputs(extra_bs, extra_q)
                    if self.dist_config.dp > 1:
                        num_tokens = extra_inputs.input_ids.numel()
                        extra_inputs.build_dp_meta([num_tokens] * self.dist_config.world_size)
                        extra_inputs.dp_meta.dp_is_decoding = False
                    logger.debug('Warmup extra prefill batch=%d q_len=%d start.', extra_bs, extra_q)
                    self._forward_impl(extra_inputs)
                    torch.cuda.synchronize()
                    logger.debug('Warmup extra prefill batch=%d q_len=%d done.', extra_bs, extra_q)

    def _decode_warmup_variants(self):
        runner = self.patched_model
        backend = getattr(runner, 'backend_config', None)
        if (getattr(self.spec_agent, 'packed_verification', None) is not None
                and backend is not None
                and backend.device_type == 'cuda' and backend.eager_mode):
            # Eager GLM still has two KPool paths even without graph capture.
            variants = getattr(runner.get_model(), 'get_decode_warmup_variants', None)
            if variants is not None:
                return variants()
        return runner.get_decode_warmup_variants()

    def warmup(self):
        """warmup."""
        packed = getattr(self.spec_agent, 'packed_verification', None)
        plan = self._get_warmup_plan()
        if plan is None:
            if packed is not None:
                raise ValueError('Adaptive verification needs warmup measurements. Set LMDEPLOY_SKIP_WARMUP=0.')
            if self.rank == 0:
                logger.warning('Engine warmup is skipped. Set LMDEPLOY_SKIP_WARMUP=0 to enable warmup.')
            return
        warmup_start = time.perf_counter()
        if self.rank == 0:
            logger.info('Starting engine warmup. This may take a while...')

        with self.all_context(), torch.cuda.stream(self.stream):
            world_size = self.dist_config.world_size
            dp = self.dist_config.dp

            if dp > 1:
                # make sure warmup started together
                group = self.dist_ctx.cpu_group
                dist.barrier(group=group)

            self._warmup_prefill(plan.prefill_sizes)

            # warmup decoding(with cuda graph)
            if packed is not None:
                packed.warmup_target(self, plan.decode_sizes)
            for num_tokens in tqdm(plan.decode_sizes, desc='Warming up decoding', disable=self.rank != 0):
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
                for overrides in plan.decode_variants:
                    if packed is not None and packed.graphs:
                        packed.warmup_native(self, inputs, overrides)
                    else:
                        self._forward_impl(inputs, decode_warmup_kwargs=overrides)
                torch.cuda.synchronize()
                logger.debug(f'Warmup decoding num_tokens={num_tokens} done.')

            # warmup draft model
            self.spec_agent.warmup(plan.max_batches, self.model_config, plan.draft)
            if packed is not None:
                packed.finish_warmup(self)
                if plan.capture_dp_plan:
                    from lmdeploy.pytorch.backends.cuda.graph_runner.dp_plan import DPPlanGraph
                    # K=7 has up to nine forward and five fixed AV fields.
                    # Per request there is one mixed and up to two graph votes.
                    self._dp_plan_graph = DPPlanGraph(self.dist_ctx.ep_gpu_group, 14 + 3 * plan.max_batches)
                    logger.info('Captured DP8 DFlash2 AV graph selection on the EP group.')
                if self.need_output:
                    logger.info('DFlash2 Adaptive Verification: fixed D=%d, packed graph sizes=%s.',
                                packed.width - 1, packed.graphs)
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

        # Speculative execution consumes hidden states internally. A prompt
        # scoring request independently sets swa_force_exact on the host.
        internal_spec = (getattr(getattr(self, 'cache_config', None), 'bounded_swa', False)
                         and not inputs.swa_force_exact and self.spec_agent.is_enabled())
        ret = await self.async_forward(
            inputs,
            cache_inputs=cache_inputs,
            require_all_logits=(return_logits and not internal_spec) or memdecode_agent is not None,
        )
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
    async def _prepare_dp_v1(self, inputs: ModelInputs,
                             verification: PackedBatch | None = None):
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
        fields = dp_forward_meta.values(
            is_spec_enabled=is_spec_enabled,
            is_microbatch_enabled=is_microbatch_enabled,
            is_block_spec_enabled=is_block_spec_enabled,
        )
        values = fields if verification is None else fields + verification.values()
        plan_graph = getattr(self, '_dp_plan_graph', None)
        if plan_graph is not None:
            gathered = await plan_graph.gather(values)
        else:
            pending = DistGatherScalar(values, world_size, device='cpu', group=self.dist_ctx.cpu_group)
            gathered = (await pending.async_wait()).cpu()
        gathered_meta = GatheredDPForwardMeta.from_values(
            gathered[:, :len(fields)],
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
            if verification is not None and verification.policy.timing is not None:
                verification.policy.timing.previous = None
            return None, is_all_sleeping

        if verification is not None:
            inputs = verification.resolve(inputs, gathered_meta, gathered[:, len(fields):])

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
            if verification is None:
                padding_batch_size = self.spec_agent.get_padding_batch_size(max(all_num_tokens))
            else:
                padding_batch_size = max(all_batch_sizes) if verification.full_block else max(all_num_tokens)
            meta = self.patched_model.get_meta()
            meta.padding_batch_size = padding_batch_size
            logger.debug(f'padding_batch_size={padding_batch_size}')

        # update if enable_microbatch
        if is_microbatch_enabled:
            inputs.enable_microbatch = gathered_meta.global_enable_microbatch

        # update dp meta
        inputs.build_dp_meta(all_num_tokens)
        if _envs.piecewise_graph_trace and not global_is_decoding:
            inputs.dp_meta.has_active_decode = bool((gathered_meta.is_decoding.bool()
                                                    & ~gathered_meta.is_dummy.bool()).any())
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

        # delta shrinks the retained decoding state of the previous turn; skip
        # when no state exists (a chunked prefill can be aborted before the
        # first merge_prefill, leaving a delta but nothing to reindex).
        if delta is not None and self.step_inputs.model_inputs is not None:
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
                                            extra_inputs: ExtraInputs = None,
                                            packed_plan: PackedBatch | None = None):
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

        # The DP plan graph can exchange the next votes while the draft
        # query runs. Publish only the prior prediction and post-stop caps.
        # The estimator still consumes the new features only in complete().
        early_stop = packed_plan is not None and inputs.is_decoding and not inputs.is_dummy
        if early_stop:
            stopped, stop_pos, stopping_criteria = stopping_criteria.step(
                next_token_ids, sampling_inputs.stop_words, inputs=inputs, extra_inputs=extra_inputs)
            packed_plan.stage_budget(stopping_criteria)

        extra_inputs = await self.spec_agent.async_model_forward(inputs, extra_inputs, sampling_inputs)

        if inputs.is_dummy:
            return inputs, extra_inputs, stopping_criteria, None, next_token_ids, None

        # post broadcast for spec agent
        with self.spec_agent.post_broadcast(extra_inputs, self.dist_ctx, need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        self._commit_mtp_replayssm(inputs, extra_inputs)

        if self.spec_agent.is_enabled():
            logits = None

        if not early_stop:
            stopped, stop_pos, stopping_criteria = stopping_criteria.step(
                next_token_ids, sampling_inputs.stop_words, inputs=inputs, extra_inputs=extra_inputs)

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


    def _commit_swa_decode(self, inputs, extra_inputs, output):
        """Finalize the accepted target state before reading any boundary
        replica."""
        if inputs.is_dummy:
            return
        if not inputs.is_decoding:
            if getattr(inputs, 'is_chunk', False) and not inputs.is_last_chunk:
                return
            # Even a final prefill can stop at its first sampled token. Its
            # first verify may already have been enqueued by the scheduler.
            stopped = torch.zeros_like(inputs.seq_length, dtype=torch.bool)
            if self.need_output:
                if getattr(output, 'stopped', None) is not None:
                    stopped = output.stopped.reshape_as(stopped).bool().contiguous()
                elif getattr(output, 'stop_pos', None) is not None:
                    stopped = output.stop_pos.reshape_as(stopped) >= 0
            if self.dist_config.attn_tp > 1:
                group = self.dist_ctx.attn_tp_group.gpu_group
                dist.broadcast(stopped, src=dist.get_global_rank(group, 0), group=group)
            if extra_inputs is not None:
                extra_inputs.swa_stopped = stopped
            return
        hot = self.state_cache_engine.hot_swa
        rejected = getattr(extra_inputs, 'num_rejected_tokens', None)
        accepted = inputs.seq_length
        if rejected is not None:
            # AV can pack a shorter physical row. Rejections are counted
            # against the logical verify width, including the bonus token.
            spec = getattr(self, 'spec_agent', None)
            width = spec.num_spec_tokens + 1 if spec is not None and spec.is_enabled() else accepted
            accepted = (width - rejected.reshape_as(accepted)).clamp_min(0).to(inputs.seq_length.dtype)
            # Rejection counts use the logical AV width. Only physically
            # verified rows can advance rollback, sampling or replica state.
            accepted = torch.minimum(accepted, inputs.seq_length)
            stopped = torch.zeros_like(accepted, dtype=torch.bool)
            if self.need_output and getattr(output, 'stop_pos', None) is not None:
                stop = output.stop_pos.reshape_as(accepted).to(accepted.dtype)
                stopped = stop >= 0
                accepted = torch.where(stopped, torch.minimum(accepted, stop + 1), accepted)
            if self.dist_config.attn_tp > 1:
                group = self.dist_ctx.attn_tp_group.gpu_group
                decision = torch.stack((accepted, stopped.to(accepted.dtype)))
                dist.broadcast(decision, src=dist.get_global_rank(group, 0), group=group)
                accepted, stopped = decision[0], decision[1].bool()
            inactive = (inputs.state_offsets.reshape_as(accepted) < 0) | (inputs.seq_length <= 0)
            stopped = stopped | inactive
            accepted = accepted.masked_fill(inactive, 0)
            extra_inputs.effective_accepted = accepted
            if self.need_output and getattr(output, 'next_token_ids', None) is not None:
                tokens = output.next_token_ids.reshape(accepted.numel(), -1)
                positions = torch.arange(tokens.size(1), device=tokens.device)
                output.next_token_ids = tokens.masked_fill(positions >= accepted[:, None], -1).view_as(
                    output.next_token_ids)
            extra_inputs.swa_stopped = stopped
            target = self.patched_model
            if hasattr(target, 'get_model'):
                target = target.get_model()
            commit = getattr(target, 'commit_spec_state', None)
            if commit is not None:
                commit(self.state_cache_engine.named_state_caches, inputs.state_offsets,
                       inputs.history_lengths, inputs.seq_length, accepted)
        if hot is not None and getattr(inputs, 'may_cross_swa_boundary', True):
            from lmdeploy.pytorch.consts import V41_WINDOW_KV_CACHE_NAME
            window = self.state_cache_engine.named_state_caches[V41_WINDOW_KV_CACHE_NAME]
            hot.capture_decode(window, inputs.state_offsets, inputs.history_lengths, accepted, self.stream)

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
        pd_forward_id = cache_inputs.pd_forward_id if cache_inputs is not None else None
        if ssm_state_access_id is not None and inputs is None and delta is None:
            raise ValueError('Compact access completion requires model work, not a connector-only step.')
        if getattr(cache_inputs, 'hot_swa_flush_plan', None):
            self.state_cache_engine.hot_swa.commit_replica(cache_inputs.hot_swa_flush_plan, self.stream)
            if inputs is None and delta is None and kv_connector_metadata is None:
                if self.need_output:
                    self._push_output(BatchedOutputs.connector_only(None))
                return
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
            # Propagate the batch maximum for callers that bypass scheduler metadata.
            cache = getattr(self, 'cache_config', None)
            if getattr(cache, 'bounded_swa', False) and getattr(sampling_inputs, 'max_num_logprobs', -1) >= 0:
                from lmdeploy.pytorch.configurations.deepseek_v41 import exact_swa_on_logprobs
                if exact_swa_on_logprobs(cache):
                    inputs.swa_force_exact = True
            inputs = self._prepare_inputs_prefill(
                inputs,
                delta,
            )
        if ssm_state_access_id is not None:
            if inputs.is_dummy or inputs.ssm_state_meta is None:
                raise ValueError('Compact access identity requires real compact model inputs.')
        elif not inputs.is_dummy and inputs.ssm_state_meta is not None:
            raise ValueError('Compact model work requires an owner access identity on every dispatch.')

        plan = None
        if getattr(self.spec_agent, 'packed_verification', None) is not None:
            plan, inputs = await self.spec_agent.prepare_verification(
                self, inputs, extra_inputs, stopping_criteria, delta, sampling_inputs)

        if dp > 1:
            # Resolve the per-replica budgets in the existing metadata gather.
            if plan is None:
                inputs, is_all_sleeping = await self._prepare_dp_v1(inputs)
            else:
                inputs, is_all_sleeping = await self._prepare_dp_v1(inputs, plan)
            # skip dummy forward.
            if inputs is None:
                start_kv_connector_save(self.kv_connector, connector_step)
                connector_output = finish_kv_connector_step(self.kv_connector, connector_step)
                if connector_output is not None:
                    self._push_output(BatchedOutputs.connector_only(connector_output))
                if is_all_sleeping:
                    if (step_idle := getattr(self, '_step_idle', None)) is not None:
                        step_idle.set()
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

        plan_graph = getattr(self, '_dp_plan_graph', None)
        if plan_graph is not None:
            plan_graph.after_target()
        if plan is not None:
            inputs = plan.restore(inputs, output)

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
            if (self.need_output or connector_output is not None or ssm_state_access_id is not None
                    or pd_forward_id is not None):
                output.kv_connector_output = connector_output
                output.ssm_state_access_id = ssm_state_access_id
                output.pd_forward_id = pd_forward_id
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
                    packed_plan=plan if plan_graph is not None else None,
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

        if getattr(getattr(self, 'cache_config', None), 'swa_alignment', 0):
            self._commit_swa_decode(inputs, extra_inputs, batched_output)

        if plan is not None:
            plan.complete(extra_inputs, batched_output, stopping_criteria)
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
        if batched_output is None and (connector_output is not None or ssm_state_access_id is not None or pd_export
                                       or pd_forward_id is not None):
            batched_output = BatchedOutputs(next_token_ids=None, stopped=None)
        if batched_output is not None:
            batched_output.kv_connector_output = connector_output
            batched_output.ssm_state_access_id = ssm_state_access_id
            batched_output.pd_forward_id = pd_forward_id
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
        elif self.cache_config.role != EngineRole.Prefill and getattr(inputs, 'merge_into_decode', True):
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
            self._step_idle = asyncio.Event()
            self._step_idle.set()

            while True:
                forward_inputs = await input_maker.get()
                self._step_idle.clear()
                try:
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
                finally:
                    self._step_idle.set()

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
        any_rank_r3 = bool(self.misc_config.enable_return_routed_experts or store_routes)
        enable_return_routed_experts = any_rank_r3 and self.need_output

        spec_model_ctx = self.spec_agent.build_model_context()

        moe_backend = self.backend_config.moe_backend
        if moe_backend != 'default':
            hf_cfg = getattr(self.model_config, 'hf_config', None)
            model_types = {
                getattr(hf_cfg, 'model_type', None),
                getattr(getattr(hf_cfg, 'text_config', None), 'model_type', None),
            }
            if not (model_types & {'glm5_next', 'deepseek_v41', 'deepseek_v41_text'}):
                raise ValueError('SM90 MegaMoE is supported for GLM-5.3-Flash and DeepSeek-V4.1 models.')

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
        runai_config = self.backend_config.model_loader_extra_config
        runai_uri = get_runai_model_uri(model_path) if model_path else None
        self._external_weights_ctx = dict(
            model_path=model_path,
            runai_uri=runai_uri,
            runai_config=runai_config,
        )
        set_ext = getattr(patched_model, 'set_external_weights_context', None)
        if set_ext is not None:
            set_ext(self._external_weights_ctx)
        set_r3 = getattr(patched_model, 'set_global_return_routed_experts', None)
        if set_r3 is not None:
            set_r3(any_rank_r3)
        set_cache_cfg = getattr(patched_model, 'set_cache_config', None)
        if set_cache_cfg is not None:
            set_cache_cfg(self.cache_config)
        logger.debug(msg_with_rank(rank, 'loading weights.'))
        if not self.misc_config.empty_init:
            quant_config = self.model_config.quant_config
            normalize_quant = self._load_normalize()
            normalize_ct = (normalize_quant
                            and getattr(quant_config, 'quant_method', None) == 'compressed-tensors')
            load_model_weights(patched_model,
                               model_path,
                               device=device,
                               runai_config=runai_config,
                               normalize_ct=normalize_ct,
                               normalize_quant=normalize_quant and not normalize_ct,
                               checkpoint_format=self._gptq_checkpoint_format(),
                               sym=self._gptq_is_symmetric())
        elif (
            not getattr(self, '_in_level2_wakeup_rebuild', False)
            and _should_load_engram_on_empty_init()
            and (device is None or torch.device(device).type != 'meta')
            and _has_external_weights_source(model_path, runai_uri)
        ):
            load_ext = getattr(patched_model, 'load_external_weights', None)
            if load_ext is not None:
                load_ext(model_path, runai_uri=runai_uri, device=device, runai_config=runai_config)
        if adapters is not None:
            logger.debug(msg_with_rank(rank, 'loading adapters.'))
            add_adapters(patched_model, adapters, dtype=self.model_config.dtype, device=device)
        self.patched_model = patched_model
        self.build_model_ctx = build_model_ctx

    def _check_dflash2_build(self) -> None:
        """Agree before MegaMoE allocates symmetric EP workspaces."""
        # Ray synchronizes the calibrated budget after model construction.
        # At construction the backend, initial capacities and even the number
        # of allocations must already agree. Include ranks without PCG.
        cache = self.cache_config
        backend = self.backend_config.moe_backend
        local = dict(dp=self.dist_config.dp,
                     moe_backend=backend,
                     max_batches=cache.max_batches,
                     num_spec_tokens=self.spec_agent.num_spec_tokens,
                     piecewise=cache.dflash2_piecewise,
                     prefill_capacity=cache.max_prefill_token_num if backend == 'deepgemm_mega_moe' else None)
        configs = [None] * self.dist_config.world_size
        dist.all_gather_object(configs, local, group=self.dist_ctx.cpu_group)
        if any(peer != local for peer in configs):
            raise RuntimeError(f'DFlash2 EP ranks require identical model build settings. Settings by rank: {configs}')

    def build_model(self):
        """Build model api."""
        with self.all_context():
            if self._is_dflash2_ep8():
                self._check_dflash2_build()
            self._build_model()
            self.spec_agent.build_model(self.misc_config.empty_init,
                                        self.patched_model,
                                        build_model_ctx=self.build_model_ctx)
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
            self._propagate_cache_config_to_model()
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
        if mtp_cache_engine is None or getattr(getattr(self, 'cache_config', None), 'bounded_swa', False):
            return connector_caches

        for name, cache in mtp_cache_engine.connector_kv_caches.items():
            connector_caches[f'{_MTP_CACHE_PREFIX}{name}'] = cache
        return connector_caches

    def _get_connector_cache_schema(self) -> str:
        """Include logical dtypes/rows hidden by packed uint8 transfer
        pools."""
        bounded = getattr(getattr(self, 'cache_config', None), 'bounded_swa', False)
        engines = (self.cache_engine, None if bounded else self.spec_agent.cache_engine)
        schema = dict(
            # R3 is transferred under its own key and is allocated only on the output rank.
            block=[[asdict(spec) for spec in engine.block_cache_plan.tensor_specs if spec.name != 'routed_experts']
                   if engine is not None else None for engine in engines],
            state=[] if bounded else [asdict(spec) for spec in self.model_config.state_cache_specs],
        )
        return json.dumps(schema, sort_keys=True, default=str)

    def _get_connector_kv_head_replica_num(self) -> int:
        """A Flash/DFlash2 Store object contains a rank's *joint* KV rows.

        Target MLA is replicated, but draft GQA heads differ across attention TP ranks. Deduplicating the joint object
        as MLA would lose draft shards. Only the connector's ownership changes; target tensor layouts do not.
        """
        if not self.cache_config.use_mooncake_store:
            return self.model_config.num_replicate_key_value_heads
        from lmdeploy.pytorch.spec_decode.dflash_utils import uses_paired_dflash2_store
        if uses_paired_dflash2_store(self.model_config, self.cache_config, self.spec_agent.specdecode_config):
            return 1
        return self.model_config.num_replicate_key_value_heads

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
        from lmdeploy.pytorch.spec_decode.dflash_utils import uses_paired_dflash2_store
        if uses_paired_dflash2_store(self.model_config, cache, spec):
            contract['paired_layout'] = 'paired-by-attn-rank-v1'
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
                kv_head_replica_num=self._get_connector_kv_head_replica_num(),
            )
            if self.kv_connector is not None:
                self.kv_connector.register_kv_caches(
                    self._get_connector_kv_caches(),
                    state_cache_pools=self.state_cache_engine.connector_state_cache_pools,
                    **({'cache_schema': self._get_connector_cache_schema()}
                       if self.model_config.enable_replayssm or getattr(self.cache_config, 'swa_alignment', 0) else {}),
                    **({'state_cache_schema': schema} if schema is not None else {}),
                    **({'routed_experts_cache': self.cache_engine.routed_experts_cache}
                       if self.cache_engine.routed_experts_cache is not None else {}),
                )

            if self.memdecode_agent is not None:
                self.memdecode_agent.set_cache_config(self.cache_config)
                self.memdecode_agent.build_cache_engine(self.cache_stream)

    def _forward_impl(self, inputs: ModelInputs, cache_inputs: CacheCheckpointInputs | None = None,
                      *, decode_warmup_kwargs: dict | None = None, require_all_logits: bool = False):
        output = model_forward(
            self.patched_model,
            inputs,
            self.model_config,
            self.cache_engine,
            state_cache_engine=self.state_cache_engine,
            stream=self.stream,
            cache_inputs=cache_inputs,
            decode_warmup_kwargs=decode_warmup_kwargs,
            require_all_logits=require_all_logits,
        )
        return output

    async def async_forward(self, inputs: ModelInputs, cache_inputs: CacheCheckpointInputs | None = None,
                            *, require_all_logits: bool = False):
        """Model forward.

        Args:
            inputs (ModelInputs): Persistent model execution inputs.
            cache_inputs (CacheCheckpointInputs | None): One-forward cache
                checkpoint operations.
            require_all_logits (bool): Whether callers consume hidden states
                beyond each sequence's final token.
        """
        output = self._forward_impl(inputs, cache_inputs=cache_inputs, require_all_logits=require_all_logits)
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
            self._dp_plan_graph = None
            self._prev_chunk_output = None
            self._prev_chunk_last_logit = None
            if hasattr(self.patched_model, 'reset'):
                self.patched_model.reset()

            spec_reset = getattr(getattr(self, 'spec_agent', None), 'reset_graph_runner', None)
            if spec_reset is not None:
                spec_reset()
            memdecode_agent = getattr(self, 'memdecode_agent', None)
            if memdecode_agent is not None:
                memdecode_agent.reset_graph_runner()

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

    def _resolve_rl_store_weight_version(self, version: str | None, local_error: str | None) -> str:
        """Agree on a candidate version without publishing it to the Store."""
        vote = (version, local_error)
        votes = [vote] * self.dist_config.world_size
        if self.dist_config.world_size > 1:
            dist.all_gather_object(votes, vote, group=self.dist_ctx.cpu_group)
        for rank, (_, error) in enumerate(votes):
            if error is not None:
                raise RuntimeError(f'RL Store weight update failed on rank {rank}: {error}')
        if any(value != version for value, _ in votes):
            raise ValueError('RL Store final weight versions disagree within the engine')
        if version is None:
            return self._private_store_version()
        if not isinstance(version, str) or not version:
            raise ValueError('RL Store weight_version must be a non-empty string or None')
        return version

    def _private_store_version(self) -> str:
        """Generate one engine-private namespace on rank zero."""
        values = [uuid4().hex if self.dist_ctx.rank == 0 else None]
        if self.dist_config.world_size > 1:
            dist.broadcast_object_list(values, src=0, group=self.dist_ctx.cpu_group)
        return values[0]

    def _advance_rl_store_weight_version(self, reason: str = 'weights', version: str | None = None,
                                         local_error: str | None = None) -> None:
        """Publish only after all ranks have finalized the GPU weights."""
        if not self._rl_store_versioning_enabled():
            return
        if local_error is None:
            self._check_rl_store_weights_update()
        transfer = self.cache_config.kv_transfer_config
        shared = transfer.kv_connector_extra_config.get('rl_share_across_engines', False)
        version = (self._resolve_rl_store_weight_version(version, local_error)
                   if reason == 'weights' else self._private_store_version())
        transfer.kv_connector_extra_config['weight_version'] = version
        # Rotating the namespace on sleep does not finish a partial update.
        if reason == 'weights':
            self._rl_store_needs_commit = False
        elif shared:
            self._rl_store_needs_commit = True
        logger.info('RL Mooncake Store namespace invalidated: reason=%s version=%s', reason, version)

    def _begin_rl_store_weight_update(self):
        """Block KV reuse until the next commit, even for engine-private
        namespaces."""
        self._check_rl_store_weights_update()
        if self._rl_store_versioning_enabled():
            self._rl_store_needs_commit = True
        elif getattr(self.cache_config.kv_transfer_config, 'kv_connector', None) == 'MooncakeStoreConnector':
            raise RuntimeError('Mooncake Store weight updates require rl_weight_versioning=True.')
        hot = getattr(getattr(self, 'state_cache_engine', None), 'hot_swa', None)
        if hot is not None:
            hot.drain_events()

    def _abort_updated_models(self) -> None:
        """Reset in-flight online weight-update state on target and draft
        models after a failure."""
        # Every failure path converges here: discard any ct staging a failed
        # transaction left armed so the next transaction cannot normalize one
        # module from two different checkpoints.
        self._abandon_update_staging()
        self.__dict__.pop('_deferred_engram_embeds', None)
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        if not getattr(self, '_weight_update_mutated', True):
            # Paired loaders or pre-finalize validation may have started an update
            # without writing a parameter; close it cleanly without invalidating.
            for target in filter(None, [model, spec_model]):
                if getattr(target, '_in_online_weight_update', False) is True:
                    abort_upd = getattr(target, 'abort_weight_update', None)
                    if abort_upd is not None:
                        abort_upd(force=False)
            return
        self._weight_round_aborted = True
        self._weight_update_dirty = True
        self._pending_weight_version = None
        self._pending_offloaded_restore = False
        for target in filter(None, [model, spec_model]):
            abort_upd = getattr(target, 'abort_weight_update', None)
            if abort_upd is not None:
                abort_upd()

    def _commit_updated_models(self) -> None:
        """Mark the most recent finalized online weight update as globally
        committed."""
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        for target in filter(None, [model, spec_model]):
            commit_upd = getattr(target, 'commit_weight_update', None)
            if commit_upd is not None:
                commit_upd()
        self._weight_round_aborted = False
        self._weight_update_dirty = False
        self._pending_weight_version = None
        self._pending_offloaded_restore = False
        self._pending_weight_group = None
        self._pending_weight_group_mutated = False
        self._pending_weight_group_pre_commit = False
        self._weight_update_mutated = False

    def has_dirty_weight_update(self) -> bool:
        """Keep failed or unfinished rounds visible across individual bucket
        RPCs."""
        return bool(getattr(self, '_weight_update_dirty', False)
                    or getattr(self, '_weight_round_aborted', False)
                    or getattr(self, '_update_params_pending', False)
                    or getattr(self, '_pending_weight_group', None) is not None
                    or getattr(self, '_pending_weight_version', None) is not None
                    or getattr(self, '_pending_offloaded_restore', False)
                    or getattr(self, '_deferred_engram_embeds', None))

    def _validate_empty_weight_round(self, model):
        """An empty RPC cannot initialize a model or recover an interrupted
        load."""
        error = None
        if (self.has_dirty_weight_update() or getattr(model, '_online_update_aborted', False)
                or getattr(model, '_in_online_weight_update', False)
                or getattr(model, '_uncommitted_online_update', False) or getattr(model, '_load_buffers', None)):
            error = 'Empty weight update cannot complete a dirty or unfinished round'
        elif (not getattr(model, '_weights_materialized', False)
              or not getattr(model, '_has_completed_initial_load', True)
              or getattr(model, '_require_complete_load', False)):
            error = 'Empty weight update cannot initialize an unmaterialized model'
        peer_error = self._gather_first_rank_error(error)
        if peer_error is not None:
            raise RuntimeError(peer_error)

    @staticmethod
    def _model_write_marker(model):
        generation = getattr(model, '_online_write_generation', None)
        if isinstance(generation, int):
            return 'gen', generation
        loader = getattr(type(model), 'load_weights', None)
        if (isinstance(model, torch.nn.Module) and 'load_weights' not in vars(model)
                and getattr(loader, '__module__', '').startswith('lmdeploy.pytorch.models.')):
            return 'loader', get_load_weight_calls()
        return None

    def _load_bucket_weights(self, model, weights):
        """Track partial writes on failure and assume custom loaders write."""
        before = self._model_write_marker(model)
        try:
            # Initial load runs under ``torch.inference_mode()`` and its
            # parameter storages are inference tensors. A hot update can run
            # on a thread without the thread-local mode active, so wrap the
            # loader writes in the same mode explicitly.
            with torch.inference_mode():
                model.load_weights(iter(weights))
        finally:
            if before is None or self._model_write_marker(model) != before:
                self._weight_update_mutated = True
                self._pending_weight_version = None
                self._pending_offloaded_restore = False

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
        """Whether missing GPTQ zero points are valid for the destination."""
        quant_config = self._update_quant_config(tag)
        return quant_config is None or bool(quant_config.get('sym', True))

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
            # alias reused IPC buffers, so shared-state normalization clones
            # staged tensors by default (explicitly via clone_staged=True for
            # GPTQ). _finalize_updated_weights validates the leftovers and
            # resets the states when the update finishes.
            quant_config = self._update_quant_config(tag)
            if getattr(quant_config, 'quant_method', None) == 'compressed-tensors':
                if self._ct_normalize_state is None:
                    self._ct_normalize_state = {}
                ct_state = self._ct_normalize_state.setdefault(tag, new_ct_normalize_state())
                renamed = normalize_ct_weights(weights, ct_state)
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
        if weights:
            self._begin_rl_store_weight_update()
        else:
            self._check_rl_store_weights_update()
        model = self.patched_model.get_model() if self.patched_model is not None else None
        spec_model = self.spec_agent.get_model()
        main_weights, draft_weights = self._split_updated_weights(weights)
        try:
            for target, target_weights, tag in [(model, main_weights, 'main'),
                                                (spec_model, draft_weights, 'draft')]:
                if target is None or not target_weights:
                    continue
                begin_upd = getattr(target, 'begin_weight_update', None)
                if begin_upd is not None:
                    begin_upd()
                renamed = self._renamed_update_weights(target_weights, target, tag)
                logger.info(f'{op_name}: {tag}_num_tensors={len(renamed)}')
                self._load_bucket_weights(target, renamed)
        except Exception:
            self._abort_updated_models()
            raise

    def _has_distributed_error_vote(self) -> bool:
        """Return whether cross-rank CPU error voting is available on this
        worker."""
        dist_cfg = getattr(self, 'dist_config', None)
        dist_ctx = getattr(self, 'dist_ctx', None)
        if (
            dist_cfg is None
            or getattr(dist_cfg, 'world_size', 1) <= 1
            or dist_ctx is None
            or getattr(dist_ctx, 'cpu_group', None) is None
        ):
            return False
        # Store-versioned unit tests may mock dist.all_gather_object without a live process group.
        return self._rl_store_versioning_enabled() or dist.is_initialized()

    def _unfrozen_engram_embed_names(self) -> frozenset[str]:
        """Return the external Engram names that can enter shared table
        collectives."""
        if os.getenv('LMDEPLOY_V41_ENGRAM_FROZEN', '1').strip().lower() in ('0', 'false', 'off', 'no'):
            patched = getattr(self, 'patched_model', None)
            model = patched.get_model() if hasattr(patched, 'get_model') else patched
            return frozenset(getattr(model, '_engram_embed_names', None) or ())
        return frozenset()

    def _stage_deferred_engram_embed(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Validate and stage an unfrozen Engram IPC tensor off GPU HBM."""
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        engram = None
        if model is not None and hasattr(model, 'layers'):
            parts = name.split('.')
            if len(parts) >= 2 and parts[0] == 'layers' and parts[1].isdigit():
                lid = int(parts[1])
                if 0 <= lid < len(model.layers):
                    engram = getattr(model.layers[lid], 'engram', None)
        if engram is not None:
            validate = getattr(engram, '_validate_online_embed_inputs', None)
            if callable(validate):
                validate(name, tensor, need_data=False)
            store = getattr(engram, 'store', None)
            if (
                store is not None
                and getattr(store, 'placement', None) == 'cpu'
                and getattr(store, '_shm_pg', None) is not None
                and getattr(store, '_shm_world_size', 1) > 1
                and getattr(store, '_shm_rank', 0) != 0
            ):
                return torch.empty(1, dtype=tensor.dtype, device='cpu').expand(tensor.shape)
        return tensor.detach().to('cpu', copy=True)

    def _vote_engram_bucket(
        self,
        embeds,
        local_error: str | None,
        *,
        sort_signature: bool = True,
    ) -> str | None:
        """All ranks must agree before any rank enters the Engram process
        group."""
        if local_error is not None:
            signature = None
        else:
            entries = [(name, str(getattr(t, 'dtype', ''))) for name, t in embeds]
            if sort_signature:
                entries.sort()
            signature = tuple(entries)
        vote = (signature, local_error)
        votes = [vote] * self.dist_config.world_size
        dist.all_gather_object(votes, vote, group=self.dist_ctx.cpu_group)
        for rank, (_, error) in enumerate(votes):
            if error is not None:
                return local_error or f'rank {rank}: {error}'
        if any(sig != signature for sig, _ in votes):
            return 'ranks disagree on unfrozen Engram bucket manifest'
        return None

    def _gather_first_rank_error(self, local_error: str | None) -> str | None:
        """Gather per-rank errors across cpu_group before collective graph
        resets."""
        if not self._has_distributed_error_vote():
            return local_error
        pre_dirty = getattr(self, '_pre_update_rl_store_needs_commit', False)
        vote = (getattr(self, '_weight_update_mutated', False), pre_dirty, local_error)
        votes = [vote] * self.dist_config.world_size
        dist.all_gather_object(votes, vote, group=self.dist_ctx.cpu_group)
        # An EP rank may see no local tensors even when another rank wrote.
        self._weight_update_mutated = any(status[0] for status in votes)
        self._pre_update_rl_store_needs_commit = any(status[1] for status in votes)
        if self._weight_update_mutated and self._rl_store_versioning_enabled():
            self._rl_store_needs_commit = True
        for rank, status in enumerate(votes):
            error = status[-1]
            if error is not None:
                return f'rank {rank}: {error}'
        return None

    def _vote_intermediate_bucket(self, local_error: str | None):
        """Fail this RPC on every rank, even if no final marker will follow."""
        peer_error = self._gather_first_rank_error(local_error)
        if peer_error is not None:
            # Both bucket entry points abort their transaction on exception.
            raise RuntimeError(f'Weight update failed on {peer_error}')

    def _prepare_and_validate_updated_modules(self, *, loaded_targets: Iterable[Any] | None = None):
        """Run pure-local begin + pair/completeness validation before cross-
        rank load voting."""
        loaded_ids = {id(t) for t in loaded_targets} if loaded_targets is not None else set()
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        for target in filter(None, [model, spec_model]):
            if id(target) not in loaded_ids:
                begin_upd = getattr(target, 'begin_weight_update', None)
                if begin_upd is not None:
                    begin_upd()
            # Validate transient pairs before the generic two-pass finalizer
            # can refresh (or repack) child modules or run TP collectives.
            validate = getattr(target, 'validate_weight_update', None)
            if validate is not None:
                validate()

    def _finalize_updated_modules(self, *, loaded_targets: Iterable[Any] | None = None):
        """Finalize refreshed target and draft weights before graph reuse."""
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
        self._weight_update_mutated = True
        loaded_ids = {id(t) for t in loaded_targets} if loaded_targets is not None else set()
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        for target in filter(None, [model, spec_model]):
            if id(target) not in loaded_ids:
                begin_upd = getattr(target, 'begin_weight_update', None)
                if begin_upd is not None:
                    begin_upd()
            validate = getattr(target, 'validate_weight_update', None)
            if validate is not None:
                validate()
            process_weights_after_loading(target)
            torch.cuda.synchronize()

    def _vote_replay_tail_shape(self, shape: tuple[int, int] | None) -> tuple[int, int] | None:
        """Agree on a fallback private replay-tail warmup shape across
        ranks."""
        if not (self._has_distributed_error_vote() and dist.is_initialized()):
            return shape
        has_shape = int(shape is not None)
        batch, tokens = shape or (0, 0)
        vote = torch.tensor([has_shape, batch, -batch, tokens, -tokens], dtype=torch.int64, device='cpu')
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.dist_ctx.cpu_group)
        all_have, bmin, neg_bmax, tmin, neg_tmax = vote.tolist()
        if all_have and bmin == -neg_bmax and tmin == -neg_tmax and bmin > 0 and tmin > 0:
            return int(bmin), int(tmin)
        return None

    def _refresh_updated_graphs(self):
        """Reset stale graphs and warm active prefill plans when needed.

        dp>1 deployments must deliver the same finished update to every DP
        replica: ``warmup()`` opens with a DP-wide barrier (pre-existing
        collective semantics), so a replica whose update finished while
        another replica's update is missing or failed earlier waits at that
        barrier indefinitely.
        """
        # FusedMoE finalization may replace Parameter objects, so captured
        # graphs must not retain pointers to the previous weights.
        self.reset_graph_runner()
        # Fallback reset must clear private replay-tail pools on every rank so
        # TP peers never diverge on replay-tail recapture collectives.
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        clear_tail = getattr(model, '_clear_replay_tail_graphs', None)
        if callable(clear_tail) and hasattr(model, '_replay_tail_graphs'):
            clear_tail()
        # PCG serving never captures missing plans. An active PCG runner must
        # be refreshed here; a sleeping runner has no cache arena and is
        # warmed by KV-cache wakeup instead.
        state = getattr(self, 'state', None)
        is_sleeping = False if state is None else state.is_sleeping
        get_prefill_sizes = getattr(self.patched_model, 'get_prefill_warmup_token_sizes', None)
        if is_sleeping:
            return
        if get_prefill_sizes is not None and get_prefill_sizes():
            self.warmup()
        else:
            shape = None
            if getattr(getattr(self, 'dist_config', None), 'dp', 1) == 1:
                # Private replay graphs are captured by a single dummy prefill.
                get_shape = getattr(model, 'get_replay_tail_warmup_shape', None)
                if callable(get_shape) and isinstance(raw := get_shape(self.cache_config), tuple):
                    shape = (int(raw[0]), int(raw[1]))
            shape = self._vote_replay_tail_shape(shape)
            if shape is not None:
                with torch.cuda.stream(self.stream):
                    self._forward_impl(self._make_prefill_warmup_inputs(*shape))
                    torch.cuda.synchronize()

    def _finalize_updated_weights(
        self,
        weight_version: str | None = None,
        *,
        local_error: str | None = None,
        local_exc: Exception | None = None,
        loaded_targets: Iterable[Any] | None = None,
        fail_prefix: str = 'Weight update',
        abort_on_error: bool = True,
        from_ipc: bool = False,
        from_update_params: bool = False,
        require_writes: bool = False,
    ):
        """Vote load readiness, finalize module weights uniformly, refresh
        graphs, and commit."""
        versioned = self._rl_store_versioning_enabled()
        can_vote = self._has_distributed_error_vote()

        # IPC bucket boundaries vary by rank. Even a failed handshake or an empty
        # local manifest must join the vote before shared Engram table writes.
        if from_ipc and can_vote and self._unfrozen_engram_embed_names():
            embeds = self.__dict__.pop('_deferred_engram_embeds', [])
            local_error = self._vote_engram_bucket(embeds, local_error)
            if local_error is None and embeds:
                try:
                    embeds.sort(key=lambda item: item[0])
                    self._weight_update_mutated = True
                    self._load_updated_weight_bucket(embeds, 'update_weights_from_ipc_engram')
                except Exception as exc:
                    local_exc = exc
                    local_error = f'{type(exc).__name__}: {exc}'

        # Run pure-local begin + pair/completeness validation BEFORE Phase-1 voting so a
        # rank-local validation error never splits TP finalize vs world error collectives.
        # Skip pre-opening a transaction on an apparently empty update_params marker until
        # the Phase-1 vote confirms whether any rank actually wrote weights.
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        targets = tuple(filter(None, (model, spec_model)))
        maybe_empty = (from_update_params and local_error is None
                       and not self._weight_update_mutated
                       and not loaded_targets
                       and not any(
                           getattr(t, '_in_online_weight_update', False) or getattr(t, '_load_buffers', None)
                           for t in targets
                       ))
        if local_error is None and not maybe_empty:
            try:
                self._prepare_and_validate_updated_modules(loaded_targets=loaded_targets)
            except Exception as exc:
                if not (versioned or can_vote):
                    if abort_on_error:
                        self._abort_updated_models()
                    raise
                local_exc = exc
                local_error = f'{type(exc).__name__}: {exc}'

        # Phase 1: Global load-status vote BEFORE any rank enters process_weights_after_loading()
        # (which may run TP-group collectives such as distributed capability voting).
        peer_error = self._gather_first_rank_error(local_error)
        # The vote includes writes on other ranks and in previous buckets.
        # An empty marker must not open a new model transaction or publish a
        # Store generation. Legacy models still run their finalization hooks.
        empty_round = not self._weight_update_mutated and peer_error is None
        if empty_round:
            dirty_error = self._gather_first_rank_error(
                'A failed update requires a full reload before a final marker.'
                if getattr(self, '_weight_update_dirty', False) else None
            )
            if dirty_error is not None:
                raise RuntimeError(dirty_error)
            if versioned and require_writes:
                msg = ('Checkpoint-engine refresh wrote no weights'
                       if from_ipc else 'Cannot commit a Store refresh without distributed weights')
                raise ValueError(msg)
            if from_update_params and (callable(getattr(model, 'begin_weight_update', None))
                                       or hasattr(model, '_weights_materialized')):
                self._validate_empty_weight_round(model)
                return
        if peer_error is None:
            try:
                self._finalize_updated_modules(loaded_targets=loaded_targets)
            except Exception as exc:
                # Never reset the graph runner here: the reset is a cross-rank
                # contract and only ranks that all finalized successfully may
                # run it (via ``_refresh_updated_graphs``). A failed update
                # leaves the engine dirty — the TurboMind lanes raise loudly on
                # a lost packed handle, and the dirty/abort flags force a
                # weight reload before inference resumes.
                if not (versioned or can_vote):
                    if abort_on_error:
                        self._abort_updated_models()
                    raise
                local_exc = exc
                local_error = f'{type(exc).__name__}: {exc}'
            # Phase 2: Global finalize-status vote BEFORE collective graph resets / warmup.
            peer_error = self._gather_first_rank_error(local_error)

        if peer_error is None:
            try:
                self._refresh_updated_graphs()
            except Exception as exc:
                if not (versioned or can_vote):
                    if abort_on_error:
                        self._abort_updated_models()
                    raise
                local_exc = exc
                local_error = f'{type(exc).__name__}: {exc}'
            if not versioned:
                peer_error = self._gather_first_rank_error(local_error)

        if versioned and empty_round and peer_error is None:
            peer_error = self._gather_first_rank_error(local_error)
            if peer_error is None:
                self._rl_store_needs_commit = self._pre_update_rl_store_needs_commit
                self._weight_update_mutated = False
                return

        if versioned:
            try:
                if getattr(self, '_weights_offloaded', False):
                    # CPU finalization can leave expert repacking to Module.to(cuda).
                    # All ranks defer, including EP peers with no local expert changes.
                    self._pending_weight_version = self._resolve_rl_store_weight_version(weight_version, local_error)
                    self._pending_offloaded_restore = True
                    self._rl_store_needs_commit = True
                    self._weight_update_dirty = False
                    return
                self._advance_rl_store_weight_version(version=weight_version, local_error=local_error)
            except Exception:
                if abort_on_error:
                    self._abort_updated_models()
                raise
        elif peer_error is not None:
            if abort_on_error:
                self._abort_updated_models()
            if local_exc is not None:
                raise local_exc
            raise RuntimeError(f'{fail_prefix} failed on {peer_error}')
        elif getattr(self, '_weights_offloaded', False):
            # Management API may consume the 'weights' tag before wakeup(['kv_cache']);
            # defer commit until GPU transfer/repack completes on wakeup.
            self._pending_offloaded_restore = True
            self._weight_update_dirty = False
            return

        self._commit_updated_models()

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

    def _live_dp_rejection(self, reject_reason: str | None) -> bool:
        """Live DP workers may be using the CPU group for forward
        synchronization."""
        return reject_reason is not None and not self.state.is_sleeping and self.dist_config.dp > 1

    def _receive_checkpoint_weights(self, request: UpdateWeightsFromIPCRequest, local_error: str | None,
                                    versioned: bool, *, defer_finalize: bool | None = None):
        """Complete this worker's CE handshake and finalization before the rank
        vote."""
        if defer_finalize is None:
            defer_finalize = versioned
        if versioned and local_error is None:
            try:
                self._check_rl_store_weights_update()
            except RuntimeError as exc:
                local_error = str(exc)  # Reject the write, but finish the handshake.

        # A rejected live DP handshake cannot even query the inference group.
        # Otherwise bind host writers before the rank-local IPC callbacks.
        defer_engram_names = frozenset()
        if defer_finalize and not self._live_dp_rejection(local_error) and self._has_distributed_error_vote():
            defer_engram_names = self._unfrozen_engram_embed_names()
            if defer_engram_names:
                model = self.patched_model.get_model()
                for layer in getattr(model, 'layers', ()):
                    prepare = getattr(getattr(layer, 'engram', None), 'prepare_online_cpu_group', None)
                    if callable(prepare):
                        prepare()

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

        if versioned and local_error is None:
            try:
                self._begin_rl_store_weight_update()
                self._pending_weight_group = None
                self._pending_weight_group_mutated = False
            except RuntimeError as exc:
                local_error = str(exc)  # Reject the write, but finish the handshake.

        ctx = self._checkpoint_engine_zmq_ctx
        if defer_finalize:
            ctx = _CheckpointReplyMonitor(ctx)

        received_tensors = 0

        def _load_weights(weights):
            nonlocal local_error, received_tensors
            if local_error is not None:
                raise RuntimeError(local_error)
            try:
                regular_w = weights
                if defer_engram_names:
                    regular_w, engram_w = [], []
                    for name, tensor in weights:
                        if name in defer_engram_names:
                            # The transport can reuse the IPC buffer as soon as this callback returns;
                            # stage on host RAM (0 GiB GPU HBM) and use a 1-byte stub on non-writer SHM ranks.
                            engram_w.append((name, self._stage_deferred_engram_embed(name, tensor)))
                        else:
                            regular_w.append((name, tensor))
                    self.__dict__.setdefault('_deferred_engram_embeds', []).extend(engram_w)
                if regular_w or not weights:
                    self._load_updated_weight_bucket(regular_w, 'update_weights_from_ipc')
                received_tensors += len(weights)
            except Exception as exc:
                # A failed bucket must not leave ct/gptq staging armed: the next
                # transaction would repack a module from two different checkpoints.
                self._abandon_update_staging()
                local_error = f'{type(exc).__name__}: {exc}'
                raise

        def _post_hook():
            post_error = (
                'A failed update requires a full reload before a final marker.'
                if (not received_tensors and getattr(self, '_weight_update_dirty', False))
                else None
            )
            self._finalize_updated_weights(local_error=post_error, abort_on_error=False)

        worker.update_weights_from_ipc(
            ctx,
            zmq_handle,
            device_id=device_id,
            run=_load_weights,
            post_hook=(None if defer_finalize or local_error is not None else _post_hook),
        )
        if defer_finalize:
            local_error = local_error or ctx.error
        if local_error is not None:
            raise RuntimeError(local_error)
        if defer_finalize and not received_tensors and getattr(self, '_weight_update_dirty', False):
            raise RuntimeError('A failed update requires a full reload before a final marker.')
        if defer_finalize and versioned and not received_tensors:
            raise RuntimeError('Checkpoint-engine refresh received no tensors')

    @torch.inference_mode()
    def update_weights_from_ipc(self,
                                request: UpdateWeightsFromIPCRequest,
                                reject_reason: str | None = None):
        """Receive weight buckets through checkpoint-engine CUDA IPC."""
        if self._live_dp_rejection(reject_reason):
            # Complete the sender handshake without changing the active transaction.
            with self.all_context():
                try:
                    self._receive_checkpoint_weights(request, reject_reason, False, defer_finalize=True)
                except Exception as exc:
                    if str(exc) != reject_reason:
                        logger.warning('Rejected checkpoint-engine handshake failed: %s', exc)
            return WeightUpdateRejected(False, reject_reason)

        self._weight_update_mutated = False
        pending = getattr(self, '_rl_store_needs_commit', False)
        self._pre_update_rl_store_needs_commit = pending
        with self.all_context():
            try:
                versioned = self._rl_store_versioning_enabled()
                defer_finalize = versioned or self._has_distributed_error_vote()
                local_error = None
                local_exc: Exception | None = None
                try:
                    self._receive_checkpoint_weights(
                        request, reject_reason, versioned, defer_finalize=defer_finalize
                    )
                except Exception as exc:
                    if not defer_finalize:
                        raise
                    local_exc = exc
                    local_error = f'{type(exc).__name__}: {exc}'

                if defer_finalize:
                    # Vote after the IPC handshake and before module finalize: a rank
                    # whose transfer failed may never enter CE's post_hook.
                    self._finalize_updated_weights(
                        weight_version=request.weight_version,
                        local_error=local_error,
                        local_exc=local_exc,
                        fail_prefix='Checkpoint-engine weight update',
                        abort_on_error=False,
                        from_ipc=True,
                        require_writes=True,
                    )
                torch.cuda.empty_cache()
                return True, 'Succeeded to update weights from checkpoint-engine IPC.'
            except Exception as e:  # noqa: BLE001
                self._abort_updated_models()
                if not self._weight_update_mutated:
                    self._rl_store_needs_commit = getattr(self, '_pre_update_rl_store_needs_commit', pending)
                    return WeightUpdateRejected(False, f'Failed to update weights from checkpoint-engine IPC: {e}')
                msg = (f'Failed to update weights from checkpoint-engine IPC: {e}. '
                       'The model weights may be partially updated; discard this instance and reload it.')
                logger.exception(msg)
                return False, msg

    @torch.inference_mode()
    def update_params(self, request: UpdateParamsRequest, reject_reason: str | None = None):
        """Update a serialized bucket, which has no sender handshake to
        drain."""
        if reject_reason is not None:
            return WeightUpdateRejected(False, reject_reason)
        self._weight_update_mutated = getattr(self, '_update_params_pending', False)
        self._weight_update_store_untouched = True
        pending = getattr(self, '_rl_store_needs_commit', False)
        self._pre_update_rl_store_needs_commit = pending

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
                if 'event_ipc_handle' in weights and hasattr(torch.cuda.Event, 'from_ipc_handle'):
                    self._update_params_ipc_event = torch.cuda.Event.from_ipc_handle(
                        device=torch.cuda.current_device(),
                        handle=weights['event_ipc_handle'],
                    )
                if self._update_params_ipc_event is not None:
                    self._update_params_ipc_event.wait()
                if 'flattened_tensor' in weights:
                    # Determine if clone is required
                    require_clone = weights.get('require_clone', True)
                    if 'event_ipc_handle' in weights and not hasattr(torch.cuda.Event, 'from_ipc_handle'):
                        # Force clone when IPC event is provided but cannot be used
                        require_clone = True
                    flattened_tensor = _construct(weights['flattened_tensor'], require_clone=require_clone)
                    # Only cache shared non-cloned IPC buffers for follow-up metadata-only buckets;
                    # caching a private clone risks serving stale bytes to later buckets.
                    self._update_params_ipc_tensor = None if require_clone else flattened_tensor
                elif self._update_params_ipc_tensor is None:
                    raise ValueError(
                        'flattened_tensor is not provided in weights and no cached ipc tensor is available. '
                        'Please provide flattened_tensor on the first update_params call.')
                else:
                    flattened_tensor = self._update_params_ipc_tensor
                bucket = FlattenedTensorBucket(flattened_tensor=flattened_tensor, metadata=metadata)
                return list(bucket.reconstruct_tensors())
            return [(k, _construct(v)) for k, v in weights]

        def _prepare_bucket():
            self._check_rl_store_weights_update()
            if (not self._rl_store_versioning_enabled()
                    and getattr(self.cache_config.kv_transfer_config, 'kv_connector', None)
                    == 'MooncakeStoreConnector'):
                raise RuntimeError('Mooncake Store weight updates require rl_weight_versioning=True.')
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
            if not weights:
                return []
            main_weights, draft_weights = self._split_updated_weights(weights)

            prepared = []
            for m, w, tag in [(model, main_weights, 'main'), (spec_model, draft_weights, 'draft')]:
                if m is None or not w:
                    continue
                renamed = self._renamed_update_weights(w, m, tag)
                if renamed:
                    prepared.append((m, renamed, tag))
            if prepared:
                self._begin_rl_store_weight_update()
                self._pending_weight_group = None
                self._pending_weight_group_mutated = False
            return prepared

        def _apply_bucket(prepared):
            loaded_targets: list[Any] = []
            for m, w, tag in prepared:
                loaded_targets.append(m)
                begin_upd = getattr(m, 'begin_weight_update', None)
                if begin_upd is not None:
                    begin_upd()
                logger.debug(f'Update_params: {tag}_num_tensors={len(w)}')
                self._load_bucket_weights(m, w)

                if self._update_params_ipc_event is not None:
                    self._update_params_ipc_event.record()

            return loaded_targets
        with self.all_context():
            can_vote = self._has_distributed_error_vote()
            embed_names = self._unfrozen_engram_embed_names() if can_vote else frozenset()
            local_error = None
            local_exc: Exception | None = None
            loaded_targets: list[Any] = []
            failed = False
            try:
                try:
                    prepared = _prepare_bucket()
                except Exception as e:
                    if not can_vote:
                        raise
                    prepared = []
                    local_exc = e
                    local_error = f'{type(e).__name__}: {e}'

                # Vote on every bucket, including empty buckets and local preparation failures.
                if embed_names:
                    embeds = [(n, t) for _, weights, _ in prepared for n, t in weights if n in embed_names]
                    local_error = self._vote_engram_bucket(embeds, local_error, sort_signature=False)
                if local_error is None:
                    try:
                        loaded_targets = _apply_bucket(prepared)
                    except Exception as e:
                        if not can_vote:
                            raise
                        local_exc = e
                        local_error = f'{type(e).__name__}: {e}'
                if request.finished:
                    self._finalize_updated_weights(
                        weight_version=request.weight_version,
                        local_error=local_error,
                        local_exc=local_exc,
                        loaded_targets=loaded_targets,
                        abort_on_error=False,
                        from_update_params=True,
                    )
                else:
                    self._vote_intermediate_bucket(local_error)
                    self._update_params_pending = self._weight_update_mutated
                    if self._update_params_pending:
                        self._pending_weight_version = None
                        self._pending_offloaded_restore = False
                torch.cuda.empty_cache()
            except Exception as exc:
                failed = True
                self._abort_updated_models()
                if not self._weight_update_mutated:
                    self._rl_store_needs_commit = getattr(self, '_pre_update_rl_store_needs_commit', pending)
                self._weight_update_store_untouched = getattr(self, '_rl_store_needs_commit', False) == pending
                if not self._weight_update_mutated and self._weight_update_store_untouched:
                    exc._weight_update_zero_write = True
                raise
            finally:
                if request.finished or failed:
                    self._update_params_pending = False
                    self._update_params_ipc_event = None
                    self._update_params_ipc_tensor = None
                if not self._weight_update_mutated and failed:
                    self._rl_store_needs_commit = getattr(self, '_pre_update_rl_store_needs_commit', pending)
                self._weight_update_store_untouched = getattr(self, '_rl_store_needs_commit', False) == pending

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

    def _prepare_weight_receive(self, request):
        """Validate and allocate on every worker before entering the trainer
        group."""
        pg = self._model_update_group.get(request.group_name)
        if pg is None:
            raise RuntimeError(f'group {request.group_name!r} not initialized. Call init_weights_update_group first.')
        if not (len(request.names) == len(request.dtypes) == len(request.shapes)):
            raise ValueError('Distributed weight names/dtypes/shapes must have equal lengths')
        device = torch.cuda.current_device() if request.names else None
        tensors = []
        for name, dtype, shape in zip(request.names, request.dtypes, request.shapes, strict=True):
            dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
            tensors.append((name, torch.empty(shape, dtype=dtype, device=device)))
        bucket = None
        if tensors and request.load_format == 'flattened_bucket':
            bucket = FlattenedTensorBucket(named_tensors=tensors)
        return pg, tensors, bucket

    @staticmethod
    def _receive_trainer_bucket(pg, tensors, bucket):
        """Drain the broadcasts on the trainer process group."""
        if bucket is not None:
            dist.broadcast(bucket.get_flattened_tensor(), src=0, group=pg)
            return list(bucket.reconstruct_tensors())
        handles = [dist.broadcast(t, src=0, group=pg, async_op=True) for _, t in tensors]
        for handle in handles:
            handle.wait()
        return tensors

    def _vote_receive_plan(self, request, error: str | None):
        """Check the ordered trainer broadcast plan before entering its process
        group."""
        if not self._has_distributed_error_vote():
            if error is not None:
                raise RuntimeError(error)
            return
        signature = None
        if error is None:
            plan = (request.group_name, request.finished, request.load_format,
                    request.names, request.dtypes, request.shapes)
            signature = hashlib.sha256(repr(plan).encode()).digest()
        vote = (signature, error)
        votes = [vote] * self.dist_config.world_size
        dist.all_gather_object(votes, vote, group=self.dist_ctx.cpu_group)
        for rank, (_, failure) in enumerate(votes):
            if failure is not None:
                raise RuntimeError(f'Weight receive setup failed on rank {rank}: {failure}')
        if len({sig for sig, _ in votes}) != 1:
            raise RuntimeError('Distributed weight receive plans disagree across ranks')

    @torch.inference_mode()
    def update_weights_from_distributed(self, request: UpdateWeightsFromDistributedRequest,
                                        reject_reason: str | None = None):
        """Drain the trainer's pending broadcast before deciding whether to
        write."""
        if self._live_dp_rejection(reject_reason):
            # Autonomous DP ranks may be in a forward. Only the trainer
            # group can be used here, never the inference CPU vote group.
            with self.all_context():
                try:
                    pg, tensors, bucket = self._prepare_weight_receive(request)
                    self._receive_trainer_bucket(pg, tensors, bucket)
                except Exception as exc:
                    self._model_update_group.pop(request.group_name, None)
                    return WeightUpdateRejected(False, str(exc))
                return WeightUpdateRejected(False, reject_reason)

        group_name = request.group_name
        prev_pending_group = getattr(self, '_pending_weight_group', None)
        self._weight_update_mutated = (
            prev_pending_group == group_name and getattr(self, '_pending_weight_group_mutated', True)
        )
        pending = getattr(self, '_rl_store_needs_commit', False)
        if prev_pending_group == group_name:
            pre_round_commit = getattr(self, '_pending_weight_group_pre_commit', pending)
        else:
            pre_round_commit = pending
            self._pending_weight_group_pre_commit = pending
        self._pre_update_rl_store_needs_commit = pre_round_commit
        entered_model_update = False
        with self.all_context():
            try:
                local_error = None
                try:
                    pg, tensors, bucket = self._prepare_weight_receive(request)
                except Exception as exc:
                    local_error = f'{type(exc).__name__}: {exc}'
                self._vote_receive_plan(request, local_error)

                try:
                    weights = self._receive_trainer_bucket(pg, tensors, bucket)
                except Exception as exc:
                    local_error = f'{type(exc).__name__}: {exc}'
                try:
                    self._vote_intermediate_bucket(local_error)
                except Exception:
                    self._model_update_group.pop(group_name, None)
                    raise

                # Drain before voting on admission. No rank may enter shared
                # Engram collectives while another rank is rejecting a write.
                try:
                    if reject_reason is not None:
                        raise RuntimeError(reject_reason)
                    if request.weight_version == '':
                        raise ValueError('weight_version must be a non-empty string or None')
                    self._check_rl_store_weights_update()
                    if (request.finished and not weights and self._rl_store_versioning_enabled()
                            and not self._weight_update_mutated):
                        raise ValueError('Cannot commit a Store refresh without distributed weights')
                    if (request.finished and not weights
                            and getattr(self, '_weight_update_dirty', False)
                            and not self._weight_update_mutated):
                        raise RuntimeError('A failed update requires a full reload before a final marker.')
                except Exception as exc:
                    local_error = f'{type(exc).__name__}: {exc}'
                self._vote_intermediate_bucket(local_error)

                local_exc = None
                entered_model_update = True
                try:
                    self._load_updated_weight_bucket(weights, 'update_weights_from_distributed')
                    if weights or not request.finished:
                        self._pending_weight_group = group_name
                except Exception as exc:
                    local_exc = exc
                    local_error = f'{type(exc).__name__}: {exc}'
                if request.finished:
                    self._finalize_updated_weights(
                        weight_version=request.weight_version,
                        local_error=local_error,
                        local_exc=local_exc,
                        abort_on_error=False,
                        require_writes=True,
                    )
                else:
                    self._vote_intermediate_bucket(local_error)
                    if self._weight_update_mutated:
                        self._pending_weight_version = None
                        self._pending_offloaded_restore = False
                    if getattr(self, '_pending_weight_group', None) == group_name:
                        self._pending_weight_group_mutated = self._weight_update_mutated

                torch.cuda.empty_cache()
                return True, 'Succeeded to update parameter online.'
            except Exception as e:
                if self._weight_update_mutated or entered_model_update or prev_pending_group == group_name:
                    self._abort_updated_models()
                if getattr(self, '_pending_weight_group', None) == group_name:
                    self._pending_weight_group = None
                    self._pending_weight_group_mutated = False
                    self._pending_weight_group_pre_commit = False
                if not self._weight_update_mutated:
                    self._rl_store_needs_commit = getattr(self, '_pre_update_rl_store_needs_commit', pending)
                    return WeightUpdateRejected(False, f'Failed to update parameter online: {e}')
                msg = (f'Failed to update parameter online: {e}. The model weights are partially updated; '
                       'please discard them and reload.')
                logger.exception(msg)
                self._pending_weight_group = None
                self._pending_weight_group_mutated = False
                self._pending_weight_group_pre_commit = False
                return False, msg
            finally:
                if request.finished and getattr(self, '_pending_weight_group', None) == group_name:
                    self._pending_weight_group = None
                    self._pending_weight_group_mutated = False
                    self._pending_weight_group_pre_commit = False

    def destroy_weights_update_group(self, request: DestroyWeightsUpdateGroupRequest):
        """Destroy a previously initialized weights-update process group."""
        group_name = request.group_name
        pg = self._model_update_group.get(group_name)
        if pg is None:
            return False, f'group {group_name!r} not initialized'
        was_pending = getattr(self, '_pending_weight_group', None) == group_name
        was_mutated = was_pending and getattr(self, '_pending_weight_group_mutated', True)
        pre_commit = getattr(self, '_pending_weight_group_pre_commit', None) if was_pending else None
        try:
            dist.destroy_process_group(pg)
            self._model_update_group.pop(group_name)
            if was_pending:
                self._pending_weight_group = None
                self._pending_weight_group_mutated = False
                self._pending_weight_group_pre_commit = False
                self._weight_update_mutated = was_mutated
                self._abort_updated_models()
                self._weight_update_mutated = False
                if not was_mutated and pre_commit is not None:
                    self._rl_store_needs_commit = pre_commit
            msg = f'Succeeded to destroy group {group_name!r}.'
            if was_pending and not was_mutated:
                self._rl_store_needs_commit = getattr(self, '_pre_update_rl_store_needs_commit', False)
                return WeightUpdateRejected(True, msg)
            return True, msg
        except Exception as e:
            if was_pending:
                self._pending_weight_group = None
                self._pending_weight_group_mutated = False
                self._pending_weight_group_pre_commit = False
                if was_mutated:
                    self._weight_update_mutated = True
                    self._abort_updated_models()
                    self._weight_update_mutated = False
            msg = f'Failed to destroy weights update group {group_name!r}: {e}'
            logger.exception(msg)
            return False, msg

    def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Check for a matching Store version with no pending commit."""
        if not self._rl_store_versioning_enabled() or getattr(self, '_rl_store_needs_commit', False):
            return False
        extra = self.cache_config.kv_transfer_config.kv_connector_extra_config
        return bool(weight_version) and extra.get('weight_version') == weight_version

    def _tm_sleep_release(self, level: int):
        """Release TurboMind packing resources before the model moves.

        Level 1 retains host packing buffers for wakeup. Level 2 rebuilds the model and therefore releases them with the
        packed native handles.
        """
        model = self.patched_model.get_model()
        spec_model = self.spec_agent.get_model()
        for target in filter(None, [model, spec_model]):
            for mod in target.modules():
                hook = getattr(mod, 'sleep_release', None)
                if hook is not None:
                    hook(level)

    def _tm_sleep_wakeup(self):
        """Restore and re-pack TurboMind weights after the model is back."""
        model = self.patched_model.get_model()
        spec_model = self.spec_agent.get_model()
        for target in filter(None, [model, spec_model]):
            for mod in target.modules():
                hook = getattr(mod, 'sleep_wakeup', None)
                if hook is not None:
                    hook()

    async def sleep(self, level: int = 1, weight_version: str | None = None):
        """Sleep."""
        if self.memdecode_agent is not None:
            raise NotImplementedError('MemDecode sleep/wakeup is not supported yet.')
        if weight_version is not None:
            if level != 1 or not isinstance(weight_version, str) or not weight_version:
                raise ValueError('Committed-weight reuse requires level 1 and a non-empty weight_version')
            if not self.can_reuse_weight_version(weight_version):
                raise RuntimeError('Committed-weight reuse requires a successful Store weight commit')
        if (getattr(self, '_update_params_pending', False)
                or (getattr(self, '_pending_weight_group', None) is not None
                    and getattr(self, '_pending_weight_group_mutated', True))):
            self._weight_update_dirty = True
        self._pending_weight_group = None
        self._pending_weight_group_mutated = False
        self._update_params_pending = False
        self.state.is_sleeping = True
        if self.dist_config.dp > 1:
            await self.state.to_sleep.wait()
        step_idle = getattr(self, '_step_idle', None)
        if step_idle is not None:
            await step_idle.wait()
        post_task = getattr(self, '_postprocess_task', None)
        if post_task is not None:
            await asyncio.shield(post_task)
            self._postprocess_task = None
        # Inference mode is thread-local, so enter it only after the last await.
        with torch.inference_mode():
            device = 'cpu' if level == 1 else 'meta'
            # Stop producers of GPU work and wait for queued work before closing the
            # connector threads that still reference registered cache addresses.
            self.shutdown_kv_connector()
            self._close_pd_runtime()
            if weight_version is None:
                self._advance_rl_store_weight_version(reason='sleep')
            self.cache_engine = None
            self.pd_runtime = None
            self.state_cache_engine = None
            self.reset_graph_runner()
            # Release the TurboMind packing resources before the model
            # leaves the device: ``Module.to`` cannot move or free them.
            self._tm_sleep_release(level)
            model = self.patched_model.get_model()
            spec_model = self.spec_agent.get_model()
            # Nonblocking D2H uses pinned host allocations. Their power-of-two
            # rounding can exceed host capacity for large models (e.g. GLM DFlash2,
            # DeepSeek-V4.1) even when exact parameter bytes fit. Use pageable CPU
            # offload whenever either model or spec_model opts in; other models and
            # level-2 meta moves stay unchanged.
            prefer_pageable = getattr(model, 'prefer_pageable_cpu_offload', False) or getattr(
                spec_model, 'prefer_pageable_cpu_offload', False
            )
            non_blocking = not (level == 1 and prefer_pageable)
            model.to(device=device, non_blocking=non_blocking)
            if spec_model is not None:
                self.spec_agent.cache_engine = None
                spec_model.to(device=device, non_blocking=non_blocking)

            torch.cuda.synchronize()
            for target in (model, spec_model):
                on_sleep = getattr(target, 'on_sleep', None)
                if on_sleep is not None:
                    on_sleep(level)
            mega_moe = getattr(model, 'mega_moe', None)
            if mega_moe is not None:
                mega_moe.release_workspaces()
            self.reset_runtime_state()
            # force clean _update_params_ipc tensor and event after all gpu jobs done
            self._update_params_ipc_tensor = None
            self._update_params_ipc_event = None
            torch.cuda.empty_cache()
            self._weights_offloaded = level == 1
            self._pending_offloaded_restore = False
            self._weight_update_mutated = False
            if level >= 2:
                self._pending_weight_version = None
            self.state.to_sleep.clear()

    def _rebuild_models_after_level2_sleep(self):
        """Rebuild models, cache bindings, and graph runners in that order."""
        previous = self.patched_model.get_model()
        prev_invalidated = set(getattr(previous, '_online_engram_invalidated_layers', ()))
        retained = getattr(previous, 'retained_cpu_engram', None)
        stores = retained() if callable(retained) else {}
        self._engram_mutated_online = any(store._mutated_online for store in stores.values())
        expected_block_nbytes = self._cache_plan_block_nbytes
        old_empty_init = self.misc_config.empty_init
        old_in_level2 = getattr(self, '_in_level2_wakeup_rebuild', False)
        self.misc_config.empty_init = True
        self._in_level2_wakeup_rebuild = True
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
            rebuilt_model = (
                self.patched_model.get_model() if hasattr(self.patched_model, 'get_model') else self.patched_model
            )
            if prev_invalidated and hasattr(rebuilt_model, '_online_engram_invalidated_layers'):
                rebuilt_model._online_engram_invalidated_layers.update(prev_invalidated)
            engram_ready = bool(stores) and rebuilt_model.restore_cpu_engram(stores)
            load_ext = getattr(rebuilt_model, 'load_external_weights', None)
            if load_ext is not None and not engram_ready and _should_reload_engram_on_wakeup():
                ext_ctx = getattr(self, '_external_weights_ctx', None)
                if ext_ctx is None:
                    model_path = getattr(self, 'model_path', None)
                    backend_cfg = getattr(self, 'backend_config', None)
                    ext_ctx = dict(
                        model_path=model_path,
                        runai_uri=get_runai_model_uri(model_path) if model_path else None,
                        runai_config=getattr(backend_cfg, 'model_loader_extra_config', None),
                    )
                if ext_ctx.get('model_path'):
                    with self.all_context():
                        load_ext(
                            ext_ctx['model_path'],
                            runai_uri=ext_ctx.get('runai_uri'),
                            device=getattr(self, 'device', None),
                            runai_config=ext_ctx.get('runai_config'),
                        )
            self.build_graph_runner()
        finally:
            self.misc_config.empty_init = old_empty_init
            self._in_level2_wakeup_rebuild = old_in_level2

    def _restore_offloaded_weights(self, *targets):
        """Fence local GPU transfer/repack/recovery before wakeup hooks that
        may use distributed collectives."""
        pending = getattr(self, '_pending_weight_version', None)
        can_vote = self._has_distributed_error_vote() and dist.is_initialized()
        check_repack = pending is not None or getattr(self, '_pending_offloaded_restore', False)
        error = None
        try:
            for target in targets:
                if target is not None:
                    target.to(torch.cuda.current_device())
            if check_repack:
                torch.cuda.synchronize()
                for target in targets:
                    check = getattr(target, 'has_deferred_weight_repack', None)
                    if callable(check) and check():
                        raise RuntimeError('GPU weight repack is incomplete')
            for target in targets:
                on_wakeup_local = getattr(target, 'on_wakeup_local', None)
                if callable(on_wakeup_local):
                    on_wakeup_local()
        except Exception as exc:
            if pending is None and not can_vote:
                raise
            error = f'{type(exc).__name__}: {exc}'

        if pending is not None or can_vote:
            peer_error = self._gather_first_rank_error(error)
            if peer_error is not None:
                raise RuntimeError(f'GPU weight restore failed on {peer_error}')

        try:
            for target in targets:
                on_wakeup_sync = getattr(target, 'on_wakeup_sync', None)
                if callable(on_wakeup_sync):
                    on_wakeup_sync()
                elif not callable(getattr(target, 'on_wakeup_local', None)):
                    on_wakeup = getattr(target, 'on_wakeup', None)
                    if callable(on_wakeup):
                        on_wakeup()
            if check_repack:
                torch.cuda.synchronize()
        except Exception as exc:
            if pending is None and not can_vote:
                raise
            error = f'{type(exc).__name__}: {exc}'

        if pending is not None:
            # The final version vote includes failures in the wakeup hooks.
            self._advance_rl_store_weight_version(version=pending, local_error=error)
            self._commit_updated_models()
        elif can_vote:
            peer_error = self._gather_first_rank_error(error)
            if peer_error is not None:
                raise RuntimeError(f'Model wakeup failed on {peer_error}')
            if check_repack:
                self._commit_updated_models()
        elif check_repack:
            self._commit_updated_models()
        self._weights_offloaded = False
        self._pending_offloaded_restore = False

    @torch.inference_mode()
    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        if self.memdecode_agent is not None:
            raise NotImplementedError('MemDecode sleep/wakeup is not supported yet.')
        if tags is None:
            tags = ['weights', 'kv_cache']

        pending_repack = getattr(self, '_pending_weight_version', None) is not None
        need_weight_restore = pending_repack or getattr(self, '_pending_offloaded_restore', False)
        if 'kv_cache' in tags and getattr(self, '_rl_store_needs_commit', False) and not pending_repack:
            raise RuntimeError('RL Store KV wakeup requires a successful full weight commit')
        if 'kv_cache' in tags and not need_weight_restore and self.has_dirty_weight_update():
            raise RuntimeError('Cannot resume inference with an unfinished or dirty weight update.')

        # The management API may already have consumed the weights tag on
        # receipt of the final bucket. Finish GPU transfer/repack before opening KV.
        if 'weights' in tags or (need_weight_restore and 'kv_cache' in tags):
            device = next(self.patched_model.get_model().parameters()).device
            assert (device.type in ['cpu', 'meta']
                    or (device.type == 'cuda' and getattr(self, '_weights_offloaded', False)))
            spec_model = self.spec_agent.get_model()

            if device.type != 'meta':
                try:
                    self._restore_offloaded_weights(self.patched_model.get_model(), spec_model)
                except Exception:
                    if need_weight_restore:
                        self._weight_update_mutated = True
                        if pending_repack:
                            self._rl_store_needs_commit = True
                        self._abort_updated_models()
                    raise
                # Re-pack TurboMind weights now that the model is back on the
                # device with its torch weights restored.
                self._tm_sleep_wakeup()
            else:
                # user should update weights after wakeup
                self._rebuild_models_after_level2_sleep()

        if 'kv_cache' in tags:
            if getattr(self, '_rl_store_needs_commit', False):
                raise RuntimeError('RL Store KV wakeup requires a successful full weight commit')
            if self.has_dirty_weight_update():
                raise RuntimeError('Cannot resume inference with an unfinished or dirty weight update.')
            mega_moe = getattr(self.patched_model.get_model(), 'mega_moe', None)
            if mega_moe is not None:
                mega_moe.restore_workspaces()
            self.build_cache_engine()
            self.warmup()
            self.state.is_sleeping = False
            if self.dist_config.dp > 1:
                # Empty init parks the forward task without a sleep() call to clear its acknowledgement.
                self.state.to_sleep.clear()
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
        patched = getattr(self, 'patched_model', None)
        model = (
            patched.get_model()
            if patched is not None and hasattr(patched, 'get_model')
            else patched
        )
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        if (
            any(
                getattr(t, 'on_release', None) is not None or getattr(t, 'on_sleep', None) is not None
                for t in (model, spec_model)
            )
            and torch.cuda.is_available()
        ):
            torch.cuda.synchronize()
        for target in (model, spec_model):
            on_release = getattr(target, 'on_release', None)
            if on_release is not None:
                on_release()
            else:
                on_sleep = getattr(target, 'on_sleep', None)
                if on_sleep is not None:
                    on_sleep(2)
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
