# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import importlib
import inspect
import json
import logging
import os
import time
from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from copy import copy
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
from lmdeploy.pytorch.config import (
    BackendConfig,
    CacheConfig,
    MiscConfig,
    ModelConfig,
    SpecDecodeConfig,
    validate_moe_backend,
)
from lmdeploy.pytorch.consts import GDN_REPLAY_CURSOR_CACHE_NAME
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.distributed import DistContext, get_dist_manager
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.cache_engine.state import swa_window_cache
from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
from lmdeploy.pytorch.engine.guided_process import GuidedDecodingManager
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs, _torch_topk
from lmdeploy.pytorch.engine.weight_update import (
    WeightManifest,
    WeightUpdateRejected,
    WeightUpdateState,
    metadata_digest,
    validate_weight_update,
    validate_weight_update_dp,
)
from lmdeploy.pytorch.kv_connector import KVConnectorOutput, KVConnectorRole, build_kv_connector
from lmdeploy.pytorch.memdecode import build_memdecode_agent
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, step_ctx_manager
from lmdeploy.pytorch.models.patch import BuildModelContext, add_adapters, build_patched_model, update_custom_module_map
from lmdeploy.pytorch.spec_decode import build_spec_agent
from lmdeploy.pytorch.spec_decode.packed_verification import PackedBatch
from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod, ProposalWarmupPlan
from lmdeploy.pytorch.strategies import build_strategy_factory
from lmdeploy.pytorch.strategies.ar.model_inputs import pack_mixed_model_inputs
from lmdeploy.pytorch.strategies.base.model_agent import (
    ExtraInputs,
    ExtraOutputs,
    StoppingCriteria,
    effective_accepted_lengths,
)
from lmdeploy.pytorch.utils import get_gpu_memory, monkey_patch_hf_modules_cache, wait_for_async_tasks
from lmdeploy.pytorch.weight_loader.model_weight_loader import (
    ModelWeightLoader,
    get_load_weight_calls,
    load_model_weights,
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
from .mixed import _MixedStepState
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
    spec_state_committed: bool = False
    # A draft cache alone cannot prove the target rolled back to the stop.
    target_state_committed: bool = False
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
        """Transfer optional payloads, packing the three small control tensors
        once."""
        out = {}
        ids, stopped, pos = self.next_token_ids, self.stopped, self.stop_pos
        if (ids is not None and ids.is_cuda and ids.ndim in (1, 2) and stopped is not None and pos is not None
                and stopped.shape == pos.shape == (ids.size(0),) and ids.device == stopped.device == pos.device
                and ids.dtype in (torch.int32, torch.int64) and pos.dtype in (torch.int32, torch.int64)
                and stopped.dtype == torch.bool):
            packed = torch.cat((ids.flatten(), stopped, pos)).detach().cpu()
            tokens, flags, positions = packed.split((ids.numel(), stopped.numel(), pos.numel()))
            out.update(next_token_ids=tokens.view(ids.shape).to(ids.dtype), stopped=flags.bool(),
                       stop_pos=positions.to(pos.dtype))
        for f in fields(self):
            k = f.name
            if k in out:
                continue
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
            skip_meta_prepare=getattr(model, 'supports_deferred_step_meta', False),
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
                    restores = cache_inputs.hot_swa_restore_plan
                    hot.restore_to_ring(restores, swa_window_cache(context.named_state_caches), stream,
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
        self._d2h_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self._reset_d2h_buffers()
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
        self._weights_offloaded = False
        self._pending_offloaded_restore = False
        self._pending_offloaded_roles: set[int] = set()
        self._pending_weight_version: str | None = None
        self._engram_mutated_online = False
        self._rl_store_needs_commit = misc_config.empty_init and self._rl_store_versioning_enabled()
        self._checkpoint_engine_zmq_ctx: Any = None

        # disaggregated weight-update process groups, keyed by group_name
        self._pending_weight_group: str | None = None
        self._model_update_group: dict[str, dist.ProcessGroup] = {}
        self._next_weight_group_gen = 0
        self._model_update_group_gen: dict[str, int] = {}
        self._committed_weight_epoch = 0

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
        self._dirty_weight_roles: set[int] = set()
        self._clear_weight_round()
        self._frozen_draft_offloaded = False
        self._bundled_update_pending = False

        self._init_runtime_state()

        # make dummy meta
        self.make_dummy_meta = self.inputs_strategy.create_make_dummy_meta(model_config)

    def _init_runtime_state(self):
        """Initialize request-local decode and chunk state."""
        self.step_inputs = self.strategy_factory.build_step_inputs()
        self._decode_block_buffer = None
        self.ssm_state_cursor = None
        self._chunk_model_metas = {}
        self._prev_chunk_output: dict = None
        # Last logit row of the previous chunk, used to score cross-chunk prompt tokens.
        self._prev_chunk_last_logit: torch.Tensor | None = None
        self._av_decode_slots_cpu: np.ndarray | None = None

    def reset_runtime_state(self):
        """Discard request-local decode and chunk state after sleep cancels
        sessions."""
        self.step_inputs = self.strategy_factory.build_step_inputs()
        self._decode_block_buffer = None
        self.ssm_state_cursor = None
        self._chunk_model_metas = {}
        self._prev_chunk_output = None
        self._prev_chunk_last_logit = None
        self._av_decode_slots_cpu = None
        self._discard_outputs()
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
        av = getattr(self.spec_agent, 'adaptive_verification', None)
        if av is not None and spec_cache_config is not None:
            av.sync_cache_config(spec_cache_config)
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
            av = getattr(self.spec_agent, 'adaptive_verification', None)
            av_widths = tuple(range(1, self.spec_agent.num_spec_tokens + 1)) if av is not None else ()
            if packed is not None:
                packed.warmup_target(self, plan.decode_sizes)
            for batch_size in tqdm(plan.decode_sizes, desc='Warming up decoding', disable=self.rank != 0):
                inputs = self.inputs_strategy.make_dummy(batch_size,
                                                         is_decoding=True,
                                                         device='cuda',
                                                         vocab_size=self.model_config.vocab_size,
                                                         meta=self.make_dummy_meta)
                if dp > 1:
                    num_tokens = inputs.input_ids.numel()
                    inputs.build_dp_meta([num_tokens] * world_size)
                    inputs.dp_meta.dp_is_decoding = True
                logger.debug(f'Warmup decoding batch_size={batch_size} start.')
                for overrides in plan.decode_variants:
                    if packed is not None and packed.graphs:
                        packed.warmup_native(self, inputs, overrides)
                    else:
                        self._forward_impl(inputs, decode_warmup_kwargs=overrides)
                for q_avg in av_widths:
                    av_toks = batch_size * q_avg
                    av_mrope = (inputs.mrope_pos_ids[:, :av_toks].contiguous()
                                if inputs.mrope_pos_ids is not None else None)
                    av_inputs = inputs.clone(
                        input_ids=inputs.input_ids[:, :av_toks].contiguous(),
                        seq_length=inputs.seq_length.new_full((batch_size, ), q_avg),
                        max_q_seqlen=(1 if q_avg == 1 else self.spec_agent.num_spec_tokens + 1),
                        target_position_ids=None,
                        mrope_pos_ids=av_mrope,
                    )
                    if dp > 1:
                        av_inputs.build_dp_meta([av_inputs.input_ids.numel()] * world_size)
                        av_inputs.dp_meta.dp_is_decoding = True
                    for overrides in plan.decode_variants:
                        self._forward_impl(av_inputs, decode_warmup_kwargs=overrides)
                torch.cuda.synchronize()
                logger.debug(f'Warmup decoding batch_size={batch_size} done.')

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
                and not getattr(inputs, 'is_mixed_batch', False)
                and inputs.logits_indices is not None and inputs.seq_logit_length is not None)

    def _requires_all_logits(self, inputs: ModelInputs, *, return_logits: bool = False,
                             return_ce_loss: bool = False) -> bool:
        """Whether the target model must retain full uncompacted prompt
        logits."""
        memdecode_agent = getattr(self, 'memdecode_agent', None)
        spec_agent = getattr(self, 'spec_agent', None)
        shares_target = getattr(spec_agent, 'shares_target_weights', False) is True
        internal_spec = (getattr(getattr(self, 'cache_config', None), 'bounded_swa', False)
                         and not getattr(inputs, 'swa_force_exact', False)
                         and spec_agent is not None and spec_agent.is_enabled())
        return bool(
            return_ce_loss
            or memdecode_agent is not None
            or (return_logits and (getattr(inputs, 'swa_force_exact', False)
                                   or not (shares_target or internal_spec)))
        )

    async def _async_model_forward(
        self,
        inputs: ModelInputs,
        return_logits: bool,
        cache_inputs: CacheCheckpointInputs | None = None,
        *,
        return_ce_loss: bool = False,
    ):
        """Model forward."""
        memdecode_agent = getattr(self, 'memdecode_agent', None)
        if memdecode_agent is not None and return_logits:
            raise RuntimeError('MemDecode does not support returned prompt logits yet.')

        ret = await self.async_forward(
            inputs,
            cache_inputs=cache_inputs,
            require_all_logits=BaseModelAgent._requires_all_logits(
                self,
                inputs,
                return_logits=return_logits,
                return_ce_loss=return_ce_loss,
            ),
        )
        if self._is_prefill_input_logprobs(inputs):
            # This is the only lm-head projection for scoring: return before
            # the ordinary all/sampling-logits projection below.
            ret['logits'] = self._get_input_logits(ret['hidden_states'][0], inputs)
            return ret

        if getattr(inputs, 'is_mixed_batch', False):
            # Keep the complete hidden/aux stream for the draft context.
            if self.spec_agent.is_enabled():
                hidden, ret = self.spec_agent.update_main_model_outputs(ret, inputs)
            else:
                hidden = ret['hidden_states'].index_select(1, inputs.logits_indices)
            ret['logits'] = self.get_logits(hidden)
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
            if self.misc_config.logprobs_mode == 'processed_logprobs':
                input_logits = input_logits.log_softmax(dim=-1, dtype=torch.float32)
            elif self.misc_config.logprobs_mode == 'raw_logprobs':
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

    async def async_sampling_logits(self, logits: torch.Tensor | None, inputs: ModelInputs,
                                    extra_inputs: ExtraInputs, sampling_inputs: SamplingInputs):
        """Sample the last row for AR or use the full target logits in
        speculative inputs."""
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

    def _reset_d2h_buffers(self):
        # Replace the pools. A consumer already awaiting an event keeps its
        # old pool alive but cannot put its buffers into a new generation.
        # Unfinished copies discarded at shutdown are protected by PyTorch's
        # pinned allocator events and record_stream on the GPU sources.
        self._d2h_ar_free_buffers = deque(maxlen=4)
        self._d2h_spec_free_buffers = deque(maxlen=4)
        self._d2h_slots = {}

    def _stage_decode_output(self, output: BatchedOutputs, ready: torch.cuda.Event):
        """Queue a light result behind its producer without delaying the next
        forward."""
        stream = getattr(self, '_d2h_stream', None)
        ids = output.next_token_ids
        if (stream is None or ids is None or not ids.is_cuda or ids.ndim not in (1, 2)
                or output.stopped is None or output.stop_pos is None or output.logits is not None
                or output.logprobs is not None or output.all_routed_experts is not None
                or output.ce_loss is not None or output.decode_checkpoint_mask is not None
                or output.kv_connector_output is not None or output.model_metas is not None
                or output.pd_state_ids is not None):
            return ready
        batch = ids.size(0)
        capacity = self.cache_config.max_batches
        if not 0 < batch <= capacity or output.stopped.shape != (batch,) or output.stop_pos.shape != (batch,):
            return ready

        sources = (ids, output.stopped, output.stop_pos)
        extra = output.extra_outputs
        has_drafts = ids.ndim == 2
        if has_drafts:
            drafts = getattr(extra, 'draft_token_ids', None)
            if (drafts is None or drafts.shape != (batch, ids.size(1) - 1)
                    or len(vars(extra)) != 1):
                return ready
            sources += (drafts,)
            pool = self._d2h_spec_free_buffers
        else:
            if extra is not None and vars(extra):
                return ready
            pool = self._d2h_ar_free_buffers
        vlen = output.verified_lengths
        if vlen is not None:
            if vlen.shape != (batch,):
                return ready
            sources += (vlen,)
        if any(t.device != ids.device for t in sources):
            return ready

        buffers = pool.pop() if pool else None
        if buffers is None or len(buffers) != len(sources) or any(
                dst.dtype != src.dtype or dst.shape[1:] != src.shape[1:] or dst.size(0) < batch
                for dst, src in zip(buffers, sources)):
            buffers = tuple(torch.empty((capacity, *src.shape[1:]), dtype=src.dtype, device='cpu', pin_memory=True)
                            for src in sources)
        stream.wait_event(ready)
        with torch.cuda.stream(stream):
            for dst, src in zip(buffers, sources):
                dst[:batch].copy_(src, non_blocking=True)
                src.record_stream(stream)
            done = torch.cuda.Event()
            done.record(stream)
        self._d2h_slots[id(output)] = (buffers, pool, batch, has_drafts, vlen is not None)
        return done

    def _push_output(self, output: BatchedOutputs):
        """Push output."""
        if _envs.dp_prefill_period > 1 and self.dist_config.dp > 1:
            # Last nonempty collective, including when this reply only
            # reports connector progress. All-dummy polls leave it unchanged.
            output.dp_schedule_round = self._dp_schedule_round
        event = torch.cuda.Event()
        event.record()
        self._out_que.put_nowait((output, self._stage_decode_output(output, event)))

    @contextmanager
    def _broadcast_next_token(self, next_token_ids: torch.Tensor, extra_inputs: ExtraInputs, enable: bool = True):
        if not enable:
            yield
            return

        dist_ctx = self.dist_ctx
        with self.agent_strategy.broadcast_next_token(next_token_ids, extra_inputs, dist_ctx) as handle:
            yield handle

    @record_function('prepare_dp')
    async def _prepare_dp_v1(
        self,
        inputs: ModelInputs,
        verification: PackedBatch | None = None,
        *,
        planned_num_tokens: int | None = None,
        av: Any = None,
        extra_inputs_box: list | None = None,
        slots_cpu: np.ndarray | None = None,
        guided_active: bool = False,
        require_all_logits: bool = False,
    ):
        """Prepare dp.

        If all inputs are dummy inputs, skip forward. If any of the inputs is prefill, then do prefill. Set padding
        batch size for decoding.
        """
        world_size = self.dist_config.world_size
        is_decoding = inputs.is_decoding
        raw_num_tokens = inputs.input_ids.numel()
        num_tokens = int(planned_num_tokens) if planned_num_tokens is not None else raw_num_tokens
        is_dummy = inputs.is_dummy
        is_spec_enabled = self.spec_agent.is_enabled()
        is_microbatch_enabled = self.enable_microbatch

        # gather dp forward metadata
        batch_size = inputs.seq_length.numel()
        is_sleeping = self.state.is_sleeping
        is_block_spec_enabled = self.spec_agent.get_proposal_method() == ProposalMethod.DIFFUSION
        mixed_enabled = (getattr(getattr(self, 'cache_config', None), 'enable_mixed_prefill_decode', False)
                         and getattr(self, 'memdecode_agent', None) is None)
        plan_draft = getattr(self.spec_agent, 'get_planned_draft_num_tokens', None)
        draft_num_tokens = None
        if is_spec_enabled:
            draft_num_tokens = plan_draft(inputs) if plan_draft is not None else raw_num_tokens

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
        if mixed_enabled:
            raw_model = getattr(self.patched_model, 'get_model', lambda: self.patched_model)()
            get_tokens = getattr(raw_model, 'get_post_cut_num_tokens', None)
            if get_tokens is None:
                post_cut = num_tokens
            elif require_all_logits:
                params = inspect.signature(get_tokens).parameters
                accepts_kw = ('require_all_logits' in params
                              or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()))
                post_cut = get_tokens(inputs, require_all_logits=True) if accepts_kw else num_tokens
            else:
                post_cut = get_tokens(inputs)
            dp_forward_meta.post_cut_num_tokens = post_cut
            dp_forward_meta.is_mixed_batch = inputs.is_mixed_batch
            k = batch_size if is_decoding else inputs.num_decode_seqs
            dp_forward_meta.num_decode_seqs = 0 if is_dummy else k
            active = inputs.draft_batch_size()
            dp_forward_meta.num_final_prefill_seqs = active - dp_forward_meta.num_decode_seqs
            dp_forward_meta.block_query_ready = active > 0
            prepare = getattr(raw_model, 'prepare_mixed_dp_meta', None)
            if prepare is not None:
                prepare(inputs, dp_forward_meta)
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
            is_mixed_enabled=mixed_enabled,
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
            is_block_spec_enabled=is_block_spec_enabled, is_mixed_enabled=mixed_enabled,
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
            if av is not None:
                padding_batch_size = max(all_batch_sizes)
                meta = self.patched_model.get_meta()
                meta.padding_batch_size = padding_batch_size
                logger.debug(f'padding_batch_size={padding_batch_size}')
                max_width = self.spec_agent.num_spec_tokens + 1
                active_q_avgs = [
                    nt // bs
                    for nt, bs, dm in zip(all_num_tokens, all_batch_sizes, gathered_meta.is_dummy.tolist())
                    if not dm and bs > 0
                ]
                global_q_avg = max(active_q_avgs) if active_q_avgs else max_width
                global_q_avg = max(1, min(int(global_q_avg), max_width))
                all_num_tokens = [bs * global_q_avg for bs in all_batch_sizes]
                if global_q_avg < max_width:
                    if inputs.is_decoding and not inputs.is_dummy:
                        cur_extra = extra_inputs_box[0] if extra_inputs_box is not None else None
                        inputs, new_extra = av.pack_verify_inputs(
                            inputs,
                            cur_extra,
                            dist_ctx=self.dist_ctx,
                            slots_cpu=slots_cpu,
                            forced_draft_budget=batch_size * (global_q_avg - 1),
                            guided_active=guided_active,
                        )
                        if extra_inputs_box is not None:
                            extra_inputs_box[0] = new_extra
                    elif inputs.is_dummy and inputs.is_decoding:
                        trimmed_n = batch_size * global_q_avg
                        inputs = inputs.clone(
                            input_ids=inputs.input_ids[:, :trimmed_n].contiguous(),
                            seq_length=inputs.seq_length.new_full((batch_size,), global_q_avg),
                            max_q_seqlen=(1 if global_q_avg == 1 else max_width),
                            target_position_ids=None,
                        )
            else:
                if verification is None:
                    padding_batch_size = self.spec_agent.get_padding_batch_size(max(all_num_tokens))
                else:
                    padding_batch_size = max(all_batch_sizes) if verification.full_block else max(all_num_tokens)
                meta = self.patched_model.get_meta()
                meta.padding_batch_size = padding_batch_size
                logger.debug(f'padding_batch_size={padding_batch_size}')
        elif (
            av is not None
            and planned_num_tokens is not None
            and inputs.is_decoding
            and not inputs.is_dummy
            and planned_num_tokens < raw_num_tokens
        ):
            cur_extra = extra_inputs_box[0] if extra_inputs_box is not None else None
            inputs, new_extra = av.pack_verify_inputs(
                inputs,
                cur_extra,
                dist_ctx=self.dist_ctx,
                slots_cpu=slots_cpu,
                forced_draft_budget=max(0, int(planned_num_tokens) - batch_size),
                guided_active=guided_active,
            )
            if extra_inputs_box is not None:
                extra_inputs_box[0] = new_extra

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
        query_batches = tuple(all_batch_sizes)
        if mixed_enabled:
            meta = inputs.dp_meta
            meta.dp_is_mixed_batch = gathered_meta.any_mixed_batch
            # Microbatching is agreed by this same exchange. If enabled, all
            # ranks keep their full rows even if a local layout was trimmable.
            meta.dp_post_cut_num_tokens = tuple(
                all_num_tokens if inputs.enable_microbatch else gathered_meta.all_post_cut_num_tokens)
            meta.dp_num_decode_seqs = tuple(gathered_meta.all_num_decode_seqs)
            meta.dp_num_final_prefill_seqs = tuple(gathered_meta.all_num_final_prefill_seqs)
            query_batches = tuple(k + f for k, f in zip(meta.dp_num_decode_seqs, meta.dp_num_final_prefill_seqs))
        if is_block_spec_enabled:
            from lmdeploy.pytorch.spec_decode.block_parallel import BlockDraftStepPlan
            inputs.dp_meta.block_plan = BlockDraftStepPlan(
                query_batches, tuple(gathered_meta.block_query_ready.tolist()), global_is_decoding)
        inputs = self.patched_model.update_inputs(inputs)
        return inputs, is_all_sleeping

    def _retain_decode_block_table(self, delta: ModelInputsDelta):
        """Keep the source pointer stable across certified appends.

        H2D may be prefetched on a different stream. Only the forward stream can update retained storage, after the
        previous graph has consumed it. The complete incoming table remains a fallback on any discontinuity.
        """
        table = delta.block_offsets
        rows, cols = table.shape
        buf = self._decode_block_buffer
        previous = self.step_inputs.model_inputs
        start = 0
        if (buf is None or buf.size(0) != rows or buf.size(1) < cols
                or buf.device != table.device or buf.dtype != table.dtype):
            # Reserve a few more columns for subsequent block boundaries.
            buf = table.new_empty((rows, (cols // 32 + 1) * 32))
            self._decode_block_buffer = buf
        elif (delta.block_table_parent_version and previous.block_table_version == delta.block_table_parent_version
              and previous.block_offsets.data_ptr() == buf.data_ptr()):
            start = delta.block_copy_col_start
        buf[:, start:cols].copy_(table[:, start:])
        delta.block_offsets = buf[:, :cols]

    def _get_inputs_from_delta(
        self,
        delta: ModelInputsDelta,
        sampling_inputs: SamplingInputs,
    ):
        """Get inputs from delta."""
        if getattr(sampling_inputs, 'reuse_static', False):
            cached = getattr(self.step_inputs, '_cached_sampling_inputs', None)
            if (cached is None or not delta.is_identity or delta.indices is not None
                    or cached.batch_size != sampling_inputs.batch_size or cached.batch_size != delta.batch_size):
                raise RuntimeError('Static SamplingInputs reuse requires a matching retained decode batch.')
            if not cached.static_cache_epoch or cached.static_cache_epoch != sampling_inputs.static_cache_epoch:
                raise RuntimeError('Static SamplingInputs epoch mismatch.')
            sampling_inputs = cached
        elif delta.is_identity:
            self.step_inputs._cached_sampling_inputs = sampling_inputs if sampling_inputs.static_cache_epoch else None
        if (delta.is_identity and delta.block_offsets is not None and delta.block_table_version
                and getattr(getattr(self, 'patched_model', None), 'supports_deferred_step_meta', False)):
            self._retain_decode_block_table(delta)
        self.step_inputs.apply_delta(delta)
        inputs = self.step_inputs.model_inputs
        extra_inputs = self.step_inputs.extra_inputs
        stopping_criteria = self.step_inputs.stopping_criteria
        sampling_inputs.update_delta(self.step_inputs.sampling_delta)
        return inputs, extra_inputs, stopping_criteria, sampling_inputs

    def _restore_chunk_metas(self, inputs):
        layout = inputs.prefill_layout
        # Cancelled requests need no cleanup-only distributed forward.
        if not layout.keys:
            return
        live = set(layout.active_keys)
        self._chunk_model_metas = {key: meta for key, meta in self._chunk_model_metas.items() if key in live}
        metas = inputs.model_metas or [None] * len(layout.keys)
        inputs.model_metas = [self._chunk_model_metas.get(key, meta) for key, meta in zip(layout.keys, metas)]

    def _save_chunk_metas(self, inputs, metas):
        layout = inputs.prefill_layout
        for j, key in enumerate(layout.keys):
            if j in layout.final_rows:
                self._chunk_model_metas.pop(key, None)
            elif metas is not None:
                self._chunk_model_metas[key] = metas[j]

    def _prepare_inputs_mixed(self, prefill_inputs, delta, sampling_inputs, stopping_criteria, extra_inputs):
        self._reindex_av_slots(delta)
        self.step_inputs.apply_delta(delta)
        dense = self.step_inputs.model_inputs
        k = prefill_inputs.num_decode_seqs
        sampling_inputs.overlay_decode_delta(self.step_inputs.sampling_delta, k)
        self._restore_chunk_metas(prefill_inputs)
        decode, extra = dense, self.step_inputs.extra_inputs
        prepare = getattr(self.spec_agent, 'prepare_mixed_verification', None)
        if prepare is not None:
            policy = sampling_inputs.select_rows(slice(k))
            if getattr(self.spec_agent, 'adaptive_verification', None) is not None:
                policy.verification_slots_cpu = self._av_decode_slots_cpu
            decode, extra = prepare(dense, extra, policy)
        inputs = pack_mixed_model_inputs(decode, prefill_inputs)
        state = _MixedStepState(dense, decode, extra, self.step_inputs.stopping_criteria,
                                prefill_inputs, extra_inputs, stopping_criteria)
        return inputs, state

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

        if getattr(getattr(inputs, 'prefill_layout', None), 'keys', ()):
            self._restore_chunk_metas(inputs)
            return inputs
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
                                            last_logits: torch.Tensor | None,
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
                                            av_slots_cpu: np.ndarray | None = None,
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

        layout = getattr(extra_inputs, 'verification_layout', None)
        (next_token_ids, logprobs, output_token_ids, extra_inputs) = await self.async_sampling_logits(
            last_logits, inputs, extra_inputs, sampling_inputs)
        # Rejection and stopping both precede target rollback and draft KV
        # materialization. The existing TP packet carries the leader's stop.
        if not inputs.is_dummy:
            stopped, stop_pos, stopping_criteria = stopping_criteria.step(
                next_token_ids, sampling_inputs.stop_words, inputs=inputs, extra_inputs=extra_inputs)
            if self.spec_agent.is_enabled():
                extra_inputs.stop_pos = stop_pos
        with self._broadcast_next_token(next_token_ids, extra_inputs, enable=need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        # The DP plan graph can exchange the next votes while the draft
        # query runs. Publish only the prior prediction and post-stop caps.
        # The estimator still consumes the new features only in complete().
        if packed_plan is not None and inputs.is_decoding and not inputs.is_dummy:
            packed_plan.stage_budget(stopping_criteria)
        committed_spec_state = self._commit_model_spec_state(inputs, extra_inputs)
        extra_inputs = await self.spec_agent.async_model_forward(inputs, extra_inputs, sampling_inputs)

        if inputs.is_dummy:
            return inputs, extra_inputs, stopping_criteria, None, next_token_ids, None

        av = getattr(self.spec_agent, 'adaptive_verification', None)
        if av is not None and inputs.draft_batch_size():
            av.record_confidences(getattr(extra_inputs, 'draft_confidences', None), inputs.state_offsets,
                                  slots_cpu=av_slots_cpu)

        # post broadcast for spec agent
        with self.spec_agent.post_broadcast(extra_inputs, self.dist_ctx, need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        self._commit_mtp_replayssm(inputs, extra_inputs)

        if self.spec_agent.is_enabled():
            logits = None

        if (inputs.is_decoding and self.spec_agent.is_enabled()
                and (logprobs is not None or all_routed_experts is not None)):
            # Keep the original rejection result for state rollback, RNG and
            # stop-truncation resume. Only exported target rows are redacted.
            tokens = output_token_ids.reshape(stop_pos.numel(), -1)
            cols = torch.arange(tokens.size(1), device=tokens.device)
            invalid = (tokens < 0) | ((stop_pos[:, None] >= 0) & (cols > stop_pos[:, None]))
            if layout is not None:
                invalid |= cols > layout.verified[:, None]
            invalid = invalid.flatten()
            if logprobs is not None:
                logprobs.mask_invalid_(invalid)
            if all_routed_experts is not None:
                # uint16 index_select/masked_fill are unavailable on some
                # backends. Bitcast the 0xffff sentinel as signed -1.
                dtype = all_routed_experts.dtype
                routes = all_routed_experts.view(torch.int16) if dtype == torch.uint16 else all_routed_experts
                if layout is not None:
                    routes = routes.index_select(0, layout.restore.flatten())
                routes.masked_fill_(invalid[:, None, None], -1)
                all_routed_experts = routes.view(dtype)

        # send output
        logger.debug(f'<ForwardTask> rank[{rank}]: Output')
        extra_outputs = self.agent_strategy.make_extra_outputs(extra_inputs)
        spec_state_committed = committed_spec_state or (
            inputs.is_decoding and getattr(self.spec_agent, 'state_cache_engine', None) is not None
        )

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
                                        ce_loss=ce_loss,
                                        spec_state_committed=spec_state_committed,
                                        target_state_committed=committed_spec_state)

        return inputs, extra_inputs, stopping_criteria, extra_outputs, next_token_ids, batched_output

    async def _step_postprocess_without_output(
        self,
        inputs: ModelInputs,
        last_logits: torch.Tensor | None,
        extra_inputs: ExtraInputs,
        sampling_inputs: SamplingInputs,
        need_broadcast_next: bool,
        av_slots_cpu: np.ndarray | None = None,
    ):
        """Receive the leader's sampled tokens and advance non-output ranks."""
        rank = self.rank
        # Avoid adding the ADInplaceOrView dispatch key to `next_token_ids`,
        # as it can trigger recompilation on different ranks when using torch.compile.
        next_token_ids, extra_inputs = self.agent_strategy.make_dummy_next_token(inputs, last_logits, extra_inputs)

        # broadcast next token for TP > 1
        with self._broadcast_next_token(next_token_ids, extra_inputs, enable=need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        target_committed = self._commit_model_spec_state(inputs, extra_inputs)
        extra_inputs = await self.spec_agent.async_model_forward(inputs, extra_inputs, sampling_inputs)
        if self.spec_agent.is_enabled() and extra_inputs is not None:
            extra_inputs.target_state_committed = target_committed

        if inputs.is_dummy:
            return inputs, next_token_ids, extra_inputs,  None

        av = getattr(self.spec_agent, 'adaptive_verification', None)
        if av is not None and inputs.draft_batch_size():
            av.record_confidences(getattr(extra_inputs, 'draft_confidences', None), inputs.state_offsets,
                                  slots_cpu=av_slots_cpu)

        # post broadcast for spec agent
        with self.spec_agent.post_broadcast(extra_inputs, self.dist_ctx, need_broadcast_next):
            logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids')

        self._commit_mtp_replayssm(inputs, extra_inputs)

        if self.spec_agent.is_enabled():
            next_token_ids = extra_inputs.next_token_ids

        extra_outputs = self.agent_strategy.make_extra_outputs(extra_inputs)

        return inputs, next_token_ids, extra_inputs, extra_outputs

    def _commit_model_spec_state(self, inputs: ModelInputs, extra_inputs: ExtraInputs) -> bool:
        """Commit accepted target speculative state and roll back rejected
        suffix."""
        spec_agent = getattr(self, 'spec_agent', None)
        num_spec = getattr(spec_agent, 'num_spec_tokens', 0) if spec_agent is not None else 0
        if (num_spec <= 0 or not inputs.is_decoding or inputs.is_dummy
                or self.state_cache_engine is None):
            return False
        if getattr(getattr(self, 'cache_config', None), 'swa_alignment', 0):
            return self._commit_swa_decode(inputs, extra_inputs)
        rejected = getattr(extra_inputs, 'num_rejected_tokens', None)
        if rejected is None:
            raise RuntimeError('Speculative state commit requires broadcast rejection counts.')
        raw = ((num_spec + 1) - rejected.to(dtype=inputs.seq_length.dtype)).clamp_min(0)
        accepted = effective_accepted_lengths(torch.minimum(raw, inputs.seq_length),
                                              getattr(extra_inputs, 'stop_pos', None))
        return self._commit_accepted_state(inputs, extra_inputs, accepted)

    def _commit_accepted_state(self, inputs, extra_inputs, accepted_lengths):
        target = self.patched_model
        if hasattr(target, 'get_model'):
            target = target.get_model()
        commit_fn = getattr(target, 'commit_spec_state', None)
        if commit_fn is None:
            return False
        committed = commit_fn(
            self.state_cache_engine.named_state_caches,
            inputs.state_offsets,
            inputs.history_lengths,
            inputs.seq_length,
            accepted_lengths,
        )
        # A legacy void hook can report a normal commit. Truncated saves
        # require explicit confirmation that the rollback actually happened.
        return committed is True or (committed is None and getattr(extra_inputs, 'stop_pos', None) is None)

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

    def _commit_swa_decode(self, inputs, extra_inputs, output=None):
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
        hot = getattr(getattr(self, 'state_cache_engine', None), 'hot_swa', None)
        committed = False
        rejected = getattr(extra_inputs, 'num_rejected_tokens', None)
        accepted = inputs.seq_length
        if rejected is not None:
            # AV counts rejections against the logical width. Stop positions
            # already travelled in the same TP packet as those counts.
            spec = getattr(self, 'spec_agent', None)
            width = spec.num_spec_tokens + 1 if spec is not None and spec.is_enabled() else inputs.seq_length
            logical = (width - rejected.reshape_as(accepted)).clamp_min(0).to(accepted.dtype)
            accepted = torch.minimum(logical, inputs.seq_length)
            stop = getattr(extra_inputs, 'stop_pos', None)
            if output is not None:
                stop = getattr(output, 'stop_pos', None)
            if stop is not None:
                stop = stop.reshape_as(accepted).to(accepted.dtype)
            else:
                stop = torch.full_like(accepted, -1)
            if getattr(extra_inputs, 'stop_pos', None) is None and self.dist_config.attn_tp > 1:
                # Imported decode may supply only a leader-side output.
                group = self.dist_ctx.attn_tp_group.gpu_group
                dist.broadcast(stop, src=dist.get_global_rank(group, 0), group=group)
            stopped = stop >= 0
            accepted = effective_accepted_lengths(accepted, stop)
            inactive = (inputs.state_offsets.reshape_as(accepted) < 0) | (inputs.seq_length <= 0)
            stopped = stopped | inactive
            accepted = accepted.masked_fill(inactive, 0)
            extra_inputs.effective_accepted = accepted
            extra_inputs.swa_stopped = stopped
            committed = self._commit_accepted_state(inputs, extra_inputs, accepted)
        if hot is not None and getattr(inputs, 'may_cross_swa_boundary', True):
            window = swa_window_cache(self.state_cache_engine.named_state_caches)
            hot.capture_decode(window, inputs.state_offsets, inputs.history_lengths, accepted, self.stream)
        return committed

    def _save_decode_checkpoints(self, cache_inputs: CacheCheckpointInputs, inputs: ModelInputs,
                                 output: BatchedOutputs | None, extra_inputs: ExtraInputs | None = None) -> None:
        """Freeze states on the forward stream using one TP-consistent
        acceptance mask."""
        plan = cache_inputs.decode_save_plan
        spec_state_engine = getattr(getattr(self, 'spec_agent', None), 'state_cache_engine', None)
        if self.need_output:
            cache_backend = get_backend().get_cache_backend()
            mask = cache_backend.get_decode_save_mask(
                plan, inputs.history_lengths, inputs.seq_length, output.next_token_ids, output.stop_pos,
                is_decoding=inputs.is_decoding, lookahead=self.cache_config.prefix_cache_token_lookahead)
            if inputs.ssm_state_meta is None and inputs.is_decoding:
                # Unlike compact banks, a mutable ring holds only its final
                # boundary. Refuse truncated saves without a target rollback.
                tokens = output.next_token_ids.view(inputs.history_lengths.numel(), -1)
                if tokens.size(1) > 1 or spec_state_engine is not None:
                    raw = (tokens >= 0).sum(dim=1)
                    effective = effective_accepted_lengths(raw, output.stop_pos)
                    rows = plan[0]
                    valid = (plan[1] == inputs.history_lengths[rows] + effective[rows])
                    if not output.target_state_committed:
                        valid &= effective[rows] == inputs.seq_length[rows]
                    mask &= valid
        else:
            # A follower can veto a save if it did not roll back. It may
            # still retain a boundary that consumed the entire forward.
            mask = torch.ones(plan.size(1), dtype=torch.bool, device=plan.device)
            if (inputs.ssm_state_meta is None and inputs.is_decoding
                    and not getattr(extra_inputs, 'target_state_committed', False)):
                rows = plan[0]
                mask &= plan[1] == inputs.history_lengths[rows] + inputs.seq_length[rows]
        dist_ctx = get_dist_manager().current_context()
        if dist_ctx.dist_config.attn_tp > 1:
            group = dist_ctx.attn_tp_group.gpu_group
            # One device collective intersects leader eligibility with every
            # rank's rollback proof. No host read and no extra TP broadcast.
            dist.all_reduce(mask, op=dist.ReduceOp.MIN, group=group)
        if inputs.ssm_state_meta is not None:
            outputs = inputs.ssm_state_meta.output_state_ids
            rows = plan[0]
            offsets = (plan[1] - inputs.history_lengths[rows] - 1).clamp(0, outputs.shape[1] - 1)
            plan[2].copy_(outputs[rows, offsets])
        self.state_cache_engine.copy_decode_slots(plan, mask)
        if spec_state_engine is not None:
            spec_state_engine.copy_decode_slots(plan, mask)
        if output is not None:
            output.decode_checkpoint_mask = mask

    def _reindex_av_slots(self, delta: ModelInputsDelta):
        """Track the worker's retained row order without reading device slot
        IDs."""
        if self._av_decode_slots_cpu is None or getattr(delta, 'is_identity', False):
            return
        indices = delta.indice_cpu
        self._av_decode_slots_cpu = self._av_decode_slots_cpu[indices] if indices is not None else None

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
        _av_prefill_slots_cpu: np.ndarray | None = None,
    ):
        """Async forward task."""
        if getattr(self, '_bundled_update_pending', False) and (
                delta is not None or (inputs is not None and not inputs.is_dummy)):
            raise RuntimeError('Cannot serve a partially updated target/draft pair.')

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

        mixed = None
        if inputs is not None and not inputs.is_dummy and getattr(inputs, 'is_mixed_batch', False):
            inputs, mixed = self._prepare_inputs_mixed(inputs, delta, sampling_inputs, stopping_criteria, extra_inputs)
            av = getattr(self.spec_agent, 'adaptive_verification', None)
            if av is not None and inputs.prefill_layout.final_rows:
                slots = _av_prefill_slots_cpu
                if slots is None or self._av_decode_slots_cpu is None:
                    self._av_decode_slots_cpu = None
                else:
                    final_slots = slots[list(inputs.prefill_layout.final_rows)]
                    av.reset_slots(final_slots)
                    self._av_decode_slots_cpu = np.concatenate((self._av_decode_slots_cpu, final_slots))
        elif inputs is None:
            # decoding step, update prev_inputs with delta
            need_update_inputs = True
            assert delta is not None
            self._reindex_av_slots(delta)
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
            av_prefill = getattr(getattr(self, 'spec_agent', None), 'adaptive_verification', None)
            if (av_prefill is not None and not inputs.is_decoding and _av_prefill_slots_cpu is not None
                    and inputs.draft_batch_size()):
                av_prefill.reset_slots(_av_prefill_slots_cpu)
            if delta is not None and self.step_inputs.model_inputs is not None:
                self._reindex_av_slots(delta)
            # Propagate the batch maximum for callers that bypass scheduler metadata.
            cache = getattr(self, 'cache_config', None)
            if getattr(cache, 'bounded_swa', False) and getattr(sampling_inputs, 'max_num_logprobs', -1) >= 0:
                transfer = getattr(cache, 'kv_transfer_config', None)
                extra = getattr(transfer, 'kv_connector_extra_config', None) or {}
                if (getattr(cache, 'swa_exact_on_logprobs', False)
                        or getattr(cache, 'rl_weight_versioning', False)
                        or extra.get('swa_exact_on_logprobs')
                        or extra.get('rl_weight_versioning')
                        or _envs.env_to_bool('LMDEPLOY_V41_EXACT_SWA_ON_LOGPROBS')):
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

        if getattr(getattr(self, 'cache_config', None), 'enable_mixed_prefill_decode', False) and inputs.is_decoding:
            inputs.num_decode_seqs = inputs.seq_length.numel()
        spec_agent = getattr(self, 'spec_agent', None)
        av = getattr(spec_agent, 'adaptive_verification', None)
        plan = None
        if getattr(spec_agent, 'packed_verification', None) is not None:
            plan, inputs = await spec_agent.prepare_verification(
                self, inputs, extra_inputs, stopping_criteria, delta, sampling_inputs)
        guided_active = bool(
            av is not None and sampling_inputs is not None
            and (any(rf is not None for rf in (getattr(sampling_inputs, 'response_formats', None) or ()))
                 or any(getattr(sampling_inputs, 'logits_processors', None) or ()))
        )
        unpacked_inputs = None
        dp_handled_av = False
        if dp > 1:
            # update inputs for dp
            req_all_logits = BaseModelAgent._requires_all_logits(
                self,
                inputs,
                return_logits=return_logits or return_ce_loss,
                return_ce_loss=return_ce_loss,
            )
            dp_extra = {'require_all_logits': True} if req_all_logits else {}
            if av is not None:
                if inputs.is_decoding and not inputs.is_dummy:
                    unpacked_inputs = inputs
                slots_cpu = (
                    self._av_decode_slots_cpu
                    if (self._av_decode_slots_cpu is not None
                        and len(self._av_decode_slots_cpu) == int(inputs.seq_length.numel()))
                    else None
                )
                planned_num_tokens = None
                if (
                    inputs.is_decoding
                    and not inputs.is_dummy
                    and not guided_active
                    and int(inputs.input_ids.numel()) == int(inputs.seq_length.numel()) * av.max_width
                ):
                    bs = int(inputs.seq_length.numel())
                    local_budget = av.select_decode_budget(
                        inputs, dist_ctx=self.dist_ctx, slots_cpu=slots_cpu, guided_active=False
                    )
                    planned_num_tokens = bs + max(0, int(local_budget))
                extra_inputs_box = [extra_inputs]
                inputs, is_all_sleeping = await self._prepare_dp_v1(
                    inputs,
                    planned_num_tokens=planned_num_tokens,
                    av=av,
                    extra_inputs_box=extra_inputs_box,
                    slots_cpu=slots_cpu,
                    guided_active=guided_active,
                    **dp_extra,
                )
                extra_inputs = extra_inputs_box[0]
                extra_inputs_box.clear()
                dp_handled_av = True
            elif plan is not None:
                inputs, is_all_sleeping = await self._prepare_dp_v1(inputs, plan, **dp_extra)
            else:
                inputs, is_all_sleeping = await self._prepare_dp_v1(inputs, **dp_extra)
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
        if cache_inputs is not None and not inputs.is_dummy and spec_agent is not None:
            mtp_cache_engine = getattr(spec_agent, 'cache_engine', None)
            if mtp_cache_engine is not None:
                _restore_cache_checkpoint(inputs, cache_inputs, mtp_cache_engine,
                                          getattr(spec_agent, 'state_cache_engine', None))
        if av is not None and not dp_handled_av and inputs.is_decoding and not inputs.is_dummy:
            unpacked_inputs = inputs
            slots_cpu = (
                self._av_decode_slots_cpu
                if (self._av_decode_slots_cpu is not None
                    and len(self._av_decode_slots_cpu) == int(inputs.seq_length.numel()))
                else None
            )
            inputs, extra_inputs = av.pack_verify_inputs(
                inputs, extra_inputs, dist_ctx=self.dist_ctx, slots_cpu=slots_cpu, guided_active=guided_active
            )
        fwd_kwargs = {'cache_inputs': cache_inputs}
        if return_ce_loss:
            fwd_kwargs['return_ce_loss'] = True
        output = await self._async_model_forward(
            inputs,
            return_logits=return_logits or return_ce_loss,
            **fwd_kwargs,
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

        model_metas = output.get('model_metas')
        publication_slots = getattr(self, '_av_decode_slots_cpu', None) if need_update_inputs else _av_prefill_slots_cpu
        if mixed is not None:
            batched_output = await self._shield_postprocess(
                mixed.finish(self, inputs, output, sampling_inputs, need_broadcast_next, all_routed_experts))
        else:
            logits = output['logits'][0]  # [bs, seq, prob] -> [seq, prob]
            seq_length = output.get('seq_length', inputs.seq_length)
            last_logits = None if self.spec_agent.is_enabled() else self._slice_outs(logits, seq_length)
            extra_inputs = self.agent_strategy.slice_extra_inputs(extra_inputs, inputs, output)

        if mixed is None and self.need_output:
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
                    av_slots_cpu=publication_slots,
                    packed_plan=plan if plan_graph is not None else None,
                ))
        elif mixed is None:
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
                    av_slots_cpu=publication_slots,
                ))

        if mixed is None and getattr(getattr(self, 'cache_config', None), 'swa_alignment', 0):
            if not inputs.is_decoding or not self.spec_agent.is_enabled():
                self._commit_swa_decode(inputs, extra_inputs, batched_output)
            elif batched_output is not None and not inputs.is_dummy:
                accepted = extra_inputs.effective_accepted
                tokens = batched_output.next_token_ids.reshape(accepted.numel(), -1)
                positions = torch.arange(tokens.size(1), device=tokens.device)
                batched_output.next_token_ids = tokens.masked_fill(positions >= accepted[:, None], -1).view_as(
                    batched_output.next_token_ids)

        if plan is not None:
            if mixed is not None:
                plan.complete(self.step_inputs.extra_inputs, batched_output, self.step_inputs.stopping_criteria)
            else:
                plan.complete(extra_inputs, batched_output, stopping_criteria)
        if cache_inputs is not None and cache_inputs.decode_save_plan is not None:
            self._save_decode_checkpoints(cache_inputs, inputs, batched_output, extra_inputs)

        # Partial checkpoints share logical block/state slot IDs across target
        # and draft. Save the draft only after context materialization completes.
        if mtp_cache_engine is not None:
            _save_cache_checkpoint(inputs, cache_inputs, mtp_cache_engine,
                                   getattr(self.spec_agent, 'state_cache_engine', None))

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

        if mixed is not None:
            return
        layout = getattr(inputs, 'prefill_layout', None)
        if layout is not None and layout.keys:
            self._save_chunk_metas(inputs, model_metas)
            if inputs.is_chunk and not inputs.is_last_chunk:
                return
        if layout is not None and (not inputs.is_chunk or inputs.is_last_chunk) and not layout.final_rows:
            # Direct scoring / zero-generation calls must not add a hidden
            # worker row that the host excluded from its running table.
            return
        sampling_delta = sampling_inputs.get_delta()
        if need_update_inputs:
            # Pass original rectangular decode inputs into step_decode so
            # step_seqlens = (K+1) - num_rejected_tokens advances history_lengths
            # by exact accepted length and keeps rectangular seq_length=[K+1,...].
            step_model_inputs = unpacked_inputs if unpacked_inputs is not None else inputs
            self.step_inputs.step_decode(
                step_model_inputs,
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
            had_decode_inputs = self.step_inputs.model_inputs is not None
            self.step_inputs.merge_prefill(
                inputs,
                extra_inputs,
                stopping_criteria,
                sampling_delta,
                next_token_ids,
                model_metas,
                extra_outputs,
            )
            if _av_prefill_slots_cpu is not None:
                if not had_decode_inputs or self._av_decode_slots_cpu is None:
                    self._av_decode_slots_cpu = _av_prefill_slots_cpu if not had_decode_inputs else None
                else:
                    self._av_decode_slots_cpu = np.concatenate(
                        [self._av_decode_slots_cpu, _av_prefill_slots_cpu], axis=0
                    )
            else:
                self._av_decode_slots_cpu = None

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
            raw_in = forward_inputs.get('inputs')
            if (raw_in is not None and getattr(raw_in, 'state_offsets', None) is not None
                    and not raw_in.state_offsets.is_cuda):
                forward_inputs_cuda['_av_prefill_slots_cpu'] = raw_in.state_offsets.detach().numpy().copy()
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

    def _discard_outputs(self):
        self._reset_d2h_buffers()
        queue = getattr(self, '_out_que', None)
        if queue is not None:
            while not queue.empty():
                queue.get_nowait()

    def _drain_queues(self):
        """Drain all internal queues to discard stale forward data."""
        self._clear_queues()

    def _clear_queues(self):
        self._discard_outputs()
        for q in (self._pre_in_que, self._in_que):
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
        """Wait for the output copy and publish CPU tensors independent of the
        staging pool."""
        assert self._out_que is not None, ('Please start backendground task before forward.')
        out = await self._out_que.get()
        if out is None:
            return dict()

        out, event = out
        # Take ownership before yielding. Cancellation must never recycle an
        # in-flight slot or leave its object ID in the lookup table.
        slot = getattr(self, '_d2h_slots', {}).pop(id(out), None)
        if not event.query():
            # Avoid timer-based polling while keeping the event loop responsive.
            await asyncio.to_thread(event.synchronize)
        with torch.inference_mode(), record_function('outputs_D2H'):
            if slot is None:
                with torch.cuda.stream(getattr(self, '_d2h_stream', None) or self.out_stream):
                    event.wait()
                    out = out.to_cpu()
            else:
                buffers, pool, batch, has_drafts, has_vlen = slot
                # Published tensors must outlive this pool slot, including
                # asynchronous serialization and any caller-held views.
                values = [buf[:batch].clone() for buf in buffers]
                out.next_token_ids, out.stopped, out.stop_pos = values[:3]
                if has_drafts:
                    out.extra_outputs = copy(out.extra_outputs)
                    out.extra_outputs.draft_token_ids = values[3]
                if has_vlen:
                    out.verified_lengths = values[-1]
                pool.append(buffers)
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
        validate_moe_backend(self.model_config, moe_backend)

        build_model_ctx = BuildModelContext(language_model_only=self.misc_config.language_model_only,
                                            has_adapters=bool(adapters),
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
            load_model_weights(patched_model, model_path, device=device, runai_config=runai_config)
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
            if getattr(self, '_frozen_draft_offloaded', False):
                self.spec_agent.on_level2_wakeup_restore(self.patched_model)
                self._frozen_draft_offloaded = False
            else:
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
        draft_state = getattr(self.spec_agent, 'state_cache_engine', None)
        if draft_state is not None and not bounded:
            spec = self.spec_agent.specdecode_config
            schema.update(
                draft_state=[asdict(item) for item in spec.model_config.state_cache_specs],
                method=spec.method,
                num_speculative_tokens=spec.num_speculative_tokens,
                target_layer_ids=spec.target_layer_ids,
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
                state_pools = self.state_cache_engine.connector_state_cache_pools
                draft_state = getattr(self.spec_agent, 'state_cache_engine', None)
                if draft_state is not None and not self.cache_config.bounded_swa:
                    if draft_state.cache_config.num_state_caches != self.cache_config.num_state_caches:
                        raise ValueError('Store target and draft must share the same checkpoint slot namespace.')
                    state_pools = (*state_pools, *draft_state.connector_state_cache_pools)
                self.kv_connector.register_kv_caches(
                    self._get_connector_kv_caches(),
                    state_cache_pools=state_pools,
                    **({'cache_schema': self._get_connector_cache_schema()}
                       if (self.model_config.enable_replayssm or draft_state is not None
                           or getattr(self.cache_config, 'swa_alignment', 0)) else {}),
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
        transfer = getattr(self.cache_config, 'kv_transfer_config', None)
        return (transfer is not None and transfer.kv_connector == 'MooncakeStoreConnector'
                and (transfer.kv_connector_extra_config or {}).get('rl_weight_versioning', False))

    def _check_weight_update(self):
        connector = getattr(self, 'kv_connector', None)
        sleeping = getattr(getattr(self, 'state', None), 'is_sleeping', False)
        if not hasattr(self, 'state') and self._rl_store_versioning_enabled():
            sleeping = connector is None
        validate_weight_update(self.cache_config, getattr(self, 'dist_config', None), sleeping,
                               connector_active=type(connector).__name__ == 'MooncakeStoreConnector')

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

    def _shares_target_weights(self) -> bool:
        return getattr(getattr(self, 'spec_agent', None), 'shares_target_weights', False) is True

    @property
    def _draft_weights_updated_in_round(self):
        return getattr(self, '_draft_weights_touched', False)

    def _clear_weight_round(self):
        """Discard per-transaction votes, staging data and the pre-write graph
        signature."""
        self._active_weight_tx_source: tuple[str, str | None, tuple[int, int] | None] | None = None
        self._weight_manifests = (WeightManifest(), WeightManifest())
        self._target_weights_touched = False
        self._draft_weights_touched = False
        self._voted_touched = (False, False)
        self._weight_round_aborted = False
        self._pre_round_rl_store_needs_commit = None
        self._write_vote_confirmed = False
        self._started_weight_roles = set()
        self._aborted_roles = set()
        self._weight_streams_drained = False
        self._weight_graph_signature = None
        self._deferred_engram_embeds: list[tuple[str, torch.Tensor]] = []

    def _bind_weight_source(self, transport: str, group_name: str | None = None,
                            group_token: tuple[int, int] | None = None):
        if getattr(self, '_weight_round_aborted', False) or not hasattr(self, '_weight_manifests'):
            self._clear_weight_round()
        source = (transport, group_name, group_token)
        active = self._active_weight_tx_source
        if active is not None and source != active:
            raise RuntimeError(f'Unfinished weight transaction from {active} cannot accept {source}')
        self._active_weight_tx_source = source

    def get_weight_update_state(self) -> WeightUpdateState:
        """Include empty, unfinished transactions in the admission decision."""
        active = getattr(self, '_active_weight_tx_source', None)
        return self.has_dirty_weight_update(), getattr(self, '_committed_weight_epoch', 0), active and active[:2]

    def has_dirty_weight_update(self) -> bool:
        """Dirty state survives failed retries until a successful commit."""
        return bool(getattr(self, '_dirty_weight_roles', None) or any(self._touched_models())
                    or any(getattr(self, '_voted_touched', ())))

    def _begin_rl_store_weight_update(self):
        """Block KV reuse until the next commit."""
        self._check_rl_store_weights_update()
        if getattr(self, '_weight_round_aborted', False):
            self._clear_weight_round()
        self._write_vote_confirmed = False
        if self._rl_store_versioning_enabled():
            if getattr(self, '_pre_round_rl_store_needs_commit', None) is None:
                self._pre_round_rl_store_needs_commit = getattr(self, '_rl_store_needs_commit', False)
            self._rl_store_needs_commit = True

    def _drain_weight_streams(self):
        """Run once before the first in-place write, after engine admission
        pauses."""
        if getattr(self, '_weight_streams_drained', False):
            return
        if not getattr(getattr(self, 'state', None), 'is_sleeping', False):
            for stream in (getattr(self, 'stream', None), getattr(self, '_d2h_stream', None)):
                if stream is not None:
                    stream.synchronize()
        hot = getattr(getattr(self, 'state_cache_engine', None), 'hot_swa', None)
        if hot is not None:
            hot.drain_events()
        # Expert loaders can replace packed storage with canonical tensors as
        # early as the first bucket, well before the final repack.
        self._weight_graph_signature = self._updated_graph_signature()
        self._weight_streams_drained = True

    def _touched_models(self):
        return (getattr(self, '_target_weights_touched', False), getattr(self, '_draft_weights_touched', False))

    def _abort_updated_models(self, *, abort_pending_offloaded: bool = False) -> None:
        """Invalidate only roles written locally or by a peer during this
        round."""
        self.__dict__.pop('_deferred_engram_embeds', None)
        self._active_weight_tx_source = None
        self._pending_weight_group = None
        self._update_params_ipc_event = self._update_params_ipc_tensor = None
        local = self._touched_models()
        voted = getattr(self, '_voted_touched', (False, False))
        started = set(getattr(self, '_started_weight_roles', ()))
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if hasattr(patched, 'get_model') else patched
        spec_agent = getattr(self, 'spec_agent', None)
        draft = spec_agent.get_model() if hasattr(spec_agent, 'get_model') else None
        targets = (model, draft)
        active_writes = tuple(
            local[role]
            or voted[role]
            or (
                target is not None
                and (role in started or getattr(target, '_in_online_weight_update', False) is True)
                and getattr(target, '_wrote_weights_in_update', False) is True
            )
            for role, target in enumerate(targets)
        )
        pending_roles: set[int] = set()
        if abort_pending_offloaded or any(active_writes):
            pending_roles = set(getattr(self, '_pending_offloaded_roles', ()))
            if abort_pending_offloaded and not pending_roles:
                pending_roles = {role for role, target in enumerate(targets) if target is not None}
            self._pending_weight_version = None
            self._pending_offloaded_restore = False
            self._pending_offloaded_roles = set()
        self._weight_round_aborted = True
        if (any(active_writes) or bool(pending_roles)) and self._shares_target_weights():
            self._bundled_update_pending = True
        aborted = self.__dict__.setdefault('_aborted_roles', set())
        for role, target in enumerate(targets):
            if target is None or role in aborted:
                continue
            if not (active_writes[role] or role in pending_roles):
                # Paired loaders or pre-finalize validation may have started an update
                # without writing a parameter locally; close it cleanly without invalidating.
                if (
                    (role in started or getattr(target, '_in_online_weight_update', False) is True)
                    and getattr(target, '_in_online_weight_update', False) is True
                ):
                    abort = getattr(target, 'abort_weight_update', None)
                    if abort is not None:
                        abort(force=False)
                continue
            aborted.add(role)
            self.__dict__.setdefault('_dirty_weight_roles', set()).add(role)
            abort = getattr(target, 'abort_weight_update', None)
            if abort is not None:
                if (voted[role] and not local[role]
                        and isinstance(getattr(target, '_online_write_generation', None), int)):
                    # A peer wrote even though local pre-validation already
                    # discarded its staging. Invalidate the whole role.
                    abort(force=True)
                else:
                    abort()
        before = getattr(self, '_pre_round_rl_store_needs_commit', None)
        confirmed = (getattr(getattr(self, 'dist_config', None), 'world_size', 1) == 1
                     or getattr(self, '_write_vote_confirmed', False))
        if before is not None and confirmed:
            self._rl_store_needs_commit = (
                before
                or self.has_dirty_weight_update()
                or getattr(self, '_pending_weight_version', None) is not None
            )

    def _commit_updated_models(self) -> None:
        """Mark the most recent finalized online weight update as globally
        committed."""
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        for target in filter(None, (model, spec_model)):
            commit = getattr(target, 'commit_weight_update', None)
            if commit is not None:
                commit()
        self._clear_weight_round()
        self._pending_weight_version = None
        self._pending_offloaded_restore = False
        self._pending_offloaded_roles = set()
        self._pending_weight_group = None
        self._dirty_weight_roles = set()
        self._bundled_update_pending = False
        self._committed_weight_epoch = getattr(self, '_committed_weight_epoch', 0) + 1

    def _has_started_or_buffered_update(self) -> bool:
        """Return whether any role started loading in this round."""
        return bool(getattr(self, '_started_weight_roles', None))

    def _validate_empty_weight_round(self, model) -> None:
        """An empty RPC cannot initialize a model or recover an interrupted
        load."""
        error = None
        active = getattr(self, '_active_weight_tx_source', None)
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        targets = tuple(filter(None, (model, spec_model)))
        if (self.has_dirty_weight_update() or getattr(self, '_weight_round_aborted', False)
                or getattr(self, '_pending_weight_group', None) is not None
                or getattr(self, '_pending_offloaded_restore', False)
                or getattr(self, '_pending_weight_version', None) is not None
                or getattr(self, '_deferred_engram_embeds', None)
                or (active is not None and active[0] != 'update_params')
                or any(
                    getattr(t, '_online_update_aborted', False)
                    or getattr(t, '_in_online_weight_update', False)
                    or getattr(t, '_uncommitted_online_update', False)
                    or getattr(t, '_load_buffers', None)
                    for t in targets)):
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

    def _load_updated_weight_bucket(
        self,
        weights: list[tuple[str, torch.Tensor]],
        op_name: str,
        *,
        ipc_event=None,
        record_manifest: bool = True,
    ):
        """Load one externally supplied bucket into the target and draft
        models."""
        if weights:
            self._begin_rl_store_weight_update()
        else:
            self._check_rl_store_weights_update()
        model = self.patched_model.get_model() if self.patched_model is not None else None
        spec_model = self.spec_agent.get_model()
        try:
            main_weights, draft_weights = self._split_updated_weights(weights)
            for target, target_weights, tag in [(model, main_weights, 'main'),
                                                (spec_model, draft_weights, 'draft')]:
                if target is None or not target_weights:
                    continue
                renamed = list(ModelWeightLoader._rename_weights_iterator(target_weights, target))
                if not renamed:
                    continue
                self._drain_weight_streams()
                # Only clear prior offloaded-restore state once this round actually mutates weights.
                tracks_gen = isinstance(getattr(target, '_online_write_generation', None), int)
                if tracks_gen:
                    self.__dict__.setdefault('_started_weight_roles', set()).add(int(tag == 'draft'))
                before_marker = self._model_write_marker(target)
                begin_upd = getattr(target, 'begin_weight_update', None)
                if begin_upd is not None:
                    begin_upd()
                logger.info(f'{op_name}: {tag}_num_tensors={len(renamed)}')
                wrote = False
                try:
                    target.load_weights(iter(renamed))
                finally:
                    wrote = before_marker is None or self._model_write_marker(target) != before_marker
                    if wrote:
                        self._pending_weight_version = None
                        self._pending_offloaded_restore = False
                        if self._shares_target_weights():
                            self._bundled_update_pending = True
                        if tag == 'main':
                            self._target_weights_touched = True
                        else:
                            self._draft_weights_touched = True
                if record_manifest and (tracks_gen or wrote) and self._has_distributed_error_vote():
                    if not hasattr(self, '_weight_manifests'):
                        self._weight_manifests = (WeightManifest(), WeightManifest())
                    self._weight_manifests[int(tag == 'draft')].extend(target, renamed)
                if ipc_event is not None:
                    ipc_event.record()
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
        flags = self._touched_models()
        if getattr(self, 'spec_agent', None) is not None and self.spec_agent.get_model() is None:
            # A proposer-less TP follower votes on target writes and errors,
            # but cannot attest to writes on a draft it does not own.
            flags = (flags[0], None)
        manifests = getattr(self, '_weight_manifests', ())
        digests = tuple(m.digest() for m in manifests) if manifests else (None, None)
        vote = ((*flags, *digests), local_error)
        votes = [vote] * self.dist_config.world_size
        self._write_vote_confirmed = False
        dist.all_gather_object(votes, vote, group=self.dist_ctx.cpu_group)
        touched = [flags for flags, _ in votes]
        self._voted_touched = tuple(any(flags[i] for flags in touched) for i in range(2))
        self._write_vote_confirmed = True
        if any(self._voted_touched):
            if self._shares_target_weights():
                self._bundled_update_pending = True
            if self._rl_store_versioning_enabled():
                self._rl_store_needs_commit = True
        for rank, (_, error) in enumerate(votes):
            if error is not None:
                return f'rank {rank}: {error}'
        for i, name in enumerate(('target', 'draft')):
            owners = [entry for entry in touched if entry[i] is not None]
            # The same sparse EP bucket can contain only foreign fields
            # on one rank. Compare logical manifests as well as local writes.
            if len({entry[i] for entry in owners}) > 1:
                if any(entry[i + 2] is None or entry[i + 2][2] is not None
                       for entry in owners if not entry[i]):
                    return f'ranks disagree on {name} updates'
            if not WeightManifest.agree([entry[i + 2] for entry in owners]):
                return f'ranks disagree on {name} weight manifest'
        return None

    def _vote_intermediate_bucket(self, local_error: str | None, *, abort_on_error: bool = True):
        """An actor RPC may fail before sending a final marker. Abort peers
        now.

        IPC streams have rank-local bucket counts and vote at handshake end.
        """
        try:
            peer_error = self._gather_first_rank_error(local_error)
            if peer_error is not None:
                raise RuntimeError(f'Weight update failed on {peer_error}')
        except Exception:
            if abort_on_error:
                self._abort_updated_models()
            raise

    def _select_updated_modules(self):
        patched = getattr(self, 'patched_model', None)
        model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
        spec_agent = getattr(self, 'spec_agent', None)
        spec_model = spec_agent.get_model() if spec_agent is not None and hasattr(spec_agent, 'get_model') else None
        bundled = self._shares_target_weights()
        started = getattr(self, '_started_weight_roles', ())
        allow_skip = getattr(spec_agent, 'allows_frozen_weight_skip', None)
        frozen = (bundled and callable(allow_skip) and allow_skip()
                  and 1 not in started and not getattr(self, '_draft_weights_touched', False))
        targets = []
        for target in (model, spec_model):
            if target is None:
                continue
            if target is spec_model and frozen:
                continue
            if (bundled and target is model and 0 not in started and not self._touched_models()[0]
                    and getattr(model, '_weights_materialized', False) is True):
                continue
            targets.append(target)
        return model, spec_model, bundled, targets

    def _prepare_and_validate_updated_modules(self):
        """Run pure-local begin + pair/completeness validation before cross-
        rank load voting."""
        _, spec_model, _, targets = self._select_updated_modules()
        for target in targets:
            begin_upd = getattr(target, 'begin_weight_update', None)
            if begin_upd is not None:
                self.__dict__.setdefault('_started_weight_roles', set()).add(int(target is spec_model))
                begin_upd()
            # Validate transient pairs before the generic two-pass finalizer
            # can refresh (or repack) child modules or run TP collectives.
            validate = getattr(target, 'validate_weight_update', None)
            if validate is not None:
                validate()

    def _finalize_updated_modules(self):
        """Finalize refreshed target and draft weights before graph reuse."""
        model, spec_model, bundled, targets = self._select_updated_modules()
        for target in targets:
            begin_upd = getattr(target, 'begin_weight_update', None)
            if begin_upd is not None:
                self.__dict__.setdefault('_started_weight_roles', set()).add(int(target is spec_model))
                begin_upd()
            validate = getattr(target, 'validate_weight_update', None)
            if validate is not None:
                validate()
            process_weights_after_loading(target)
            torch.cuda.synchronize()
        if bundled and spec_model is not None:
            if not getattr(spec_model, '_weights_materialized', True):
                raise RuntimeError('Draft is unavailable. A complete draft checkpoint is required.')
            # Rebind after the target's two-pass finalizer has replaced any
            # packed Parameters and restored tied embeddings.
            self.spec_agent.sync_shared_target_weights(model)

    def _reset_live_weight_state(self):
        if getattr(getattr(self, 'state', None), 'is_sleeping', False) or not hasattr(self, 'strategy_factory'):
            return
        self.reset_runtime_state()
        plan = getattr(getattr(self, 'state_cache_engine', None), 'compact_plan', None)
        if plan is not None and plan.unit_specs:
            from lmdeploy.pytorch.compact_state import SSMStateCursor
            self.ssm_state_cursor = SSMStateCursor(plan.capacity.request_slots, self.device)
            self.step_inputs.ssm_state_cursor = self.ssm_state_cursor

    def _updated_graph_signature(self) -> tuple | None:
        """Snapshot live bundled graphs and their weight storage without
        retaining any tensors."""
        if (not self._shares_target_weights()
                or getattr(getattr(self, 'state', None), 'is_sleeping', False)
                or getattr(getattr(self, 'backend_config', None), 'eager_mode', False)
                or getattr(self, '_dirty_weight_roles', None)
                or getattr(self, 'memdecode_agent', None) is not None):
            return None
        draft = getattr(getattr(self.spec_agent, 'proposer', None), 'model', None)
        runners = (self.patched_model, draft)
        if not all(getattr(runner, '_full_graph_runners', None) for runner in runners):
            return None
        signature = []
        try:
            for runner in runners:
                model = runner.get_model() if hasattr(runner, 'get_model') else runner
                tensors = []
                for items in (model.named_parameters, model.named_buffers):
                    for name, value in items(remove_duplicate=False):
                        if value.is_meta:
                            return None
                        tensors.append((name, value.data_ptr(), value.shape, value.stride(),
                                        value.dtype, value.device))
                derived = getattr(model, 'graph_capture_signature', None)
                extra = derived() if callable(derived) else ()
                if not tensors or extra is None:
                    return None
                graphs = tuple((k, id(g)) for k, g in runner._full_graph_runners.items())
                signature.append((id(model), graphs, tuple(tensors), extra))
        except Exception:
            # Missing storage metadata must not prevent peers from reaching the graph vote.
            logger.warning('Could not verify CUDA graph weights, forcing reset.', exc_info=True)
            return None
        return tuple(signature)

    def _updated_replay_shape(self) -> tuple[int, int] | None:
        """Ask the target whether finalization cleared a private prefill replay
        pool."""
        if getattr(getattr(self, 'dist_config', None), 'dp', 1) != 1:
            return None
        runner = self.patched_model
        model = runner.get_model() if hasattr(runner, 'get_model') else runner
        get_shape = getattr(model, 'get_replay_tail_warmup_shape', None)
        if callable(get_shape) and isinstance(shape := get_shape(self.cache_config), tuple):
            batch, tokens = shape
            return int(batch), int(tokens)
        return None

    def _refresh_replay_tail(self, shape: tuple[int, int] | None):
        """Rebuild only the target's private replay pool with one dummy
        prefill."""
        if shape is not None:
            with torch.cuda.stream(self.stream):
                self._forward_impl(self._make_prefill_warmup_inputs(*shape))
                torch.cuda.synchronize()

    def _vote_graph_refresh(self, reuse: bool, recapture: bool, shape: tuple[int, int] | None):
        """Agree on graph reuse and the private prefill shape in one CPU
        collective."""
        # MIN(x) == -MIN(-x) iff every participant supplied the same dimension.
        batch, tokens = shape or (0, 0)
        vote = torch.tensor([reuse, not recapture, batch, -batch, tokens, -tokens],
                            dtype=torch.int64, device='cpu')
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.dist_ctx.cpu_group)
        stable, inactive, bmin, neg_bmax, tmin, neg_tmax = vote.tolist()
        return bool(stable) and bmin == -neg_bmax and tmin == -neg_tmax, not inactive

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
        """Reuse live graphs only after unanimous agreement on stable local
        storage."""
        sleeping = self.state.is_sleeping
        recapture = False
        coordinate = False
        if not sleeping and self._shares_target_weights() and not self.backend_config.eager_mode:
            draft = getattr(getattr(self.spec_agent, 'proposer', None), 'model', None)
            before = getattr(self, '_weight_graph_signature', None)
            recapture = before is not None or any(
                bool(getattr(r, '_full_graph_runners', None)) for r in (self.patched_model, draft))
            try:
                reuse = before is not None and before == self._updated_graph_signature()
                shape = self._updated_replay_shape() if reuse else None
            except Exception:
                logger.warning('Could not verify graph reuse, forcing reset.', exc_info=True)
                reuse, shape = False, None
            # Warmup contains collectives even on DP ranks with no local graph history.
            coordinate = self._has_distributed_error_vote() and dist.is_initialized()
            if coordinate:
                reuse, recapture = self._vote_graph_refresh(reuse, recapture, shape)
            elif self.dist_config.world_size > 1:
                reuse = False
            if reuse:
                self._refresh_replay_tail(shape)
                return
        try:
            self.reset_graph_runner()
            # Fallback reset must clear private replay-tail pools on every rank so
            # TP peers never diverge on replay-tail recapture collectives.
            patched = getattr(self, 'patched_model', None)
            model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
            clear_tail = getattr(model, '_clear_replay_tail_graphs', None)
            if callable(clear_tail) and hasattr(model, '_replay_tail_graphs'):
                clear_tail()
        except Exception as exc:
            if coordinate and recapture:
                self._gather_first_rank_error(f'{type(exc).__name__}: {exc}')
            raise
        if coordinate and recapture:
            peer_error = self._gather_first_rank_error(None)
            if peer_error:
                raise RuntimeError(f'Graph reset failed on {peer_error}')
        get_prefill_sizes = getattr(self.patched_model, 'get_prefill_warmup_token_sizes', None)
        if sleeping:
            return
        if recapture or (get_prefill_sizes is not None and get_prefill_sizes()):
            self.warmup()
        else:
            shape = self._vote_replay_tail_shape(self._updated_replay_shape())
            self._refresh_replay_tail(shape)

    def _finalize_updated_weights(
        self,
        weight_version: str | None = None,
        *,
        local_error: str | None = None,
        from_ipc: bool = False,
        from_update_params: bool = False,
        require_writes: bool = False,
    ):
        """Commit one round after local finalization, rank agreement and graph
        refresh."""
        versioned = self._rl_store_versioning_enabled()
        local_exc = None
        try:
            # IPC bucket boundaries vary by rank. Even a failed handshake or an empty
            # local manifest must join the vote before shared Engram table writes.
            if from_ipc and self._has_distributed_error_vote() and self._unfrozen_engram_embed_names():
                embeds = self.__dict__.pop('_deferred_engram_embeds', [])
                local_error = self._vote_engram_bucket(embeds, local_error)
                if local_error is None and embeds:
                    try:
                        embeds.sort(key=lambda item: item[0])
                        self._load_updated_weight_bucket(embeds, 'update_weights_from_ipc_engram')
                    except Exception as exc:
                        local_exc = exc
                        local_error = f'{type(exc).__name__}: {exc}'
            # Validate the stream before any rank performs module finalization.
            # An empty retry must not publish a previously aborted model.
            if local_error is None:
                for role in getattr(self, '_dirty_weight_roles', ()):
                    if getattr(self, '_weight_round_aborted', False) or not self._touched_models()[role]:
                        name = ('target', 'draft')[role]
                        local_error = f'Missing {name} reload after a failed in-place update'
                        break
            # Run pure-local begin + pair/completeness validation BEFORE Phase-1 voting so a
            # rank-local validation error never splits TP finalize vs world error collectives.
            # Skip pre-opening a transaction on an apparently empty update_params marker until
            # the Phase-1 vote confirms whether any rank actually wrote weights.
            maybe_empty = (from_update_params and local_error is None
                           and not any(self._touched_models())
                           and not getattr(self, '_dirty_weight_roles', None)
                           and not self._has_started_or_buffered_update())
            if local_error is None and not maybe_empty:
                try:
                    self._prepare_and_validate_updated_modules()
                except Exception as exc:
                    local_exc = exc
                    local_error = f'{type(exc).__name__}: {exc}'
            if self._has_distributed_error_vote():
                error = self._gather_first_rank_error(local_error)
                if error is not None:
                    prefix = 'RL Store weight' if versioned else 'Weight'
                    raise RuntimeError(f'{prefix} update failed on {error}')
            no_writes = (local_error is None
                         and not any(self._touched_models())
                         and not any(getattr(self, '_voted_touched', ())))
            if versioned and require_writes and no_writes:
                msg = ('Checkpoint-engine refresh wrote no weights'
                       if from_ipc else 'Cannot commit a Store refresh without distributed weights')
                raise ValueError(msg)
            empty_round = (from_update_params and no_writes
                           and not self._has_started_or_buffered_update())
            if empty_round:
                patched = getattr(self, 'patched_model', None)
                model = patched.get_model() if patched is not None and hasattr(patched, 'get_model') else patched
                if callable(getattr(model, 'begin_weight_update', None)) or hasattr(model, '_weights_materialized'):
                    self._validate_empty_weight_round(model)
                    before = getattr(self, '_pre_round_rl_store_needs_commit', None)
                    if before is not None:
                        self._rl_store_needs_commit = (
                            before
                            or self.has_dirty_weight_update()
                            or getattr(self, '_pending_weight_version', None) is not None
                        )
                    self._clear_weight_round()
                    return
            if local_error is None:
                self._weight_round_aborted = False
                try:
                    # Some ranks receive no local bucket but still finalize shared weights.
                    if not getattr(self, '_weight_streams_drained', False):
                        self._weight_graph_signature = self._updated_graph_signature()
                    defer = None
                    if self._weight_graph_signature is not None:
                        draft = self.spec_agent.get_model()
                        defer = getattr(draft, 'defer_context_graph_reset', None)
                    with defer() if callable(defer) else nullcontext():
                        self._finalize_updated_modules()
                    # Reset request state before collective warmup. Otherwise reset
                    # discards the resources that warmup just negotiated.
                    self._reset_live_weight_state()
                except Exception as exc:
                    local_exc = exc
                    local_error = f'{type(exc).__name__}: {exc}'
            # No rank can enter collective graph reset while a peer is still
            # reporting a failed load, handshake or module finalization.
            peer_error = self._gather_first_rank_error(local_error)
            if peer_error is None:
                try:
                    self._refresh_updated_graphs()
                except Exception as exc:
                    local_exc = exc
                    local_error = f'{type(exc).__name__}: {exc}'
                if not versioned:
                    peer_error = self._gather_first_rank_error(local_error)
            if versioned and empty_round and peer_error is None:
                peer_error = self._gather_first_rank_error(local_error)
                if peer_error is None:
                    before = getattr(self, '_pre_round_rl_store_needs_commit', None)
                    if before is not None:
                        self._rl_store_needs_commit = (
                            before
                            or self.has_dirty_weight_update()
                            or getattr(self, '_pending_weight_version', None) is not None
                        )
                    self._clear_weight_round()
                    return
            if versioned:
                if peer_error is not None:
                    raise RuntimeError(f'RL Store weight update failed on {peer_error}')
                if getattr(self, '_weights_offloaded', False):
                    # CPU finalization can leave expert repacking to Module.to(cuda).
                    # All ranks defer, including EP peers with no local expert changes.
                    # Release transport ownership now that the transfer stream succeeded cleanly.
                    local_touched = self._touched_models()
                    voted_touched = getattr(self, '_voted_touched', (False, False))
                    pending_roles = set(getattr(self, '_pending_offloaded_roles', ()))
                    for role in range(2):
                        if local_touched[role] or voted_touched[role]:
                            pending_roles.add(role)
                    if not pending_roles and getattr(self, '_dirty_weight_roles', None):
                        pending_roles.update(self._dirty_weight_roles)
                    self._pending_weight_version = self._resolve_rl_store_weight_version(weight_version, local_error)
                    self._pending_offloaded_restore = True
                    self._pending_offloaded_roles = pending_roles
                    self._rl_store_needs_commit = True
                    self._dirty_weight_roles = set()
                    self._clear_weight_round()
                    self._pending_weight_group = None
                    return
                self._advance_rl_store_weight_version(version=weight_version, local_error=local_error)
            elif peer_error is not None:
                if local_exc is not None:
                    raise local_exc
                raise RuntimeError(f'Weight update failed on {peer_error}')
            elif getattr(self, '_weights_offloaded', False):
                # Management API may consume the 'weights' tag before wakeup(['kv_cache']);
                # defer commit until GPU transfer/repack completes on wakeup, while releasing
                # transport ownership so group teardown does not abort this finalized update.
                local_touched = self._touched_models()
                voted_touched = getattr(self, '_voted_touched', (False, False))
                pending_roles = set(getattr(self, '_pending_offloaded_roles', ()))
                for role in range(2):
                    if local_touched[role] or voted_touched[role]:
                        pending_roles.add(role)
                if not pending_roles and getattr(self, '_dirty_weight_roles', None):
                    pending_roles.update(self._dirty_weight_roles)
                self._pending_offloaded_restore = True
                self._pending_offloaded_roles = pending_roles
                self._dirty_weight_roles = set()
                self._clear_weight_round()
                self._pending_weight_group = None
                return
        except Exception:
            if not locals().get('empty_round', False):
                self._abort_updated_models()
            raise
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
        # A rejected handshake cannot query the inference group or bind host
        # writers before the rank-local IPC callbacks.
        defer_engram_names = frozenset()
        if defer_finalize and local_error is None and self._has_distributed_error_vote():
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
                local_error = f'{type(exc).__name__}: {exc}'
                raise

        worker.update_weights_from_ipc(
            ctx,
            zmq_handle,
            device_id=device_id,
            run=_load_weights,
            post_hook=None if defer_finalize or local_error is not None else self._finalize_updated_weights,
        )
        if defer_finalize:
            local_error = local_error or ctx.error
        if local_error is not None:
            raise RuntimeError(local_error)
        if defer_finalize and not received_tensors:
            raise RuntimeError('Checkpoint-engine refresh received no tensors')

    @torch.inference_mode()
    def update_weights_from_ipc(self,
                                request: UpdateWeightsFromIPCRequest,
                                reject_reason: str | None = None):
        """Receive weight buckets through checkpoint-engine CUDA IPC."""
        if reject_reason is not None:
            # Reply to CE without joining a collective or touching a pending transaction.
            with self.all_context():
                try:
                    self._receive_checkpoint_weights(request, reject_reason, False, defer_finalize=True)
                except Exception as exc:
                    if str(exc) != reject_reason:
                        logger.warning('Rejected checkpoint-engine handshake failed: %s', exc)
                        return WeightUpdateRejected(False, str(exc))
                return WeightUpdateRejected(False, reject_reason)
        self._check_weight_update()
        epoch_before = self.get_weight_update_state()[1]
        with self.all_context():
            try:
                versioned = self._rl_store_versioning_enabled()
                defer_finalize = versioned or self._has_distributed_error_vote() or self._shares_target_weights()
                local_error = None
                local_exc: Exception | None = None
                try:
                    self._bind_weight_source('ipc')
                    self._receive_checkpoint_weights(
                        request, reject_reason, versioned, defer_finalize=defer_finalize
                    )
                except Exception as exc:
                    if not defer_finalize:
                        raise
                    local_exc = exc
                    local_error = f'{type(exc).__name__}: {exc}'

                if defer_finalize:
                    try:
                        self._finalize_updated_weights(
                            request.weight_version,
                            local_error=local_error,
                            from_ipc=True,
                            require_writes=True,
                        )
                    except Exception:
                        if local_exc is not None and not versioned:
                            raise local_exc
                        raise
                torch.cuda.empty_cache()
                return True, 'Succeeded to update weights from checkpoint-engine IPC.'
            except Exception as e:  # noqa: BLE001
                self._abort_updated_models()
                if not self.has_dirty_weight_update() and self.get_weight_update_state()[1] == epoch_before:
                    return WeightUpdateRejected(False, f'Failed to update weights from checkpoint-engine IPC: {e}')
                msg = (f'Failed to update weights from checkpoint-engine IPC: {e}. '
                       'The model weights may be partially updated; discard this instance and reload it.')
                logger.exception(msg)
                return False, msg

    @torch.inference_mode()
    def update_params(self, request: UpdateParamsRequest, reject_reason: str | None = None):
        """Update params."""
        if reject_reason is not None:
            return WeightUpdateRejected(False, reject_reason)
        self._check_weight_update()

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
            # After deserialization, weights is a dict with following keys:
            # - metadata: List[FlattenedTensorMetadata]
            # - flattened_tensor: the flattened tensor for weights, optional
            # - event_ipc_handle: the ipc handle of the event
            #   that used to sync stream across processes, optional
            serialized_data = request.serialized_named_tensors
            if not serialized_data and getattr(self, '_dirty_weight_roles', None):
                raise RuntimeError('A failed update requires a full reload before a final marker.')
            if isinstance(serialized_data, list):
                serialized_data = serialized_data[self.dist_ctx.tp_group.rank]

            try:
                weights = _deserialize_weights(serialized_data)
            except Exception:
                if getattr(self, '_weight_round_aborted', False):
                    self._clear_weight_round()
                raise
            if weights:
                self._bind_weight_source('update_params')
                self._begin_rl_store_weight_update()
                self._pending_weight_group = None
            return weights

        with self.all_context():
            if not request.finished and getattr(self, '_weight_round_aborted', False):
                self._clear_weight_round()
            can_vote = self._has_distributed_error_vote()
            embed_names = self._unfrozen_engram_embed_names() if can_vote else frozenset()
            local_exc = None
            local_error = None
            try:
                weights = None
                try:
                    weights = _prepare_bucket()
                except Exception as exc:
                    if not can_vote:
                        self._abort_updated_models()
                        raise
                    local_exc = exc
                    local_error = f'{type(exc).__name__}: {exc}'
                if embed_names:
                    embeds = ([(n, t) for n, t in weights if n in embed_names]
                              if local_error is None and weights is not None else [])
                    local_error = self._vote_engram_bucket(embeds, local_error, sort_signature=False)
                if local_error is None and weights:
                    try:
                        event = getattr(self, '_update_params_ipc_event', None)
                        self._load_updated_weight_bucket(weights, 'update_params', ipc_event=event)
                    except Exception as exc:
                        if not can_vote:
                            self._abort_updated_models()
                            raise
                        local_exc = exc
                        local_error = f'{type(exc).__name__}: {exc}'
                if request.finished:
                    try:
                        self._finalize_updated_weights(
                            request.weight_version,
                            local_error=local_error,
                            from_update_params=True,
                        )
                    except Exception:
                        if local_exc is not None and not self._rl_store_versioning_enabled():
                            raise local_exc
                        raise
                else:
                    self._vote_intermediate_bucket(local_error)
                torch.cuda.empty_cache()
            finally:
                if request.finished:
                    self._update_params_ipc_event = self._update_params_ipc_tensor = None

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
                self._next_weight_group_gen = getattr(self, '_next_weight_group_gen', 0) + 1
                generations = self.__dict__.setdefault('_model_update_group_gen', {})
                generations[group_name] = self._next_weight_group_gen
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
        """All ranks must agree on ordered wire metadata, even for an empty
        marker."""
        if not self._has_distributed_error_vote():
            if error:
                raise RuntimeError(error)
            return
        signature = None
        if error is None:
            plan = (request.group_name, request.finished, request.load_format,
                    request.names, request.dtypes, request.shapes)
            signature = metadata_digest(plan)
        vote = (signature, error)
        votes = [vote] * self.dist_config.world_size
        dist.all_gather_object(votes, vote, group=self.dist_ctx.cpu_group)
        for rank, (_, failure) in enumerate(votes):
            if failure:
                raise RuntimeError(f'Weight receive setup failed on rank {rank}: {failure}')
        if len({sig for sig, _ in votes}) != 1:
            raise RuntimeError('Distributed weight receive plans disagree across ranks')

    @torch.inference_mode()
    def update_weights_from_distributed(self, request: UpdateWeightsFromDistributedRequest,
                                        reject_reason: str | None = None):
        """Drain the trainer's pending broadcast before deciding whether to
        write."""
        sleeping = getattr(getattr(self, 'state', None), 'is_sleeping', False)
        config = getattr(self, 'dist_config', None)
        if self._live_dp_rejection(reject_reason):
            # Autonomous DP ranks may be in a forward. Only the trainer
            # group can be used here, never the inference CPU vote group.
            with self.all_context():
                try:
                    pg, tensors, bucket = self._prepare_weight_receive(request)
                    self._receive_trainer_bucket(pg, tensors, bucket)
                except Exception as exc:
                    self._model_update_group.pop(request.group_name, None)
                    getattr(self, '_model_update_group_gen', {}).pop(request.group_name, None)
                    return WeightUpdateRejected(False, str(exc))
                return WeightUpdateRejected(False, reject_reason)
        validate_weight_update_dp(config, sleeping)
        epoch_before = self.get_weight_update_state()[1]
        with self.all_context():
            if getattr(self, '_weight_round_aborted', False):
                self._clear_weight_round()
            try:
                error = None
                try:
                    pg, tensors, bucket = self._prepare_weight_receive(request)
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                self._vote_receive_plan(request, error)

                try:
                    tensors = self._receive_trainer_bucket(pg, tensors, bucket)
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                try:
                    self._vote_intermediate_bucket(error, abort_on_error=False)
                except Exception:
                    # Do not reuse a group with an uncertain collective sequence.
                    self._model_update_group.pop(request.group_name, None)
                    getattr(self, '_model_update_group_gen', {}).pop(request.group_name, None)
                    raise

                # The trainer may already have entered broadcast before this RPC.
                # Vote on admission only after draining and before any rank writes
                # or marks the previous Store namespace uncommitted.
                try:
                    self._check_weight_update()
                    if request.weight_version == '':
                        raise ValueError('weight_version must be a non-empty string or None')
                    self._check_rl_store_weights_update()
                    if reject_reason is not None:
                        raise RuntimeError(reject_reason)
                    if (request.finished and not request.names and self._rl_store_versioning_enabled()
                            and not any(self._touched_models()) and not any(getattr(self, '_voted_touched', ()))):
                        raise ValueError('Cannot commit a Store refresh without distributed weights')
                    generation = getattr(self, '_model_update_group_gen', {}).get(request.group_name, 0)
                    self._bind_weight_source('distributed', request.group_name, (generation, id(pg)))
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                self._vote_intermediate_bucket(error, abort_on_error=False)

                try:
                    self._load_updated_weight_bucket(tensors, 'update_weights_from_distributed')
                    if tensors:
                        self._pending_weight_group = request.group_name
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                if request.finished:
                    self._finalize_updated_weights(
                        weight_version=request.weight_version,
                        local_error=error,
                        require_writes=True,
                    )
                else:
                    self._vote_intermediate_bucket(error, abort_on_error=False)
                torch.cuda.empty_cache()
                return True, 'Succeeded to update parameter online.'
            except Exception as exc:
                self._abort_updated_models()
                if not self.has_dirty_weight_update() and self.get_weight_update_state()[1] == epoch_before:
                    return WeightUpdateRejected(False, f'Failed to update parameter online: {exc}')
                logger.exception('Failed to update parameter online')
                return False, f'Failed to update parameter online: {exc}'
            finally:
                if request.finished and getattr(self, '_pending_weight_group', None) == request.group_name:
                    self._pending_weight_group = None

    def destroy_weights_update_group(self, request: DestroyWeightsUpdateGroupRequest):
        """Destroy a previously initialized weights-update process group."""
        group_name = request.group_name
        pg = self._model_update_group.get(group_name)
        if pg is None:
            return False, f'group {group_name!r} not initialized'
        try:
            active = getattr(self, '_active_weight_tx_source', None)
            if active is not None and active[:2] == ('distributed', group_name):
                self._abort_updated_models()
            dist.destroy_process_group(pg)
            self._model_update_group.pop(group_name)
            getattr(self, '_model_update_group_gen', {}).pop(group_name, None)
            if getattr(self, '_pending_weight_group', None) == group_name:
                self._pending_weight_group = None
            return True, f'Succeeded to destroy group {group_name!r}.'
        except Exception as e:
            msg = f'Failed to destroy weights update group {group_name!r}: {e}'
            logger.exception(msg)
            return False, msg

    def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Check for a matching Store version with no pending commit."""
        if not self._rl_store_versioning_enabled() or getattr(self, '_rl_store_needs_commit', False):
            return False
        extra = self.cache_config.kv_transfer_config.kv_connector_extra_config
        return bool(weight_version) and extra.get('weight_version') == weight_version

    async def sleep(self, level: int = 1, weight_version: str | None = None):
        """Sleep."""
        if self.memdecode_agent is not None:
            raise NotImplementedError('MemDecode sleep/wakeup is not supported yet.')
        if weight_version is not None:
            if level != 1 or not isinstance(weight_version, str) or not weight_version:
                raise ValueError('Committed-weight reuse requires level 1 and a non-empty weight_version')
            if not self.can_reuse_weight_version(weight_version):
                raise RuntimeError('Committed-weight reuse requires a successful Store weight commit')
        self._pending_weight_group = None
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
            model = self.patched_model.get_model()
            spec_model = self.spec_agent.get_model()
            # Nonblocking D2H uses pinned host allocations. Their power-of-two
            # rounding can exceed capacity for large models even when exact
            # parameter bytes fit. Both models may opt into pageable offload.
            # Level-2 meta moves stay unchanged.
            prefer_pageable = getattr(model, 'prefer_pageable_cpu_offload', False) or getattr(
                spec_model, 'prefer_pageable_cpu_offload', False
            )
            non_blocking = not (level == 1 and prefer_pageable)
            if getattr(self, '_active_weight_tx_source', None) is not None or any(self._touched_models()):
                self._abort_updated_models()
            preserve = False
            if level == 2 and self._shares_target_weights():
                preserve = self.spec_agent.on_level2_sleep_prepare()
                self._bundled_update_pending = True
                self._clear_weight_round()
            model.to(device=device, non_blocking=non_blocking)
            if spec_model is not None:
                self.spec_agent.cache_engine = None
                self.spec_agent.state_cache_engine = None
                if preserve:
                    spec_model.to(device='cpu', non_blocking=False)
                else:
                    spec_model.to(device=device, non_blocking=non_blocking)
            self._frozen_draft_offloaded = preserve

            torch.cuda.synchronize()
            for target in (model, spec_model):
                on_sleep = getattr(target, 'on_sleep', None)
                if on_sleep is not None:
                    on_sleep(1 if preserve and target is spec_model else level)
            if level >= 1 and getattr(self.spec_agent, '_draft_probs_scratch', None) is not None:
                self.spec_agent._draft_probs_scratch = None
            if level >= 1 and spec_model is not None and getattr(spec_model, '_draft_probs_scratch', None) is not None:
                object.__setattr__(spec_model, '_draft_probs_scratch', None)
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
            self._pending_offloaded_roles = set()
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

    def _restore_offloaded_weights(self, model, spec_model=None):
        """Fence local GPU transfer/repack/recovery before wakeup hooks that
        may use distributed collectives."""
        targets = tuple(filter(None, (model, spec_model)))
        pending = getattr(self, '_pending_weight_version', None)
        can_vote = self._has_distributed_error_vote() and dist.is_initialized()
        check_repack = pending is not None or getattr(self, '_pending_offloaded_restore', False)
        error = None
        try:
            for target in targets:
                target.to(torch.cuda.current_device())
            if spec_model is not None and self._shares_target_weights():
                self.spec_agent.sync_shared_target_weights(model)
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
        self._pending_offloaded_roles = set()

    @torch.inference_mode()
    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        if self.memdecode_agent is not None:
            raise NotImplementedError('MemDecode sleep/wakeup is not supported yet.')
        if tags is None:
            tags = ['weights', 'kv_cache']

        pending_repack = getattr(self, '_pending_weight_version', None) is not None
        need_weight_restore = pending_repack or getattr(self, '_pending_offloaded_restore', False)
        if 'kv_cache' in tags:
            if not pending_repack and getattr(self, '_rl_store_needs_commit', False):
                raise RuntimeError('RL Store KV wakeup requires a successful full weight commit')
            if (
                self.has_dirty_weight_update()
                or getattr(self, '_active_weight_tx_source', None) is not None
                or (not need_weight_restore and getattr(self, '_bundled_update_pending', False))
            ):
                raise RuntimeError('KV wakeup requires a committed target/draft weight update.')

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
                        if pending_repack:
                            self._rl_store_needs_commit = True
                        self._abort_updated_models(abort_pending_offloaded=True)
                    raise
            else:
                # user should update weights after wakeup
                self._rebuild_models_after_level2_sleep()

        if 'kv_cache' in tags:
            if getattr(self, '_rl_store_needs_commit', False):
                raise RuntimeError('RL Store KV wakeup requires a successful full weight commit')
            if (getattr(self, '_bundled_update_pending', False)
                    or self.has_dirty_weight_update()
                    or getattr(self, '_active_weight_tx_source', None) is not None):
                raise RuntimeError('KV wakeup requires a committed target/draft weight update.')
            mega_moe = getattr(self.patched_model.get_model(), 'mega_moe', None)
            if mega_moe is not None:
                mega_moe.restore_workspaces()
            spec_agent = getattr(self, 'spec_agent', None)
            on_cache_wakeup = getattr(spec_agent, 'on_cache_wakeup', None)
            if on_cache_wakeup is not None:
                on_cache_wakeup()
            self.build_cache_engine()
            self.warmup()
            self.state.is_sleeping = False
            if self.dist_config.dp > 1:
                # Empty init parks the forward task without a sleep() call to clear its acknowledgement.
                self.state.to_sleep.clear()
                self.state.to_wakeup.set()
            hot = getattr(getattr(self, 'state_cache_engine', None), 'hot_swa', None)
            return hot.pool_slots if hot is not None else 0

    def release(self):
        """release."""
        self._shutdown_kv_connector()
        self._discard_outputs()
        self._d2h_stream = None
        self._close_pd_runtime()
        self.reset_graph_runner()
        if self._checkpoint_engine_zmq_ctx is not None:
            self._checkpoint_engine_zmq_ctx.destroy(linger=0)
            self._checkpoint_engine_zmq_ctx = None
        if self.memdecode_agent is not None:
            self.memdecode_agent.release()
        patched_model = getattr(self, 'patched_model', None)
        model = (
            patched_model.get_model()
            if patched_model is not None and hasattr(patched_model, 'get_model')
            else patched_model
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
        if spec_model is not None and self._shares_target_weights():
            self.spec_agent.release_shared_weights()
            self._frozen_draft_offloaded = False
        self.patched_model = None
        self.cache_engine = None
        self.pd_runtime = None
        self.block_cache_plan = None
        self.state_cache_engine = None
        if getattr(self.spec_agent, '_draft_probs_scratch', None) is not None:
            self.spec_agent._draft_probs_scratch = None
        self.spec_agent.cache_engine = None
        self.spec_agent.state_cache_engine = None
        self.compact_state_plan = None
        self.ssm_state_cursor = None
        # Release retained decode tables, sampling policy and ping-pong IDs
        # for both legacy and compact state layouts.
        self._decode_block_buffer = None
        # Non-compact agents can be released before decode initialization.
        if getattr(self.cache_config, 'compact_state_capacity', None) is not None or hasattr(self, 'strategy_factory'):
            self.step_inputs = None
        torch.cuda.empty_cache()
