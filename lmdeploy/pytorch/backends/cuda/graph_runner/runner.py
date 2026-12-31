# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import functools
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from torch.profiler import record_function

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.deepep_state import get_deepep_state
from lmdeploy.pytorch.config import (
    BackendConfig,
    CacheConfig,
    ModelConfig,
    TPMode,
    normalize_cudagraph_capture_batch_sizes,
)
from lmdeploy.pytorch.model_inputs import StepContext, get_step_ctx_manager
from lmdeploy.pytorch.strategies.base import StrategyFactoryBase
from lmdeploy.utils import get_logger

from ...graph_runner import GraphRunner, is_preparing_prefill
from .full_graph import CUDASingleGraphRunner, build_decode_model_forward

if TYPE_CHECKING:
    from ..attention import TritonAttentionMetadata
    from .piecewise import PiecewiseGraphManager


# Small native verifications use decode-only mHC and KDA projections on SM90.
_DFLASH2_MIXED_EAGER_MAX_TOKENS = 96


@functools.lru_cache
def _get_capture_batch_size_impl(max_batches: int):
    """Capture batch size."""
    ret = []
    batch_size = 1
    batch_step = 256
    # power of 2
    while batch_size <= min(batch_step, max_batches):
        ret.append(batch_size)
        batch_size *= 2

    # step
    ret += list(range(batch_size, max_batches + 1, batch_step))

    if max_batches != ret[-1]:
        ret.append(max_batches)
    return ret


def _false(*args, **kwargs):
    """Disable CUDA graph execution for an unsupported model."""
    return False


def _validate_speculative_decoding(model_config: ModelConfig) -> None:
    """Validate the CUDA attention backend required by speculative decode."""
    if model_config.model_paradigm != 'ar_spec' or model_config.use_flash_mla:
        return

    from ..attention import require_fa3_for_speculative_decoding
    require_fa3_for_speculative_decoding()


def _make_piecewise_graph_manager(model: torch.nn.Module, model_config: ModelConfig, cache_config: CacheConfig,
                                  backend_config: BackendConfig) -> PiecewiseGraphManager | None:
    """Build the optional PCG runtime only for an eligible CUDA model."""
    max_capture_tokens = backend_config.piecewise_cudagraph_max_tokens
    if max_capture_tokens is None or backend_config.eager_mode or backend_config.device_type != 'cuda':
        return None

    from lmdeploy.pytorch.models.utils.cudagraph import PiecewiseCudaGraphMixin

    if not isinstance(model, PiecewiseCudaGraphMixin):
        return None

    dist_config = model_config.dist_config
    if TPMode.DP_TP in (dist_config.mlp_tp_mode, dist_config.moe_tp_mode):
        return None

    from .piecewise import PiecewiseGraphManager
    from .standard import StandardDecoderPiecewiseGraphRuntime

    cap = min(max_capture_tokens, cache_config.max_prefill_token_num)
    if cap <= 0:
        return None
    if cache_config.dflash2_piecewise:
        from lmdeploy.pytorch.spec_decode.dflash_utils import get_dflash2_piecewise_token_sizes
        sizes = get_dflash2_piecewise_token_sizes(cap, dp=dist_config.dp)
        # A stride equal to the cap adds no implicit intermediate buckets.
        runtime = StandardDecoderPiecewiseGraphRuntime(model, cap, token_stride=cap, exact_capture_tokens=sizes)
    else:
        exact_capture_tokens = ()
        if backend_config.moe_backend == 'deepgemm_mega_moe':
            # Mixed DP steps include decode ranks with exact logical token extents.
            exact_capture_tokens = tuple(cache_config.cudagraph_capture_batch_sizes or
                                         _get_capture_batch_size_impl(cache_config.max_batches))
        runtime = StandardDecoderPiecewiseGraphRuntime(model, cap, exact_capture_tokens=exact_capture_tokens)

    step_meta_plan = model.ctx_mgr.backend_step_meta_plan
    if not step_meta_plan.enable_piecewise_cuda_graph():
        return None

    return PiecewiseGraphManager(runtime)


def _update_deepep_mode(context: StepContext) -> None:
    """Select the DeepEP communication mode for this model forward."""
    if not get_deepep_state().enabled():
        return

    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer, DeepEPMode
    mode = DeepEPMode.LOW_LATENCY if context.global_is_decoding() else DeepEPMode.NORMAL
    DeepEPBuffer.set_deepep_mode(mode)


def _destroy_deepep_buffer() -> None:
    """Destroy the process-wide DeepEP buffer at the graph reset barrier."""
    if not get_deepep_state().enabled():
        return

    from torch import distributed as dist

    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer
    DeepEPBuffer.destroy()
    dist.barrier()


class CUDAGraphRunner(GraphRunner):
    """Dispatch model forwards among full graph, piecewise graph, and eager."""

    @property
    def supports_deferred_step_meta(self) -> bool:
        """Delegate deferred step metadata opt-in to the wrapped model."""
        return bool(getattr(self.model, 'supports_deferred_step_meta', False))

    def __init__(self, model: torch.nn.Module, model_config: ModelConfig, cache_config: CacheConfig,
                 backend_config: BackendConfig, device: torch.device):
        super().__init__(model, model_config, cache_config, backend_config, device)
        self.num_blocks = cache_config.num_gpu_blocks
        _validate_speculative_decoding(model_config)

        self.enable_graph = self.check_enable_graph()
        self._decode_model_forward: Callable[..., Any] | None = None

        self._full_graph_pool_handle = torch.cuda.graph_pool_handle()
        self._full_graph_runners: dict[Any, CUDASingleGraphRunner] = {}
        self._packed_block_offsets: torch.Tensor | None = None

        self._piecewise_graph_manager = _make_piecewise_graph_manager(model, model_config, cache_config,
                                                                      backend_config)

        if cache_config.dflash2_piecewise:
            dist = model_config.dist_config
            get_logger('lmdeploy').info(
                'DFlash2 piecewise manager=%s moe_backend=%s mlp_tp_mode=%s moe_tp_mode=%s sizes=%s',
                self._piecewise_graph_manager is not None, backend_config.moe_backend,
                dist.mlp_tp_mode, dist.moe_tp_mode, self.get_prefill_warmup_token_sizes())

        # strategy factory
        build_ctx = model.ctx_mgr.build_ctx
        strategy_factory: StrategyFactoryBase = build_ctx.strategy_factory
        self.cudagraph_strategy = strategy_factory.build_cudagraph_strategy()

    def check_enable_graph(self):
        """Check enable graph."""
        if self.backend_config.eager_mode:
            return _false

        return getattr(self.model, 'support_cuda_graph', _false)

    def _get_decode_model_forward(self) -> Callable[..., Any]:
        """Lazily build the callable used to capture decode graphs."""
        if self._decode_model_forward is None:
            if self.backend_config.device_type == 'cuda':
                self._decode_model_forward = build_decode_model_forward(self.model)
            else:
                # CAMB and MACA reuse this graph runner, but the compiler policy
                # and Inductor options above are CUDA-specific.
                self._decode_model_forward = self.model
        return self._decode_model_forward

    def _get_capture_tokens(self, batch_size: int):
        """Get capture tokens."""
        cap_sizes = self.get_capture_batch_sizes()
        for size in cap_sizes:
            if size >= batch_size:
                return size
        assert False, f'Unsupported batch_size={batch_size}'

    def get_graph_key(self, input_ids: torch.Tensor, position_ids: torch.Tensor, past_key_values: list,
                      attn_metadata: TritonAttentionMetadata, inputs_embeds: torch.Tensor, **kwargs):
        """Get graph key."""
        context = self.ctx_mgr.current_context()
        is_decoding = context.global_is_decoding()
        batch_size = attn_metadata.q_seqlens.size(0)
        meta = self.get_meta()
        enable_microbatch = get_step_ctx_manager().current_context().enable_microbatch
        query_len = input_ids.size(1) // batch_size
        packed = context.packed_q_lengths is not None
        if packed:
            state_batches, batch_size = context.packed_graph_shape
        elif meta.padding_batch_size is None:
            batch_size = self._get_capture_tokens(batch_size)
        else:
            batch_size = self._get_capture_tokens(meta.padding_batch_size)
        graph_key = (batch_size, is_decoding, enable_microbatch, query_len)
        graph_key += self.model.get_cudagraph_extra_key(**kwargs)
        if packed:
            graph_key += ('packed', state_batches)
        return graph_key

    def _prepare_inputs(self, **kwargs):
        """Prepare inputs."""
        assert 'attn_metadata' in kwargs, 'attn_metadata is required for cudagraph.'
        attn_metadata: TritonAttentionMetadata = kwargs['attn_metadata']
        if attn_metadata.block_offsets.dtype != torch.int32:
            attn_metadata.block_offsets = attn_metadata.block_offsets.to(torch.int32)
        return kwargs

    def _should_use_full_graph(self, step_context: StepContext, model_inputs: dict[str, Any]) -> bool:
        """Return whether the existing full CUDA graph path owns this call."""
        return step_context.global_is_decoding() and self.enable_graph(**model_inputs)

    def _get_piecewise_graph_descriptor(self, step_context: StepContext, model_inputs: dict[str, Any]):
        """Return a descriptor without changing runtime state.

        Pure decode steps are owned by the full graph (or eager), so the
        global phase gate suffices. A DP hybrid step's decode rank runs a
        decode-shaped context through the prefill plan: the eager boundaries
        are phase-dispatching (attention, causal conv, gated delta all select
        the decode kernel from live metadata), so decode requests keep the
        decode kernel while the captured pieces are shared with the prefill
        rank. Expert collectives are eager boundaries, so all EP ranks
        still enter them in layer order when another rank executes eagerly.
        """
        manager = self._piecewise_graph_manager
        if manager is None or step_context.global_is_decoding():
            return None
        if self.cache_config.dflash2_piecewise:
            # Packed AV needs live KDA expansion and compaction.
            if step_context.is_decoding and (model_inputs['input_ids'].size(1) <= _DFLASH2_MIXED_EAGER_MAX_TOKENS
                                             or getattr(step_context, 'packed_q_lengths', None) is not None):
                return None
            if getattr(step_context, 'is_chunk_multimodal', False):
                return None
            if step_context.is_dummy and not is_preparing_prefill():
                return None
        return manager.get_piecewise_graph_descriptor(step_context, model_inputs)

    def get_prefill_warmup_token_sizes(self) -> list[int]:
        """Return extra single-batch token sizes needed by this runner."""
        manager = self._piecewise_graph_manager
        if manager is None:
            return []
        return manager.get_capture_token_sizes()

    def get_mixed_native_batch_sizes(self, width: int) -> set[int]:
        """Full-width DFlash2 batches eligible for exact mixed-round replay."""
        limit = self.cache_config.max_batches * width
        return {n // width for n in self.get_prefill_warmup_token_sizes()
                if _DFLASH2_MIXED_EAGER_MAX_TOKENS < n <= limit and n % width == 0}

    def _get_max_tokens(self, graph_key: tuple, input_ids: torch.Tensor, q_seqlens: torch.Tensor):
        max_batches = graph_key[0]
        is_decoding = graph_key[1]
        assert is_decoding
        origin_batch_size = q_seqlens.size(0)
        num_tokens = input_ids.size(1)
        return self.cudagraph_strategy.get_max_tokens(max_batches, origin_batch_size, num_tokens)

    def _forward_eager(self, **kwargs):
        """Run the existing eager path."""
        with record_function('forward_eager'):
            output = self.model(**kwargs)
            return self.model.make_output_buffers(output)

    def _finalize_deferred_context(self, step_context: StepContext, kwargs: dict[str, Any]) -> None:
        if not getattr(step_context, '_deferred_meta', False):
            return
        from lmdeploy.pytorch.backends import get_backend

        get_backend().finalize_deferred_step_context(step_context)
        kwargs['attn_metadata'] = step_context.attn_metadata

    def _forward_full_graph(self, **kwargs):
        """Capture or replay one existing full decode CUDA graph."""
        graph_key = self.get_graph_key(**kwargs)
        runner = self._full_graph_runners.get(graph_key)
        if runner is None:
            self._finalize_deferred_context(self.ctx_mgr.current_context(), kwargs)
            can_capture = getattr(self.model, 'can_capture_cudagraph', None)
            if can_capture is not None and not can_capture(graph_key, self._full_graph_runners.keys(), self.device):
                return self._forward_eager(**kwargs)
            return self._capture_full_graph(graph_key, kwargs)

        return runner.forward(**kwargs)

    def _capture_full_graph(self, graph_key: tuple, kwargs: dict[str, Any]):
        """Capture and publish a full graph for one cache miss."""
        logger = get_logger('lmdeploy')
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        started = time.perf_counter()
        logger.info('CUDA graph capture begin: model=%s rank=%d key=%s', type(self.model).__name__, rank, graph_key)
        runner = CUDASingleGraphRunner(
            self.model,
            model_forward=self._get_decode_model_forward(),
            max_batches=graph_key[0],
            max_tokens=self._get_max_tokens(graph_key, kwargs['input_ids'], kwargs['attn_metadata'].q_seqlens),
            num_blocks=self.num_blocks,
            is_decoding=graph_key[1],
            decode_query_len=graph_key[3],
            pool=self._full_graph_pool_handle,
            model_config=self.model_config,
            device=self.device,
        )
        context = self.ctx_mgr.current_context()
        if context.packed_q_lengths is not None:
            runner.meta.packed_state_batches = graph_key[-1]
            # Packed graphs share the forward stream. Each replay refills its entire
            # block table, including padding, before any captured kernel reads it.
            if self._packed_block_offsets is None:
                rows = self.cache_config.max_batches * context.ssm_state_meta.output_state_ids.size(1)
                self._packed_block_offsets = torch.zeros((rows, self.num_blocks), dtype=torch.int32,
                                                         device=self.device)
            runner.meta.packed_block_offsets = self._packed_block_offsets.narrow(0, 0, runner.meta.max_batchs)
        output = runner.capture(**kwargs)
        self._full_graph_runners[graph_key] = runner
        logger.info('CUDA graph capture end: model=%s rank=%d key=%s elapsed_ms=%.3f',
                    type(self.model).__name__, rank, graph_key, (time.perf_counter() - started) * 1000)
        # SSM capture warmup updates state, so the first call returns that
        # warmup output instead of replaying and applying the update twice.
        return output

    def get_decode_warmup_variants(self, batch_size: int | None = None) -> tuple[dict, ...]:
        if self.backend_config.device_type == 'cuda' and not self.backend_config.eager_mode:
            get_variants = getattr(self.model, 'get_decode_warmup_variants', None)
            if get_variants is not None:
                return get_variants() if batch_size is None else get_variants(batch_size)
        return super().get_decode_warmup_variants(batch_size)

    def _trace_piecewise(self, context, inputs, outcome):
        """Log completed forwards on each replica, without reading device
        values."""
        from lmdeploy.pytorch.distributed import get_dp_world_rank, get_tp_world_rank
        if context.is_dummy or get_tp_world_rank('attn')[1] != 0:
            return
        phase = 'mixed_decode' if context.is_decoding else 'prefill'
        if not context.is_decoding and context.dp_meta is not None and context.dp_meta.has_active_decode:
            phase = 'mixed_prefill'
        get_logger('lmdeploy').info(
            'Piecewise step ns=%d dp=%d phase=%s tokens=%d packed=%d outcome=%s',
            time.time_ns(), get_dp_world_rank()[1], phase, inputs['input_ids'].size(1),
            not context.is_decoding and context.q_seqlens.numel() > 1, outcome)

    def __call__(self, **kwargs):
        """Run one model forward through the selected execution path."""
        kwargs = self._prepare_inputs(**kwargs)
        step_context = self.ctx_mgr.current_context()
        _update_deepep_mode(step_context)

        if self._should_use_full_graph(step_context, kwargs):
            return self._forward_full_graph(**kwargs)

        self._finalize_deferred_context(step_context, kwargs)
        descriptor = self._get_piecewise_graph_descriptor(step_context, kwargs)
        manager = self._piecewise_graph_manager
        trace = (envs.piecewise_graph_trace and manager is not None and self.cache_config.dflash2_piecewise
                 and not step_context.global_is_decoding())
        if descriptor is not None:
            if manager.has_plan(descriptor):
                output = manager.replay(descriptor, kwargs)
                if trace:
                    self._trace_piecewise(step_context, kwargs, 'replay')
                return output
            if is_preparing_prefill():
                if not self.cache_config.dflash2_piecewise:
                    return manager.prepare(descriptor, kwargs)
                started = time.perf_counter()
                output = manager.prepare(descriptor, kwargs)
                get_logger('lmdeploy').info(
                    'Piecewise captured rank=%d tokens=%d plans=%d elapsed_ms=%.3f '
                    'allocated_bytes=%d reserved_bytes=%d',
                    torch.distributed.get_rank(), kwargs['input_ids'].size(1), manager.plan_count,
                    (time.perf_counter() - started) * 1000, torch.cuda.memory_allocated(self.device),
                    torch.cuda.memory_reserved(self.device))
                return output

        # Serving never captures. Choose eager before any piece can mutate state.
        output = self._forward_eager(**kwargs)
        if trace:
            reason = 'missing_plan' if descriptor is not None else 'unsupported_inputs'
            if kwargs['input_ids'].size(1) not in manager.get_capture_token_sizes():
                reason = 'unmatched_tokens'
            self._trace_piecewise(step_context, kwargs, reason)
        return output

    @record_function('prepare_inputs_for_generation')
    def prepare_inputs_for_generation(
        self,
        past_key_values: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor = None,
        context: StepContext = None,
    ):
        """Prepare inputs."""
        return self.model.prepare_inputs_for_generation(
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            context=context,
        )

    def reset(self):
        """Remove all graphs to prevent hanging on exit."""
        super().reset()
        self._full_graph_runners.clear()
        self._packed_block_offsets = None
        if self._piecewise_graph_manager is not None:
            self._piecewise_graph_manager.reset()
        model = getattr(self, 'model', None)
        reset_model = getattr(model, 'reset_cudagraph', None)
        if reset_model is not None:
            reset_model()
        _destroy_deepep_buffer()

    def update_inputs(self, inputs):
        """Update inputs."""
        if self.backend_config.eager_mode:
            return inputs
        is_decoding = inputs.global_is_decoding()
        dp_meta = inputs.dp_meta
        if is_decoding and dp_meta is not None:
            model = self.get_model() if hasattr(self, 'model') else None
            can_graph = getattr(model, 'can_use_decode_cuda_graph', None)
            if callable(can_graph) and not can_graph(inputs):
                return inputs
            meta = self.get_meta()
            padding_batch_size = meta.padding_batch_size
            batch_size = inputs.seq_length.size(0)
            query_len = inputs.input_ids.numel() // batch_size
            if inputs.packed_q_lengths is not None:
                _, tp_size = inputs.packed_graph_shape
            else:
                tp_size = self._get_capture_tokens(padding_batch_size) * query_len
            dp_meta.sync_tp_size(tp_size)
        return inputs

    def get_capture_batch_sizes(self) -> list[int]:
        """Capture batch sizes."""
        max_batches = self.cache_config.max_batches
        configured = self.cache_config.cudagraph_capture_batch_sizes
        if configured is not None:
            configured = normalize_cudagraph_capture_batch_sizes(configured, max_batches)
            self.cache_config.cudagraph_capture_batch_sizes = configured
        model = getattr(self, 'model', None)
        get_exact_sizes = getattr(model, 'get_cudagraph_exact_batch_sizes', None)
        if get_exact_sizes is not None:
            return get_exact_sizes(self.cache_config)
        exact_sizes = getattr(model, 'cudagraph_exact_batch_sizes', None)
        if exact_sizes is not None:
            return [size for size in exact_sizes if size <= max_batches and (configured is None or size in configured)]
        return configured if configured is not None else _get_capture_batch_size_impl(max_batches)
