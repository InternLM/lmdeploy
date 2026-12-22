# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Float-quantized linear implementations driven by the TurboMind Linear API
(NVFP4 and compressed-tensors FP8 lanes).

Both lanes use float-quantized weights with no native fallback. The
TurboMind channel is the only serving path, so a declined route is a loud
error. Merged projections (gate/up, QKV) keep one packed handle per shard
because NVFP4 carries a per-tensor global scale per checkpoint module;
forward concatenates the shard outputs before the module-level activation.

- ``nvfp4`` uses fp16 on SM75/SM80 and bf16 on SM90.
- ``ct_fp8`` uses bf16 compute. Dynamic activation quantization requests
  an e4m3 input family. The registry can fall back to unquantized bf16
  inputs when no such family is available.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch import envs as _envs
from lmdeploy.utils import get_logger

from ..tm_gemm_modules import LinearW4A16Impl
from ..tm_quant_modules import LinearTmQuantBuildSpec

logger = get_logger('lmdeploy')

if TYPE_CHECKING:
    from lmdeploy.turbomind.linear import Linear, Weight


def _load_turbomind_channel(lane: str):
    """Import the TurboMind linear channel plus the lane's format, or return
    the blocker."""
    from lmdeploy import turbomind
    if not turbomind.is_available():
        return None, turbomind._import_error
    from lmdeploy.turbomind.linear import get_linear
    from lmdeploy.turbomind.weight_format import FP8Format, NVFP4Format

    fmt = NVFP4Format if lane == 'nvfp4' else FP8Format
    return (get_linear, fmt), None


def _lane_plan_kwargs(lane: str, fp8_block_out: int | None, dynamic_input: bool = False):
    """Registry query parameters and the default activation dtype of one
    lane."""
    if lane == 'nvfp4':
        return dict(block_in=16), None, torch.float16
    input_dtype = torch.float8_e4m3fn if dynamic_input else None
    return dict(block_out=fp8_block_out if fp8_block_out is not None else 1), input_dtype, torch.bfloat16


def _lane_candidate_dtypes(lane: str, preferred_dtype: torch.dtype | None = None) -> tuple[torch.dtype, ...]:
    """Try the preferred compute dtype first when the lane supports it."""
    if lane != 'nvfp4':
        return (torch.bfloat16, )
    if preferred_dtype == torch.bfloat16:
        return torch.bfloat16, torch.float16
    return torch.float16, torch.bfloat16


def _ct_fp8_dynamic_input(quant_config) -> bool:
    """Whether the active checkpoint configures dynamic FP8 activations."""
    if getattr(quant_config, 'activation_scheme', None) == 'dynamic':
        return True
    hf_cfg = getattr(quant_config, 'hf_quant_config', None)
    if not isinstance(hf_cfg, Mapping) or hf_cfg.get('quant_method') != 'compressed-tensors':
        return False
    groups = hf_cfg.get('config_groups')
    if not isinstance(groups, Mapping) or not groups:
        return False
    group = groups.get('group_0') or groups[min(groups)]
    if not isinstance(group, Mapping):
        return False
    act = group.get('input_activations')
    return (isinstance(act, Mapping) and act.get('dynamic') is True
            and act.get('type') == 'float' and act.get('num_bits') == 8)


def _resolve_lane_plan(
    linear,
    fmt_cls,
    lane: str,
    fp8_block_out: int | None,
    *,
    dynamic_input: bool = False,
    preferred_dtype: torch.dtype | None = None,
):
    """Query the registry for the first supported ``(plan, compute_dtype)``."""
    fmt_kwargs, input_dtype, _ = _lane_plan_kwargs(lane, fp8_block_out, dynamic_input=dynamic_input)
    weight_format = fmt_cls(**fmt_kwargs)
    candidates = _lane_candidate_dtypes(lane, preferred_dtype)
    last_err: NotImplementedError | None = None
    for compute_dtype in candidates:
        try:
            plan = linear.get_weight_plan(
                weight_format=weight_format,
                dtype=compute_dtype,
                input_dtype=input_dtype,
            )
            return plan, compute_dtype
        except NotImplementedError as e:
            last_err = e
    raise NotImplementedError(
        f'no GEMM family accepts the {lane} plan for dtypes {candidates}: {last_err}'
    ) from last_err


class TurbomindQuantLinearImpl(LinearW4A16Impl):
    """Adapt float-quantized parameters to the TurboMind Linear API."""

    # The channel has no one-input-many-weights entry. Keep batched
    # projections on their per-projection fallback.
    supports_batched = False

    def __init__(
        self,
        in_features: int,
        out_features: int,
        lane: str,
        fp8_block_out: int | None = None,
        *,
        dynamic_input: bool = False,
        preferred_dtype: torch.dtype | None = None,
    ):
        if lane not in ('nvfp4', 'ct_fp8'):
            raise ValueError(f'Unknown TurboMind quant lane: {lane!r}')
        self.in_features = in_features
        self.out_features = out_features
        self.lane = lane
        self.fp8_block_out = fp8_block_out
        self.dynamic_input = dynamic_input
        self.preferred_dtype = preferred_dtype
        self._linear: Linear | None = None
        self._weights: list[Weight] = []
        self._plan = None
        self._compute_dtype: torch.dtype | None = None
        self._published = False
        self._ready_event: torch.cuda.Event | None = None
        self._ready_waited = False
        self._bf16_warned = False

    def _release(self):
        weights, self._weights = self._weights, []
        if not weights:
            self._linear = None
            return
        # Forward is asynchronous and may use any engine stream. Release the
        # prepared weights only after all device work completes.
        torch.cuda.synchronize()
        for weight in weights:
            weight.close()
        self._linear = None

    def __del__(self):
        try:
            linear = self._linear
            if linear is None and not self._weights:
                return
            if linear is not None:
                with torch.cuda.device(linear.device):
                    self._release()
            else:
                self._release()
        except Exception:
            pass

    def update_weights(
        self,
        weights: list[torch.Tensor],
        scales: list[torch.Tensor],
        global_scales: list[torch.Tensor | None] | None = None,
        biases: list[torch.Tensor | None] | None = None,
    ):
        """Pack one weight per shard into the TurboMind channel.

        ``weights``/``scales`` hold the raw checkpoint-layout tensors of
        each shard (already TP-sliced). The format's ``finalize`` runs
        inside ``prepare_weight``: NVFP4 consumes the checkpoint global
        scale (a divisor) as-is, FP8 per-channel scales arrive as
        ``[N, 1]`` and expand to the kernel's K-grouped layout.
        """
        loaded, err = _load_turbomind_channel(self.lane)
        if loaded is None:
            raise RuntimeError(
                'TurboMind linear channel is unavailable on this installation.'
            ) from err
        # Retire the previous handles only after the channel-import check: an
        # unavailable channel keeps serving the previous good weights. Pack
        # failures past this point (shape rejects, finalize errors, OOM)
        # leave the layer handle-less — forward raises until a corrected
        # update re-packs — matching the dense and grouped lanes.
        self._release()
        get_linear, fmt_cls = loaded

        linear = get_linear()
        if self._plan is None:
            # The registry query is deterministic for a fixed format and
            # dtype. Cache it so hot updates skip the family walk.
            self._plan, self._compute_dtype = _resolve_lane_plan(
                linear,
                fmt_cls,
                self.lane,
                self.fp8_block_out,
                dynamic_input=self.dynamic_input,
                preferred_dtype=self.preferred_dtype,
            )

        # Each merged projection is packed independently. Its total width can
        # satisfy the plan even when an individual shard is misaligned.
        if len(weights) > 1:
            for i, weight in enumerate(weights):
                reason = _check_shape_constraints(self.in_features, weight.shape[0], self._plan.shape_constraints)
                if reason:
                    raise RuntimeError(f'{self.lane} shard {i}: {reason}')

        if global_scales is None:
            global_scales = [None] * len(weights)
        prepared = []
        with linear._activate():
            for shard_weight, shard_scales, shard_global_scale in zip(weights, scales, global_scales, strict=True):
                prepared.append(
                    linear.prepare_weight(
                        shard_weight,
                        plan=self._plan,
                        scales=shard_scales,
                        global_scale=shard_global_scale,
                    ))

        if self._published:
            # Hot update: a concurrent forward may execute on any engine
            # stream. Publish only after packing completes.
            torch.cuda.current_stream().synchronize()
        else:
            # Initial load: no forward is in flight while weights load, so
            # the per-module sync is dropped. Record the packing completion
            # as an event instead; the consuming stream waits on it exactly
            # once before its first use of the handles.
            self._ready_event = torch.cuda.Event()
            self._ready_event.record(torch.cuda.current_stream())
            self._ready_waited = False
            self._published = True

        self._linear = linear
        self._weights = prepared

    def sleep_wakeup(self, weights, scales, global_scales=None, biases=None):
        """Re-pack the restored torch weights after wakeup."""
        return self.update_weights(weights, scales, global_scales, biases)

    def forward(
        self,
        x,
        biases: list[torch.Tensor | None] | None = None,
        all_reduce: bool = False,
        group: torch.distributed.ProcessGroup | None = None,
        rank: int = 0,
        scatter_size: list[int] | None = None,
    ):
        linear = self._linear
        if not self._weights:
            raise RuntimeError('update_weights() must run before forward (TM packed weight missing)')
        # Initial load publishes the packed handles while their packing
        # kernels may still run on the loading stream. Wait on the recorded
        # readiness event exactly once, before any kernel consumes them.
        if self._ready_event is not None and not self._ready_waited:
            self._ready_event.wait(torch.cuda.current_stream())
            self._ready_waited = True

        in_shape = x.shape
        input_dtype = x.dtype
        activation_dtype = self._compute_dtype
        x = x.flatten(0, -2)
        if input_dtype != activation_dtype:
            if input_dtype == torch.bfloat16 and activation_dtype == torch.float16 and not self._bf16_warned:
                # bf16-trained models (e.g. Gemma-class) keep residual-stream
                # values above the fp16 max: the narrowing below can turn
                # activations into inf. Warn once when it actually happens.
                self._bf16_warned = True
                logger.warning(
                    'nvfp4 lane: bf16 activations are narrowed to fp16 for the '
                    'quantized GEMM; values above 65504 become inf. If the model '
                    'is bf16-trained, consider the ct_fp8 lane (bf16-native).')
            x = x.to(activation_dtype)
        if not x.is_contiguous():
            x = x.contiguous()

        outs = []
        for weight in self._weights:
            exec_plan = linear.get_exec_plan(x, weight)
            out, _ = linear(x, weight, exec_plan=exec_plan)
            outs.append(out)
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)

        # The kernel has no epilogue bias. Add it per layer in python.
        if biases is not None and any(bias is not None for bias in biases):
            # The kernel has no epilogue bias and each bias matches one
            # out-slice of the concatenated output, so a None entry must be
            # substituted with a zero vector of the matching slice width to
            # keep the fused bias aligned.
            slices = []
            for shard_out, shard_bias in zip(outs, biases):
                if shard_bias is None:
                    slices.append(shard_out.new_zeros(shard_out.shape[-1]))
                elif shard_bias.dtype != shard_out.dtype:
                    slices.append(shard_bias.to(shard_out.dtype))
                else:
                    slices.append(shard_bias)
            bias = torch.cat(slices)
            out = out + bias

        out = out.reshape(in_shape[:-1] + (self.out_features,))
        if out.ndim == 2:
            out = out.unsqueeze(0)
        if input_dtype != activation_dtype:
            out = out.to(dtype=input_dtype)

        if all_reduce:
            if scatter_size is not None:
                from lmdeploy.pytorch.distributed import reduce_scatter_by_tp_sizes

                out = reduce_scatter_by_tp_sizes(out, rank, scatter_size, group=group)
            else:
                dist.all_reduce(out, group=group)
        return out

    def forward_batched(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        raise RuntimeError(
            'The TurboMind linear channel does not support batched projections; '
            'BatchedLinear must keep this implementation out of its gate.'
        )


_ShapeConstraints = tuple[tuple[int, int], tuple[int, int]]
_PlanProbe = str | tuple[_ShapeConstraints, torch.dtype]
_quant_route_reason_cache: dict[tuple[str, int | None, bool, torch.dtype | None, int], _PlanProbe] = {}


def _check_shape_constraints(
    in_features: int,
    out_features: int,
    constraints: _ShapeConstraints,
) -> str | None:
    """Validate ``(K, N)`` against ``plan.shape_constraints``."""
    (min_k, min_n), (align_k, align_n) = constraints
    if in_features % align_k != 0:
        return f'K must be a multiple of {align_k}, but got {in_features}'
    if out_features % align_n != 0:
        return f'N must be a multiple of {align_n}, but got {out_features}'
    if in_features < min_k:
        return f'K must be at least {min_k}, but got {in_features}'
    if out_features < min_n:
        return f'N must be at least {min_n}, but got {out_features}'
    return None


def _probe_lane_plan(
    lane: str,
    fp8_block_out: int | None,
    *,
    dynamic_input: bool = False,
    preferred_dtype: torch.dtype | None = None,
) -> _PlanProbe:
    """Return ``(shape_constraints, compute_dtype)`` or a rejection reason.

    Cache constraints per device. Check shapes per layer.
    """
    if not torch.cuda.is_available():
        return 'CUDA is unavailable'
    key = (lane, fp8_block_out, dynamic_input, preferred_dtype, torch.cuda.current_device())
    if key in _quant_route_reason_cache:
        return _quant_route_reason_cache[key]
    try:
        from lmdeploy.turbomind.linear import get_linear
        from lmdeploy.turbomind.weight_format import FP8Format, NVFP4Format
    except Exception as e:  # pragma: no cover - import failure path
        reason = f'TurboMind linear channel failed to import: {e}'
        _quant_route_reason_cache[key] = reason
        return reason
    fmt_cls = NVFP4Format if lane == 'nvfp4' else FP8Format
    try:
        plan, compute_dtype = _resolve_lane_plan(
            get_linear(),
            fmt_cls,
            lane,
            fp8_block_out,
            dynamic_input=dynamic_input,
            preferred_dtype=preferred_dtype,
        )
    except NotImplementedError as e:
        reason = str(e)
        _quant_route_reason_cache[key] = reason
        return reason
    entry = (plan.shape_constraints, compute_dtype)
    _quant_route_reason_cache[key] = entry
    return entry


def _quant_route_reason(
    lane: str,
    fp8_block_out: int | None,
    in_features: int | None = None,
    out_features: int | None = None,
    *,
    dynamic_input: bool = False,
    preferred_dtype: torch.dtype | None = None,
) -> str | None:
    """Why the registry declines this lane's plan or shape, or None."""
    entry = _probe_lane_plan(
        lane,
        fp8_block_out,
        dynamic_input=dynamic_input,
        preferred_dtype=preferred_dtype,
    )
    if isinstance(entry, str):
        return entry
    constraints, _ = entry
    if in_features is not None and out_features is not None:
        return _check_shape_constraints(in_features, out_features, constraints)
    return None


def _build_linear_tm_quant(spec: LinearTmQuantBuildSpec):
    """Build the float-quantized linear implementation on the TurboMind
    channel.

    Neither lane has a native fallback: ``off`` names the offline-dequant
    alternative, and an unsupported device (registry rejection) is a loud
    error under both ``auto`` and ``on``.
    """
    lane = spec.lane
    state = _envs.tm_kernel_state(lane)
    label = spec.prefix or lane
    shapes = f'{spec.in_features}x{spec.out_features}'
    if state == 'off':
        raise RuntimeError(
            f'{lane} route is disabled by LMDEPLOY_TM_KERNELS={lane}=off; there is no native fallback '
            'for this checkpoint format. Dequantize the checkpoint offline (weight-only float '
            'formats have no Triton path) or clear the switch.')
    dynamic_input = False
    if lane == 'ct_fp8':
        spec_dynamic = getattr(spec, 'dynamic_input', None)
        if spec_dynamic is None:
            from lmdeploy.pytorch.models.patch import get_build_model_context

            dynamic_input = _ct_fp8_dynamic_input(get_build_model_context().quant_config)
        else:
            dynamic_input = bool(spec_dynamic)
    preferred_dtype = getattr(spec, 'dtype', None) or getattr(spec, 'preferred_dtype', None)
    entry = _probe_lane_plan(
        lane,
        spec.fp8_block_out,
        dynamic_input=dynamic_input,
        preferred_dtype=preferred_dtype,
    )
    compute_dtype: torch.dtype | None = None
    if isinstance(entry, str):
        reason: str | None = entry
    else:
        constraints, compute_dtype = entry
        reason = _check_shape_constraints(spec.in_features, spec.out_features, constraints)
    if reason is not None:
        raise RuntimeError(
            f'{lane} route is unavailable on this device: {reason}. '
            'The TurboMind kernel family is the only serving path for this format.')
    logger.info(f'Quant GEMM routing: {label} [{shapes}] -> turbomind {lane} (state={state}).')
    return TurbomindQuantLinearImpl(
        spec.in_features,
        spec.out_features,
        lane,
        spec.fp8_block_out,
        dynamic_input=dynamic_input,
        preferred_dtype=compute_dtype,
    )
