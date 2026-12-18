# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Float-quantized linear implementations driven by the TurboMind Linear API
(NVFP4 and compressed-tensors FP8 lanes).

Both lanes are weight-only float formats with no native fallback: the
TurboMind channel is the only serving path, so a declined route is a loud
error. Merged projections (gate/up, QKV) pack compatible shards into a single
handle along the output dimension (when global scales match and blocked FP8
shard widths align), falling back to one packed handle per shard and
concatenating shard outputs otherwise.

Serving queries (registry-verified on SM86):

- ``nvfp4``: NVFP4Format, fp16 compute; inputs are widened/narrowed to
  half in python like the W4A16 route.
- ``ct_fp8``: FP8Format, bf16 compute. The checkpoint's calibrated
  per-token activation quantization is a function of the serving GPU:
  on SM90 the quantized-input families run the e4m3 dynamic quant;
  on SM75/80/86 the only families declare bf16 activations, so
  bf16 inputs pass through **unquantized** (weights-only W8A16
  serving). Callers relying on the calibrated W8A8 numerics should
  verify against their serving arch.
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

_EXEC_PLAN_CACHE_MAX_SIZE = 2048
_PER_TENSOR_RTOL = 1e-5

if TYPE_CHECKING:
    from lmdeploy.turbomind.linear import Linear, Weight


def _per_tensor_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Compare two per-tensor scalars with the same tolerance as w1/w3 fusion."""
    if a.numel() == 1 and b.numel() == 1:
        af = a.float().reshape(1)
        bf = b.float().reshape(1).to(af.device)
        return bool(torch.allclose(af, bf, rtol=_PER_TENSOR_RTOL, atol=0))
    if a.shape != b.shape or a.device != b.device:
        return False
    return bool(torch.allclose(a.float(), b.float(), rtol=_PER_TENSOR_RTOL, atol=0))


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
    """Candidate compute dtypes for a float-quantized lane, in probe order.

    SM75/SM80 NVFP4 families support only ``float16`` while SM90 NVFP4 supports
    only ``bfloat16``. Prefer the caller's dtype when supported, then fall back
    to ``float16`` followed by ``bfloat16``.
    """
    if lane == 'nvfp4':
        defaults = (torch.float16, torch.bfloat16)
        if preferred_dtype in defaults:
            return (preferred_dtype, *(dt for dt in defaults if dt != preferred_dtype))
        return defaults
    return (torch.bfloat16, )


def _ct_fp8_dynamic_input(quant_config) -> bool:
    """Whether the active checkpoint configures dynamic FP8 activations."""
    if quant_config is None:
        return False
    if getattr(quant_config, 'activation_scheme', None) == 'dynamic':
        return True
    hf_cfg = getattr(quant_config, 'hf_quant_config', None)
    if not isinstance(hf_cfg, Mapping) or hf_cfg.get('quant_method') != 'compressed-tensors':
        return False
    groups = hf_cfg.get('config_groups')
    if not isinstance(groups, Mapping) or not groups:
        return False
    group = groups.get('group_0') or groups[sorted(groups)[0]]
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
    last_err: Exception | None = None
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
        self._ready_waited_streams: set[int] = set()
        self._bf16_warned = False
        self._merged_shards = False
        self._merged_out_features = 0
        self._shard_out_features: list[int] = []
        self._exec_plan_cache: dict[tuple[int, int, torch.dtype, int], object] = {}
        self._weight_version = 0

    def clear_exec_plan_cache(self) -> None:
        """Drop cached execution plans so the next forward re-queries the
        executor."""
        self._exec_plan_cache.clear()

    def tm_tune_targets(self) -> list[dict]:
        """Return dense GEMM tune targets for the currently packed handles."""
        linear = self._linear
        dtype = self._compute_dtype
        if not self._weights or linear is None or dtype is None:
            return []
        k = int(self.in_features)
        targets: list[dict] = []
        for idx, weight in enumerate(self._weights):
            if self._merged_shards:
                n = int(self._merged_out_features)
            elif idx < len(self._shard_out_features):
                n = int(self._shard_out_features[idx])
            elif len(self._weights) == 1:
                n = int(self.out_features)
            else:
                continue
            targets.append({
                'kind': 'dense',
                'linear': linear,
                'weight': weight,
                'k': k,
                'n': n,
                'dtype': dtype,
                'key': ('dense', self.lane, self.fp8_block_out, self.dynamic_input, k, n, str(dtype)),
            })
        return targets

    def _can_merge_shards(
        self,
        weights: list[torch.Tensor],
        scales: list[torch.Tensor],
        global_scales: list[torch.Tensor | None],
    ) -> bool:
        """Whether multiple shards can be concatenated along dim 0 into one
        handle."""
        if len(weights) <= 1 or len(scales) != len(weights) or len(global_scales) != len(weights):
            return False
        non_null_gs = [gs for gs in global_scales if gs is not None]
        if non_null_gs:
            if len(non_null_gs) != len(global_scales):
                return False
            gs0 = non_null_gs[0]
            if not all(_per_tensor_equal(gs0, gs) for gs in non_null_gs[1:]):
                return False

        w0 = weights[0]
        if w0.ndim != 2 or w0.shape[0] <= 0:
            return False
        for w in weights[1:]:
            if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] != w0.shape[1] or w.dtype != w0.dtype:
                return False
            if w.device != w0.device:
                return False

        s0 = scales[0]
        if s0.ndim < 1:
            return False
        for s in scales[1:]:
            if s.ndim != s0.ndim or s.shape[1:] != s0.shape[1:] or s.dtype != s0.dtype or s.device != s0.device:
                return False

        block_out = self.fp8_block_out if self.lane == 'ct_fp8' and self.fp8_block_out is not None else 1
        if self.lane == 'nvfp4':
            # weight_packed is [N, K // 2] uint8; weight_scale is [N, K // 16].
            if s0.ndim != 2 or s0.shape[1] * 8 != w0.shape[1]:
                return False
            if any(s.shape[0] != w.shape[0] for w, s in zip(weights, scales)):
                return False
        elif block_out > 1:
            # Every shard must align to fp8_block_out so scale blocks do not
            # straddle shard boundaries after concatenation.
            if s0.ndim != 2:
                return False
            for w, s in zip(weights, scales):
                if w.shape[0] % block_out != 0 or s.shape[0] != w.shape[0] // block_out:
                    return False
        else:
            if s0.ndim not in (1, 2) or (s0.ndim == 2 and s0.shape[1] != 1):
                return False
            if any(s.shape[0] != w.shape[0] for w, s in zip(weights, scales)):
                return False

        constraints = getattr(self._plan, 'shape_constraints', None)
        if constraints is not None:
            merged_out = sum(w.shape[0] for w in weights)
            merged_in = w0.shape[1] * 2 if self.lane == 'nvfp4' else w0.shape[1]
            if _check_shape_constraints(merged_in, merged_out, constraints) is not None:
                return False
        return True

    def _release(self, retire_sync: bool = True):
        weights, self._weights = self._weights, []
        self._ready_event = None
        self._ready_waited_streams.clear()
        self._exec_plan_cache.clear()
        self._merged_shards = False
        self._merged_out_features = 0
        self._shard_out_features = []
        if not weights:
            self._linear = None
            return
        # Forward is asynchronous and may use any engine stream. Release the
        # prepared weights only after all device work completes, unless the
        # caller already synchronized the device.
        if retire_sync:
            torch.cuda.synchronize()
        for weight in weights:
            weight.close()
        self._linear = None

    def sleep_release(self, retire_sync: bool = True):
        """Free the packed handles so sleep releases GPU memory.

        Resets ``_published`` so wakeup uses the event-ordered initial-load
        publish path instead of synchronizing after every layer.
        """
        self._release(retire_sync=retire_sync)
        self._published = False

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
        """Pack shard weights into the TurboMind channel.

        Compatible multi-shard projections (e.g. QKV, gate/up) are concatenated
        along the output dimension into one packed handle; incompatible shards
        keep one handle per shard. ``weights``/``scales`` hold the raw
        checkpoint-layout tensors of each shard (already TP-sliced). The
        format's ``finalize`` runs inside ``prepare_weight``: NVFP4 consumes
        the checkpoint global scale (a divisor) as-is, FP8 per-channel scales
        arrive as ``[N, 1]`` and expand to the kernel's K-grouped layout.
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
        elif self._compute_dtype is None:
            self._compute_dtype = self._plan._dtype

        weights = list(weights)
        scales = list(scales)
        if global_scales is None:
            global_scales = [None] * len(weights)
        else:
            global_scales = list(global_scales)
        merge_shards = self._can_merge_shards(weights, scales, global_scales)
        shard_out_features = [int(w.shape[0]) for w in weights]
        prepared = []
        try:
            with linear._activate():
                if merge_shards:
                    merged_w = torch.cat(weights, dim=0)
                    merged_s = torch.cat(scales, dim=0)
                    merged_gs = global_scales[0] if global_scales[0] is not None else None
                    prepared.append(
                        linear.prepare_weight(
                            merged_w,
                            plan=self._plan,
                            scales=merged_s,
                            global_scale=merged_gs,
                        ))
                else:
                    for shard_weight, shard_scales, shard_global_scale in zip(
                            weights, scales, global_scales, strict=True):
                        prepared.append(
                            linear.prepare_weight(
                                shard_weight,
                                plan=self._plan,
                                scales=shard_scales,
                                global_scale=shard_global_scale,
                            ))
        except BaseException:
            if prepared and torch.cuda.is_available():
                try:
                    torch.cuda.current_stream().synchronize()
                except Exception:
                    pass
            for weight in prepared:
                weight.close()
            raise

        if self._published:
            # Hot update: a concurrent forward may execute on any engine
            # stream. Publish only after packing completes.
            torch.cuda.current_stream().synchronize()
        else:
            # Initial load: no forward is in flight while weights load, so
            # the per-module sync is dropped. Record the packing completion
            # as an event instead; each consuming stream waits on it once
            # before its first use of the handles.
            stream = torch.cuda.current_stream()
            self._ready_event = torch.cuda.Event()
            self._ready_event.record(stream)
            self._ready_waited_streams = {stream.cuda_stream}
            self._published = True

        self._linear = linear
        self._weights = prepared
        self._merged_shards = merge_shards
        self._shard_out_features = shard_out_features
        self._merged_out_features = sum(shard_out_features) if merge_shards else 0
        self._exec_plan_cache.clear()
        self._weight_version += 1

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
        # kernels may still run on the loading stream. Track readiness per
        # consuming stream and drop the event once it completes so later
        # CUDA graph captures never wait on an external event.
        if self._ready_event is not None:
            if self._ready_event.query():
                self._ready_event = None
                self._ready_waited_streams.clear()
            else:
                stream = torch.cuda.current_stream()
                stream_id = stream.cuda_stream
                if stream_id not in self._ready_waited_streams:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            'TurboMind quant weight packing is still in flight '
                            'during CUDA graph capture; run an eager warmup or '
                            'synchronize before capturing.'
                        )
                    self._ready_event.wait(stream)
                    self._ready_waited_streams.add(stream_id)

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
        num_rows = x.shape[0]
        x_dtype = x.dtype
        weight_version = self._weight_version
        cache = self._exec_plan_cache
        for shard_idx, weight in enumerate(self._weights):
            cache_key = (shard_idx, num_rows, x_dtype, weight_version)
            if cache_key in cache:
                exec_plan = cache[cache_key]
            else:
                exec_plan = linear.get_exec_plan(x, weight)
                if len(cache) >= _EXEC_PLAN_CACHE_MAX_SIZE:
                    cache.pop(next(iter(cache)))
                cache[cache_key] = exec_plan
            out, _ = linear(x, weight, exec_plan=exec_plan)
            outs.append(out)
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)

        # The kernel has no epilogue bias. Add it per layer in python.
        if biases is not None and any(bias is not None for bias in biases):
            if self._merged_shards:
                if len(biases) != len(self._shard_out_features):
                    raise ValueError(
                        f'Expected {len(self._shard_out_features)} biases for merged shards, got {len(biases)}')
                offset = 0
                for shard_n, shard_bias in zip(self._shard_out_features, biases):
                    if shard_bias is not None:
                        if shard_bias.dtype != out.dtype:
                            shard_bias = shard_bias.to(out.dtype)
                        out[:, offset:offset + shard_n].add_(shard_bias)
                    offset += shard_n
            else:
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


# Maps (lane, fp8_block_out, dynamic_input, preferred_dtype, device) to either
# a rejection reason string or (shape_constraints, compute_dtype).
_quant_route_reason_cache: dict[
    tuple[str, int | None, bool, torch.dtype | None, int],
    str | tuple[tuple[tuple[int, int], tuple[int, int]], torch.dtype],
] = {}


def _check_shape_constraints(
    in_features: int,
    out_features: int,
    constraints: tuple[tuple[int, int], tuple[int, int]],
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
) -> str | tuple[tuple[tuple[int, int], tuple[int, int]], torch.dtype]:
    """Return ``(shape_constraints, compute_dtype)`` or a rejection reason.

    Memoized per ``(lane, fp8_block_out, dynamic_input, preferred_dtype,
    device)``: the registry verdict is device-deterministic, while each
    uncached query constructs and destroys a Linear executor (device-wide sync
    in ``close``) — O(#linears) startup syncs without the cache.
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
