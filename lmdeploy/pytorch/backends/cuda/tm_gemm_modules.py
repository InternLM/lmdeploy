# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""W4A16 linear implementation driven by the TurboMind Linear API.

Differences from the AWQ Triton W4A16 implementation:

- Activation quantization happens inside the kernel (``ConvertInput``); the
  python side only fixes shape and contiguity.
- The initial load publishes packed weights without a per-module sync. Hot
  updates keep the sync because a concurrent forward may still run on engine
  streams.
- The raw torch weights stay host-resident (CPU-direct packing); only the
  packed handle occupies device memory.
- Communication stays on the python side: ``all_reduce`` plus
  ``reduce_scatter_by_tp_sizes`` when a scatter split is requested.
"""

from typing import TYPE_CHECKING

import torch

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch import envs as _envs
from lmdeploy.utils import get_logger

from ..awq_modules import LinearW4A16Impl
from ..tm_gemm_modules import LinearTmGemmBuildSpec
from .awq_modules import AwqLinearW4A16Impl
from .tm_probe import turbomind_support_reason

logger = get_logger('lmdeploy')

# First-fallback reasons already warned at WARNING level (see
# _build_linear_tm_gemm); repeats log at debug to avoid per-layer spam.
_fallback_reasons_warned: set[str] = set()
_MAX_EXEC_PLAN_CACHE_SIZE = 2048

if TYPE_CHECKING:
    from lmdeploy.turbomind.linear import Linear, Weight


def _load_turbomind_channel():
    """Import the TurboMind linear channel, or return the blocker.

    The channel modules import the native ``_turbomind`` extension at
    module scope, so they cannot be imported on a PyTorch-only
    installation. Callers must treat ``None`` as "route unavailable" and
    keep the AWQ Triton fallback usable.
    """
    from lmdeploy import turbomind
    if not turbomind.is_available():
        return None, turbomind._import_error
    from lmdeploy.turbomind.linear import get_linear
    from lmdeploy.turbomind.weight_format import AWQFormat

    return (get_linear, AWQFormat), None


class TurbomindGemmW4A16Impl(LinearW4A16Impl):
    """Adapt AWQ W4A16 parameters to the TurboMind Linear API with CPU-direct
    packing and SiLU gate/up fusion."""

    # The channel has no one-input-many-weights entry. Keep batched
    # projections on their per-projection fallback.
    supports_batched = False

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int,
        fusion_type: str | None = None,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.fusion_type = fusion_type
        self._linear: Linear | None = None
        self._weight: Weight | None = None
        self._plan = None
        self._compute_dtype: torch.dtype | None = None
        self._published = False
        self._ready_event: torch.cuda.Event | None = None
        self._ready_waited_streams: set[int] = set()
        self._exec_plan_cache: dict[tuple[int, torch.dtype, int], object] = {}
        self._weight_version: int = 0

    def clear_exec_plan_cache(self) -> None:
        """Clear cached execution plans (e.g. after autotuning)."""
        self._exec_plan_cache.clear()

    def tm_tune_targets(self) -> list[dict]:
        """Return the packed dense GEMM target for startup autotuning."""
        if self._weight is None or self._linear is None:
            return []
        dtype = self._compute_dtype or torch.float16
        return [{
            'kind': 'dense',
            'linear': self._linear,
            'weight': self._weight,
            'k': int(self.in_features),
            'n': int(self.out_features),
            'dtype': dtype,
            'key': (
                'dense',
                'w4a16',
                int(self.in_features),
                int(self.out_features),
                int(self.group_size),
                self.fusion_type,
                str(dtype),
            ),
        }]

    def _release(self, retire_sync: bool = True):
        weight, self._weight = self._weight, None
        self._ready_event = None
        self._ready_waited_streams.clear()
        self._exec_plan_cache.clear()
        if weight is None:
            self._linear = None
            return
        # Forward is asynchronous and may use any engine stream. Release the
        # prepared weight only after all device work completes.
        if retire_sync:
            torch.cuda.synchronize()
        weight.close()
        self._linear = None

    def __del__(self):
        try:
            linear = self._linear
            if linear is None:
                return
            with torch.cuda.device(linear.device):
                self._release()
        except Exception:
            pass

    def sleep_release(self, retire_sync: bool = True):
        """Free the packed handle so sleep actually releases GPU memory.

        ``ModelAgent.sleep`` moves registered torch Parameters to CPU/meta,
        but the native packed weight is not a registered tensor and would
        otherwise stay allocated. The plan is cached, so wakeup re-packs
        from the restored torch weights without another registry walk.
        """
        self._release(retire_sync=retire_sync)
        self._published = False

    def sleep_wakeup(self, qweight, scales, qzeros, bias=None):
        """Re-pack the restored torch weights after wakeup."""
        return self.update_weights(qweight, scales, qzeros, bias)

    def update_weights(
        self,
        qweight,
        scales,
        qzeros,
        bias: torch.Tensor | None = None,
    ):
        """Pack the loader products into the TurboMind channel.

        With ``fusion_type='silu'`` the arguments are ``(gate, up)`` tuples
        and the packed handle computes ``silu(x @ gate.T) * (x @ up.T)`` in
        one kernel call.
        """
        loaded, err = _load_turbomind_channel()
        if loaded is None:
            raise RuntimeError(
                'TurboMind linear channel is unavailable on this installation.'
            ) from err
        get_linear, AWQFormat = loaded
        # Retire the previous packed weight only after the channel-import
        # check: an unavailable channel keeps serving the previous good
        # weights. Pack failures past this point (shape rejects, native
        # errors, OOM in prepare_weight/fuse_weight) still leave the layer
        # handle-less — forward raises until a corrected update re-packs —
        # matching the MoE and float lanes. The device-wide sync in
        # _release waits for in-flight forwards on any engine stream before
        # the old native buffers close, so replacement below cannot free
        # storage that is still being read.
        self._release()

        linear = get_linear()
        scale_dtype = scales[0].dtype if self.fusion_type == 'silu' else scales.dtype
        if self._plan is None:
            # The registry query is deterministic for a fixed format and
            # dtype. Cache it so hot updates skip the family walk.
            self._plan = linear.get_weight_plan(
                weight_format=AWQFormat(block_in=self.group_size),
                dtype=scale_dtype,
                fusion_type=self.fusion_type,
            )
        compute_dtype = getattr(self._plan, '_dtype', scale_dtype)

        if self.fusion_type == 'silu':
            weight = linear.fuse_weight(
                (qweight[0], qweight[1]),
                plan=self._plan,
                scales=(scales[0], scales[1]),
                zeros=(qzeros[0], qzeros[1]),
            )
        else:
            weight = linear.prepare_weight(qweight, plan=self._plan, scales=scales, zeros=qzeros)

        if self._published:
            # Hot update: a concurrent forward may execute on any engine
            # stream. Publish only after packing completes.
            torch.cuda.current_stream().synchronize()
            self._ready_event = None
            self._ready_waited_streams.clear()
        else:
            # Initial load / wakeup: no forward is in flight while weights
            # load, so the per-module sync is dropped. The transient peak stays
            # pinned to the single-layer staging upper bound. Record packing
            # completion as an event instead; each consuming stream waits on it
            # once before its first use of the handle (the recording stream is
            # already ordered after packing in FIFO order).
            stream = torch.cuda.current_stream()
            event = torch.cuda.Event()
            event.record(stream)
            self._ready_event = event
            self._ready_waited_streams = {stream.cuda_stream}
            self._published = True

        self._linear = linear
        self._weight = weight
        self._compute_dtype = compute_dtype
        self._weight_version += 1
        self._exec_plan_cache.clear()
        return qweight, scales, qzeros, bias

    def forward(
        self,
        x,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor,
        bias: torch.Tensor | None = None,
        all_reduce: bool = False,
        group: torch.distributed.ProcessGroup | None = None,
        rank: int = 0,
        scatter_size: list[int] | None = None,
    ):
        linear = self._linear
        weight = self._weight
        if weight is None:
            raise RuntimeError('update_weights() must run before forward (TM packed weight missing)')

        # Initial load / wakeup publishes the packed handle while its packing
        # kernels may still run on the loading stream. Wait once per consuming
        # stream until the event completes, then drop it.
        ready_event = self._ready_event
        if ready_event is not None:
            if ready_event.query():
                self._ready_event = None
                self._ready_waited_streams.clear()
            else:
                stream = torch.cuda.current_stream()
                stream_id = stream.cuda_stream
                if stream_id not in self._ready_waited_streams:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            'TurboMind W4A16 weight packing is still in flight '
                            'during CUDA graph capture; run an eager warmup or '
                            'synchronize before capturing.'
                        )
                    ready_event.wait(stream)
                    self._ready_waited_streams.add(stream_id)

        # The channel consumes a [m, k] row-major contiguous view in the packed
        # plan's compute dtype. DLPack exports without strides, so a
        # non-contiguous input would be read with silent layout corruption.
        # Callers passing another dtype keep the AWQ Triton contract: convert
        # in and restore the caller dtype on the way out.
        in_shape = x.shape
        input_dtype = x.dtype
        compute_dtype = self._compute_dtype or torch.float16
        x = x.flatten(0, -2)
        if input_dtype != compute_dtype:
            x = x.to(dtype=compute_dtype)
        if not x.is_contiguous():
            x = x.contiguous()

        cache_key = (x.shape[0], x.dtype, self._weight_version)
        exec_plan = self._exec_plan_cache.get(cache_key)
        if exec_plan is None:
            if len(self._exec_plan_cache) >= _MAX_EXEC_PLAN_CACHE_SIZE:
                self._exec_plan_cache.clear()
            exec_plan = linear.get_exec_plan(x, weight)
            self._exec_plan_cache[cache_key] = exec_plan
        out, _ = linear(x, weight, exec_plan=exec_plan)

        # The kernel has no epilogue bias. Add it per layer in python.
        if bias is not None:
            out = out + bias

        out = out.reshape(in_shape[:-1] + (self.out_features,))
        if out.ndim == 2:
            out = out.unsqueeze(0)
        if out.dtype != input_dtype:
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


def _build_linear_tm_gemm(spec: LinearTmGemmBuildSpec) -> LinearW4A16Impl:
    """Build the W4A16 linear implementation, preferring TurboMind GEMM.

    Reuses the shared registry probe and env semantics: ``auto`` falls
    back to the AWQ Triton kernel, a forced ``turbomind`` raises on an
    unsupported layer, any other value keeps the Triton kernel.
    """
    if spec.fusion_type == 'silu' and spec.bias:
        raise ValueError('fused gate/up projections reject bias: the epilogue '
                         'activation leaves no place for a per-half bias add')
    provider = _envs.w4a16_gemm_backend
    label = spec.prefix or 'w4a16_linear'
    shapes = f'{spec.in_features}x{spec.out_features}'
    if provider in ('auto', 'turbomind'):
        probe_kwargs = {'fusion_type': spec.fusion_type} if spec.fusion_type is not None else {}
        reason = turbomind_support_reason(
            spec.in_features, spec.out_features, spec.w_bit, spec.group_size, spec.output_dtype, **probe_kwargs
        )
        if reason is None:
            loaded, err = _load_turbomind_channel()
            if loaded is None:
                reason = f'TurboMind linear channel failed to import: {err}'
            else:
                logger.info(f'W4A16 GEMM routing: {label} [{shapes}] -> turbomind (backend={provider}).')
                return TurbomindGemmW4A16Impl(
                    spec.in_features,
                    spec.out_features,
                    spec.group_size,
                    fusion_type=spec.fusion_type,
                )
        if provider == 'turbomind':
            from lmdeploy import turbomind

            raise RuntimeError(
                f"TurboMind GEMM linear was requested but is unavailable or incompatible: {reason}."
            ) from turbomind._import_error
        detail = f'fallback: {reason}'
    else:
        # Any value other than auto/turbomind keeps the historical Triton path.
        detail = f'backend={provider}'
    if spec.fusion_type is not None:
        raise RuntimeError(
            f'AWQ Triton W4A16 linear does not support fusion_type={spec.fusion_type!r} ({detail}).'
        )
    if detail.startswith('fallback:'):
        # Auto routing silently downgrading a production layer deserves
        # visibility; warn once per distinct reason, debug afterwards.
        if detail not in _fallback_reasons_warned:
            _fallback_reasons_warned.add(detail)
            logger.warning(f'W4A16 GEMM routing: {label} [{shapes}] -> awq triton ({detail}).')
        else:
            logger.debug(f'W4A16 GEMM routing: {label} [{shapes}] -> awq triton ({detail}).')
    else:
        logger.info(f'W4A16 GEMM routing: {label} [{shapes}] -> awq triton ({detail}).')
    return AwqLinearW4A16Impl(spec.in_features, spec.out_features, spec.w_bit, spec.group_size)
