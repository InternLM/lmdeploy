# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""W4A16 grouped MoE implementation driven by the TurboMind Linear API.

Differences from ``TritonFusedMoEW4A16Impl``:

- Expert weights pack once into native handles (``LinkLinearExperts``), one
  handle per projection. Forward consumes only activations and routing.
- The slot layout follows the TurboMind blocked striding. Rows of the
  activated intermediate sit expert-major at ``offsets[e]``. The PyTorch
  sorter stays the routing source of truth, so both backends walk the same
  route table (see ``blocked_route``).
- SM86 has no gated-silu grouped family. Gate and up run as two indexed
  GEMMs and SiLU applies in python, matching the TurboMind C++ separate
  w1/w3 production path. Families that represent the fusion (SM90) pack one
  interleaved gate/up handle instead. The probe is a real ``fuse_weight``
  call, not a plan query, because some families expose a silu plan without
  a fusion block.

Communication stays on the python side (``moe_reduce``), identical to the
compressed-tensors route.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from lmdeploy.pytorch import envs as _envs
from lmdeploy.utils import get_logger

from ..tm_moe_modules import (
    FusedMoETmMXFP4BuildSpec,
    FusedMoETmMXFP4Impl,
    FusedMoETmW4A16BuildSpec,
    FusedMoETmW4A16Impl,
)

logger = get_logger('lmdeploy')

if TYPE_CHECKING:
    from lmdeploy.turbomind.linear import Weight

_EXEC_PLAN_CACHE_MAX_SIZE = 2048
_MOE_KERNELS: tuple | None = None


def _get_moe_kernels():
    """Lazily import and cache the Triton MoE helper kernels.

    Deferred so this module stays importable on CPU-only installations without
    Triton, while avoiding repeated ``importlib`` lookups on every ``forward``.
    """
    global _MOE_KERNELS
    if _MOE_KERNELS is None:
        from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
        from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import _get_sorted_idx
        from lmdeploy.pytorch.kernels.cuda.moe.tm_moe_combine import (
            tm_blocked_route,
            tm_moe_add_expert_bias_inplace,
            tm_moe_combine,
        )

        _MOE_KERNELS = (
            silu_and_mul,
            _get_sorted_idx,
            tm_blocked_route,
            tm_moe_combine,
            tm_moe_add_expert_bias_inplace,
        )
    return _MOE_KERNELS


def _get_exec_plan(
    cache: dict,
    key: tuple,
    linear,
    x: torch.Tensor,
    weight,
    *,
    offsets: torch.Tensor,
    indices: torch.Tensor | None = None,
):
    """Look up or compute a bounded-cache ``ExecPlan`` for one grouped GEMM.

    Always queries with the full ``slots`` problem geometry (never a shrunk
    ``cdiv(slots, ep)`` view): ``ExecPlan.output_spec`` bakes ``m`` for output
    and ``out_scales`` allocation, ``DispatchCache`` keys on ``m = slots``, and
    ``GetMaxSplits`` workspace clamping depends on the full ``slots`` tile
    grid. Under EP, ``linear.tune()`` measures at ``slots`` with the expected
    active fraction via ``tm_tune_targets()``.
    """
    plan = cache.get(key)
    if plan is None:
        if indices is None:
            plan = linear.get_exec_plan(x, weight, offsets=offsets)
        else:
            plan = linear.get_exec_plan(x, weight, offsets=offsets, indices=indices)
        if len(cache) >= _EXEC_PLAN_CACHE_MAX_SIZE:
            cache.clear()
        cache[key] = plan
    return plan


def _build_moe_tune_targets(
    fmt: str,
    group_size: int,
    linear,
    w13,
    w_gate,
    w_up,
    w_down,
    fused_silu: bool | None,
    hidden_dim: int,
    ffn_dim: int,
    num_experts: int,
    top_k: int,
    ep: int,
    dtype: torch.dtype,
) -> list[dict]:
    """Build the unique ``tm_tune_targets()`` entries for a packed MoE impl."""
    if linear is None or w_down is None or (w13 is None and (w_gate is None or w_up is None)):
        return []
    device_key = str(getattr(linear, 'device', ''))
    if w13 is not None:
        w_gu = w13
        n_gu = 2 * ffn_dim
        role = 'g13_fused' if fused_silu else 'g13'
    else:
        w_gu = w_gate
        n_gu = ffn_dim
        role = 'gate_up_split'
    return [
        {
            'kind': 'moe',
            'linear': linear,
            'weight': w_gu,
            'k': int(hidden_dim),
            'n': int(n_gu),
            'num_experts': int(num_experts),
            'top_k': int(top_k),
            'ep': int(ep),
            'indexed': True,
            'dtype': dtype,
            'key': (
                'moe',
                fmt,
                int(group_size),
                role,
                int(hidden_dim),
                int(n_gu),
                int(num_experts),
                int(top_k),
                int(ep),
                True,
                dtype,
                device_key,
            ),
        },
        {
            'kind': 'moe',
            'linear': linear,
            'weight': w_down,
            'k': int(ffn_dim),
            'n': int(hidden_dim),
            'num_experts': int(num_experts),
            'top_k': int(top_k),
            'ep': int(ep),
            'indexed': False,
            'dtype': dtype,
            'key': (
                'moe',
                fmt,
                int(group_size),
                'down',
                int(ffn_dim),
                int(hidden_dim),
                int(num_experts),
                int(top_k),
                int(ep),
                False,
                dtype,
                device_key,
            ),
        },
    ]


def _load_turbomind_channel():
    """Import the TurboMind channel, or return the blocker.

    The channel modules dereference the native ``_turbomind`` extension at
    module scope, so they cannot be imported on a PyTorch-only installation.
    Callers must treat ``None`` as "route unavailable".
    """
    from lmdeploy import turbomind
    if not turbomind.is_available():
        return None, turbomind._import_error
    from lmdeploy.turbomind.linear import Weight, get_linear
    from lmdeploy.turbomind.weight_format import AWQFormat, MXFP4Format

    return (get_linear, AWQFormat, MXFP4Format, Weight), None


def blocked_route(topk_ids: torch.Tensor, num_experts: int):
    """Convert flat top-k routes into the TurboMind blocked slot layout.

    Returns ``(indices, offsets, sorted_routes, valid)``:

    - ``indices`` int32 ``[num_routes]``: source token row for every slot.
      Slots sit expert-major, so ``indices[offsets[e] + i]`` is the token of
      the i-th route of expert ``e``.
    - ``offsets`` int32 ``[num_experts + 1]``: expert prefix sums. The last
      entry starts the skip block.
    - ``sorted_routes`` long ``[num_routes]``: flat route position of every
      slot, the inverse permutation for the output scatter.
    - ``valid`` bool ``[m, topk]``: false for skip sentinels.

    The PyTorch sorter behind ``_get_sorted_idx`` is the same one the triton
    fused_moe anchor uses, so both backends consume one route table. Skip
    sentinels (``-1``) park in an extra block after the last real expert.
    The grouped GEMM walks ``num_experts`` groups only, so it never writes
    their output rows. The caller zeroes them before the reduce.

    Under expert parallelism ``num_experts`` is the rank-local count, and a
    global router may legitimately emit more routes than that: routes landing
    outside ``[0, num_experts)`` (foreign experts) park in the skip block with
    the invalid sentinels and contribute nothing on this rank.
    """
    if topk_ids.dim() != 2:
        raise ValueError(f'topk_ids must be a 2D tensor, but got dim={topk_ids.dim()}')
    # Deferred: the fused_moe module imports triton kernels at module scope
    # and fails on CPU-only installs; blocked_route() must stay importable
    # so the CPU-legal probe can run.
    _, _get_sorted_idx, _, _, _ = _get_moe_kernels()

    valid = (topk_ids >= 0) & (topk_ids < num_experts)
    # Park invalid routes behind the real experts. The sorter sees one extra
    # expert; the grouped GEMM never launches that block.
    routing_ids = torch.where(valid, topk_ids, torch.full_like(topk_ids, num_experts))
    sorted_routes, exp_start, exp_end = _get_sorted_idx(routing_ids, num_experts + 1)
    offsets = torch.cat((exp_start[:num_experts], exp_end[num_experts - 1:num_experts])).to(torch.int32)
    top_k = topk_ids.shape[1]
    indices = sorted_routes.div(top_k, rounding_mode='floor').to(torch.int32)
    return indices, offsets, sorted_routes.long(), valid


class TurbomindMoeW4A16Impl(FusedMoETmW4A16Impl):
    """Adapt canonical AWQ expert tensors to the TurboMind grouped channel."""

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        hidden_dim: int,
        ffn_dim: int,
        group_size: int,
        renormalize: bool = False,
        output_dtype: torch.dtype | None = None,
        ep: int = 1,
    ):
        # ``num_experts`` is the rank-local count under EP, where the global
        # top_k may legitimately exceed it: surplus foreign routes park in
        # the skip block. The global top_k <= num_experts invariant is the
        # module builder's job, not a kernel-shape sanity check here.
        if top_k < 1 or num_experts < 1:
            raise ValueError(f'Expected top_k >= 1 and num_experts >= 1, got {top_k} and {num_experts}')
        if ep < 1:
            raise ValueError(f'Expected ep >= 1, got {ep}')
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.group_size = group_size
        self.renormalize = renormalize
        self.ep = ep
        # The activation dtype the route probed with. The scales' storage
        # dtype is always fp16, so the weight plan must not read it to learn
        # what input the family will see.
        self._activation_dtype = output_dtype or torch.float16
        self._linear = None
        self._plan: dict = {}
        self._exec_plan_cache: dict = {}
        self._weight_version: int = 0
        self._w_gate: Weight | None = None
        self._w_up: Weight | None = None
        self._w_down: Weight | None = None
        self._w13: Weight | None = None
        # False until the first pack published. Hot updates must not publish
        # while a concurrent forward may run on any engine stream.
        self._published = False
        self._ready_event: torch.cuda.Event | None = None
        self._ready_waited_streams: set[int] = set()
        # None means the fusion probe has not run yet. False is sticky: the
        # SM86 u4 families have no gated-silu block, and re-probing on every
        # hot update would waste a failed pack.
        self._fused_silu: bool | None = None

    def _weight_plan(self, linear, fusion_type: str | None, dtype: torch.dtype):
        """Cached registry plan.

        The query is deterministic per format.
        """
        key = fusion_type or 'plain'
        if key not in self._plan:
            (_, AWQFormat, _, _), err = _load_turbomind_channel()
            if AWQFormat is None:
                raise RuntimeError(
                    'TurboMind grouped MoE channel is unavailable on this installation.'
                ) from err
            self._plan[key] = linear.get_weight_plan(
                weight_format=AWQFormat(block_in=self.group_size),
                dtype=dtype,
                grouped=True,
                fusion_type=fusion_type,
            )
        return self._plan[key]

    @staticmethod
    def _expert_views(tensor: torch.Tensor) -> list[torch.Tensor]:
        """Split one stacked expert tensor into its per-expert views."""
        return [tensor[expert] for expert in range(tensor.shape[0])]

    def clear_exec_plan_cache(self) -> None:
        """Drop cached execution plans (e.g. after tuning or cache import)."""
        self._exec_plan_cache.clear()

    def tm_tune_targets(self) -> list[dict]:
        """Return unique TurboMind grouped-GEMM tuning target descriptors."""
        return _build_moe_tune_targets(
            'w4a16',
            self.group_size,
            self._linear,
            self._w13,
            self._w_gate,
            self._w_up,
            self._w_down,
            self._fused_silu,
            self.hidden_dim,
            self.ffn_dim,
            self.num_experts,
            self.top_k,
            self.ep,
            self._activation_dtype,
        )

    def _release(self, retire_sync: bool = True):
        weights = (self._w_gate, self._w_up, self._w_down, self._w13)
        self._w_gate = self._w_up = self._w_down = self._w13 = None
        self._ready_event = None
        self._ready_waited_streams.clear()
        self._exec_plan_cache.clear()
        self._weight_version += 1
        if all(weight is None for weight in weights):
            self._linear = None
            return
        if retire_sync:
            # Forward is asynchronous and may use any engine stream. Release the
            # prepared weights only after all device work completes.
            torch.cuda.synchronize()
        for weight in weights:
            if weight is not None:
                weight.close()
        self._linear = None

    def __del__(self):
        try:
            linear = self._linear
            handles = (self._w_gate, self._w_up, self._w_down, self._w13)
            if linear is None and all(weight is None for weight in handles):
                return
            if linear is not None:
                # GC may run with another thread-local current device; close
                # on the device that owns the packed weights. A pack that
                # failed mid-way leaves handles behind with no linear yet —
                # still release them on the current device.
                with torch.cuda.device(linear.device):
                    self._release()
            else:
                self._release()
        except Exception:
            pass

    def update_weights(
        self,
        gate_up_qweight: torch.Tensor,
        gate_up_scales: torch.Tensor,
        gate_up_qzeros: torch.Tensor,
        down_qweight: torch.Tensor,
        down_scales: torch.Tensor,
        down_qzeros: torch.Tensor,
    ):
        """Pack the canonical AWQ expert tensors into the TurboMind channel."""
        loaded, err = _load_turbomind_channel()
        if loaded is None:
            raise RuntimeError(
                'TurboMind grouped MoE channel is unavailable on this installation.'
            ) from err
        # Retire the previous handles only after the channel check: an
        # unavailable channel keeps serving the previous good weights. Release
        # happens before packing to avoid holding 2x packed expert VRAM; if
        # packing fails past this point, any intermediate handles are closed
        # below and the layer stays handle-less until a subsequent
        # update_weights() succeeds.
        self._release()

        num_words = self.ffn_dim // 8
        gate_qweight = gate_up_qweight[..., :num_words]
        up_qweight = gate_up_qweight[..., num_words:]
        gate_scales = gate_up_scales[..., :self.ffn_dim]
        up_scales = gate_up_scales[..., self.ffn_dim:]
        gate_qzeros = gate_up_qzeros[..., :num_words]
        up_qzeros = gate_up_qzeros[..., num_words:]

        get_linear, _, _, _ = loaded

        linear = get_linear()
        dtype = self._activation_dtype
        new_w13 = new_w_gate = new_w_up = new_w_down = None
        ready_event: torch.cuda.Event | None = None
        try:
            if self._fused_silu is None:
                # The probe is the pack itself: families without a fusion block
                # (SM86 u4) reject inside fuse_weight, and the fallback packing
                # below keeps the layer on the separate w1/w3 path.
                try:
                    new_w13 = linear.fuse_weight(
                        (self._expert_views(gate_qweight), self._expert_views(up_qweight)),
                        plan=self._weight_plan(linear, 'silu', dtype),
                        scales=(self._expert_views(gate_scales), self._expert_views(up_scales)),
                        zeros=(self._expert_views(gate_qzeros), self._expert_views(up_qzeros)),
                    )
                    self._fused_silu = True
                except NotImplementedError:
                    # Sticky: the sticky flag spares hot updates a repeated
                    # failed pack on devices without a fused family.
                    self._fused_silu = False

            if self._fused_silu:
                if new_w13 is None:
                    new_w13 = linear.fuse_weight(
                        (self._expert_views(gate_qweight), self._expert_views(up_qweight)),
                        plan=self._weight_plan(linear, 'silu', dtype),
                        scales=(self._expert_views(gate_scales), self._expert_views(up_scales)),
                        zeros=(self._expert_views(gate_qzeros), self._expert_views(up_qzeros)),
                    )
            else:
                plan = self._weight_plan(linear, None, dtype)
                constraints = getattr(plan, 'shape_constraints', None)
                if constraints is not None and len(constraints) == 2:
                    (_, min_n), (_, align_n) = constraints
                else:
                    min_n, align_n = 1, 1
                packed_n = 2 * self.ffn_dim
                if packed_n >= min_n and packed_n % align_n == 0:
                    try:
                        new_w13 = linear.prepare_weight(
                            self._expert_views(gate_up_qweight),
                            plan=plan,
                            scales=self._expert_views(gate_up_scales),
                            zeros=self._expert_views(gate_up_qzeros),
                        )
                    except (NotImplementedError, ValueError, RuntimeError) as e:
                        if isinstance(e, torch.cuda.OutOfMemoryError):
                            raise
                        logger.debug(
                            f'Single packed gate_up weight failed (n={packed_n}); falling back to split handles: {e}')
                        new_w13 = None
                if new_w13 is None:
                    new_w_gate = linear.prepare_weight(
                        self._expert_views(gate_qweight),
                        plan=plan,
                        scales=self._expert_views(gate_scales),
                        zeros=self._expert_views(gate_qzeros),
                    )
                    new_w_up = linear.prepare_weight(
                        self._expert_views(up_qweight),
                        plan=plan,
                        scales=self._expert_views(up_scales),
                        zeros=self._expert_views(up_qzeros),
                    )
            new_w_down = linear.prepare_weight(
                self._expert_views(down_qweight),
                plan=self._weight_plan(linear, None, dtype),
                scales=self._expert_views(down_scales),
                zeros=self._expert_views(down_qzeros),
            )

            if self._published:
                # Hot update: a concurrent forward may execute on any engine
                # stream. Forward reads the handle fields directly, so none of
                # them may point at in-flight packing — publish everything only
                # after the packing work completes.
                torch.cuda.current_stream().synchronize()
            else:
                # Initial load: no forward is in flight while weights load, so
                # the per-module sync is dropped. Record the packing completion
                # as an event instead; each consuming stream waits on it once
                # before its first use of the handles.
                stream = torch.cuda.current_stream()
                ready_event = torch.cuda.Event()
                ready_event.record(stream)
        except BaseException:
            handles = (new_w13, new_w_gate, new_w_up, new_w_down)
            if any(h is not None for h in handles) and torch.cuda.is_available():
                try:
                    torch.cuda.current_stream().synchronize()
                except Exception:
                    pass
            for handle in handles:
                if handle is not None:
                    handle.close()
            raise

        self._ready_event = ready_event
        self._ready_waited_streams = {stream.cuda_stream} if ready_event is not None else set()
        self._exec_plan_cache.clear()
        self._weight_version += 1
        self._published = True
        self._w13 = new_w13
        self._w_gate = new_w_gate
        self._w_up = new_w_up
        self._w_down = new_w_down
        self._linear = linear

    def sleep_release(self, retire_sync: bool = True):
        """Free the packed expert handles so sleep actually releases GPU
        memory.

        ``ModelAgent.sleep`` moves registered torch Parameters to CPU/meta,
        but the packed expert weights are not registered tensors and would
        otherwise stay allocated.
        """
        self._release(retire_sync=retire_sync)
        self._published = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
    ):
        """Run the routed experts on the blocked slot layout and reduce."""
        if self._w_down is None or (self._w13 is None and (self._w_gate is None or self._w_up is None)):
            raise RuntimeError('update_weights() must run before forward (TM packed expert weights missing)')
        # Initial load publishes the packed handles while their packing
        # kernels may still run on the loading stream. Wait on the recorded
        # readiness event once per consuming stream and drop it once completed.
        ready_event = self._ready_event
        if ready_event is not None:
            if ready_event.query():
                self._ready_event = None
                self._ready_waited_streams.clear()
            else:
                stream = torch.cuda.current_stream()
                if stream.cuda_stream not in self._ready_waited_streams:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            'TurboMind MoE weight packing is still in flight '
                            'during CUDA graph capture; run an eager warmup or '
                            'synchronize before capturing.'
                        )
                    ready_event.wait(stream)
                    self._ready_waited_streams.add(stream.cuda_stream)
        linear = self._linear

        x = hidden_states.flatten(0, -2)
        if not x.is_contiguous():
            x = x.contiguous()
        num_tokens = x.shape[0]
        if num_tokens == 0:
            return x.new_zeros((0, self.hidden_dim))

        silu_and_mul, _, tm_blocked_route, tm_moe_combine, _ = _get_moe_kernels()

        indices, offsets, inv_slots, _ = tm_blocked_route(topk_ids, self.num_experts)
        slots = indices.shape[0]
        weight_version = self._weight_version

        if self._fused_silu:
            exec13 = _get_exec_plan(
                self._exec_plan_cache,
                ('g13', slots, x.dtype, weight_version),
                linear,
                x,
                self._w13,
                offsets=offsets,
                indices=indices,
            )
            inter, _ = linear.forward_moe(x, self._w13, exec_plan=exec13, offsets=offsets, indices=indices)
            if inter.shape[-1] != self.ffn_dim:
                raise RuntimeError(
                    f'The fused SiLU family returned {inter.shape[-1]} columns, expected {self.ffn_dim}; '
                    'the family does not apply the epilogue activation it advertised.')
        elif self._w13 is not None:
            exec13 = _get_exec_plan(
                self._exec_plan_cache,
                ('g13', slots, x.dtype, weight_version),
                linear,
                x,
                self._w13,
                offsets=offsets,
                indices=indices,
            )
            inter_gu, _ = linear.forward_moe(x, self._w13, exec_plan=exec13, offsets=offsets, indices=indices)
            inter = silu_and_mul(inter_gu)
        else:
            # Fallback when single-handle gate_up packing is unavailable: write
            # gate and up straight into the two halves of one pre-allocated
            # buffer so silu_and_mul runs without an extra torch.cat copy.
            exec13 = _get_exec_plan(
                self._exec_plan_cache,
                ('g13', slots, x.dtype, weight_version),
                linear,
                x,
                self._w_gate,
                offsets=offsets,
                indices=indices,
            )
            gate, _ = linear.forward_moe(x, self._w_gate, exec_plan=exec13, offsets=offsets, indices=indices)
            up, _ = linear.forward_moe(x, self._w_up, exec_plan=exec13, offsets=offsets, indices=indices)
            inter = silu_and_mul(torch.cat((gate, up), dim=-1))

        # The grouped GEMM consumes the slot-major activation with pointer
        # shifts only; rows of the output sit at offsets[e].
        exec2 = _get_exec_plan(
            self._exec_plan_cache,
            ('down', slots, inter.dtype, weight_version),
            linear,
            inter,
            self._w_down,
            offsets=offsets,
        )
        slot_out, _ = linear.forward_moe(inter, self._w_down, exec_plan=exec2, offsets=offsets)
        return tm_moe_combine(slot_out, inv_slots, topk_weights, fp32_acc=True, renormalize=self.renormalize)


# Registry verdicts are deterministic per (group_size, dtype, device); cache
# the translated constraints (matching ``tm_probe._PLAN_CONSTRAINTS_CACHE``) so
# per-layer probes do not churn short-lived executors and device syncs.
_MOE_PLAN_CONSTRAINTS_CACHE: dict = {}


def _moe_registry_constraints(group_size: int, probe_dtype: torch.dtype):
    """Return the grouped AWQ registry shape constraints, or a rejection
    string."""
    key = (group_size, probe_dtype, torch.cuda.current_device())
    if key in _MOE_PLAN_CONSTRAINTS_CACHE:
        return _MOE_PLAN_CONSTRAINTS_CACHE[key]

    from lmdeploy.turbomind.linear import get_linear
    from lmdeploy.turbomind.weight_format import AWQFormat

    try:
        plan = get_linear().get_weight_plan(
            weight_format=AWQFormat(block_in=group_size),
            dtype=probe_dtype,
            grouped=True,
        )
    except NotImplementedError as e:
        logger.debug('TurboMind grouped probe rejected format '
                     f'awq group_size={group_size} dtype={probe_dtype}: {e}')
        constraints = (f'no grouped GEMM family accepts awq group_size={group_size} '
                       f'dtype={probe_dtype}: {e}')
    else:
        constraints = plan.shape_constraints
    _MOE_PLAN_CONSTRAINTS_CACHE[key] = constraints
    return constraints


def turbomind_moe_support_reason(in_features: int, out_features: int, w_bit: int, group_size: int,
                                 dtype: torch.dtype | None = None) -> str | None:
    """Return why the TurboMind grouped MoE route cannot serve this expert
    shape, or None when it can.

    Mirrors ``tm_probe.turbomind_support_reason`` with ``grouped=True``. The
    kernel registry is the ground truth. This probe only translates its
    verdict into a readable reason.
    """
    if w_bit != 4:
        return f'w_bit must be 4, but got {w_bit}'
    if group_size <= 0:
        return f'group_size must be positive, but got {group_size}'
    if not torch.cuda.is_available():
        return 'CUDA is unavailable'

    from lmdeploy import turbomind
    if not turbomind.is_available():
        return 'TurboMind native modules are not built'

    probe_dtype = torch.float16 if dtype is None else dtype
    constraints = _moe_registry_constraints(group_size, probe_dtype)
    if isinstance(constraints, str):
        return constraints

    (min_k, min_n), (align_k, align_n) = constraints
    for name, in_features_dim, out_features_dim in (('gate_up', in_features, out_features),
                                                    ('down', out_features, in_features)):
        if in_features_dim % align_k != 0:
            return f'{name}: K must be a multiple of {align_k}, but got {in_features_dim}'
        if out_features_dim % align_n != 0:
            return f'{name}: N must be a multiple of {align_n}, but got {out_features_dim}'
        if in_features_dim < min_k:
            return f'{name}: K must be at least {min_k}, but got {in_features_dim}'
        if out_features_dim < min_n:
            return f'{name}: N must be at least {min_n}, but got {out_features_dim}'
        # The loader allocates floor(K / group_size) scale rows while real
        # checkpoints carry ceil(K / group_size): a K that is not a group
        # multiple passes the registry alignment above and then fails at
        # load with a misleading slicing error. Reject it here, where the
        # reason is real.
        if in_features_dim % group_size != 0:
            return (f'{name}: K must be a multiple of the group size {group_size} so the '
                    f'scale groups stay coherent, but got {in_features_dim}')
    return None


def tm_moe_route(group_size: int,
                 w_bit: int,
                 dtype: torch.dtype | None,
                 hidden_dim: int,
                 ffn_dim: int,
                 prefix: str = '') -> str | None:
    """Decide the grouped MoE route with the unified TM kernel semantics.

    ``LMDEPLOY_TM_KERNELS`` decides through the ``moe_grouped`` class;
    with the big env silent for that class, the legacy
    ``LMDEPLOY_W4A16_GEMM_BACKEND`` keeps its three states.
    ``auto`` probes and reports the fallback reason. ``on`` raises on an
    unsupported layer. ``off`` routes straight to the triton fused_moe
    path. Returns None when the TurboMind grouped route serves this
    layer, else the reason string.
    """
    state = _envs.tm_kernel_state('moe_grouped')
    label = prefix or 'w4a16_moe'
    shapes = f'{hidden_dim}x{ffn_dim}'
    if state == 'off':
        logger.info(f'W4A16 MoE GEMM routing: {label} [{shapes}] -> fused_moe triton (backend={state}).')
        return f'W4A16 GEMM backend={state}'
    reason = turbomind_moe_support_reason(hidden_dim, ffn_dim, w_bit, group_size, dtype)
    if reason is None:
        logger.info(f'W4A16 MoE GEMM routing: {label} [{shapes}] -> turbomind (backend={state}).')
        return None
    if state == 'on':
        from lmdeploy import turbomind

        cause = turbomind._import_error
        raise RuntimeError(
            f'TurboMind grouped MoE GEMM was requested but is unavailable or incompatible: {reason}.'
        ) from cause
    logger.info(f'W4A16 MoE GEMM routing: {label} [{shapes}] -> fused_moe triton (fallback: {reason}).')
    return reason


def _build_fused_moe_tm(spec: FusedMoETmW4A16BuildSpec) -> FusedMoETmW4A16Impl:
    """Build the grouped MoE implementation on the TurboMind channel.

    The module builder consults ``tm_moe_route`` before choosing this
    implementation. Reaching the builder with a declined route means an env
    flip between the two build steps. Fail loudly instead of silently
    switching the weight layout.
    """
    if _envs.tm_kernel_state('moe_grouped') == 'off':
        raise RuntimeError(
            'TurboMind grouped MoE spec built while the moe_grouped kernel state is off '
            '(LMDEPLOY_TM_KERNELS or LMDEPLOY_W4A16_GEMM_BACKEND); '
            'the route decision and the operator build disagree.')
    return TurbomindMoeW4A16Impl(
        top_k=spec.top_k,
        num_experts=spec.num_experts,
        hidden_dim=spec.hidden_dim,
        ffn_dim=spec.ffn_dim,
        group_size=spec.group_size,
        renormalize=spec.renormalize,
        output_dtype=spec.output_dtype,
        ep=spec.ep,
    )


class TurbomindMoeMXFP4Impl(FusedMoETmMXFP4Impl):
    """Adapt checkpoint-native MXFP4 expert tensors to the TurboMind grouped
    channel.

    Mirrors ``TurbomindMoeW4A16Impl`` with two differences: the weight plan
    queries the MXFP4 format (e2m1 blocks, e8m0 scales, group 32), and
    expert bias has no kernel epilogue — it is applied python-side at the
    blocked-slot granularity in ``forward``.
    """

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        hidden_dim: int,
        ffn_dim: int,
        group_size: int,
        renormalize: bool = False,
        output_dtype: torch.dtype | None = None,
        act_func: Callable | None = None,
        ep: int = 1,
    ):
        # ``num_experts`` is the rank-local count under EP, where the global
        # top_k may legitimately exceed it: surplus foreign routes park in
        # the skip block. The global top_k <= num_experts invariant is the
        # module builder's job, not a kernel-shape sanity check here.
        if top_k < 1 or num_experts < 1:
            raise ValueError(f'Expected top_k >= 1 and num_experts >= 1, got {top_k} and {num_experts}')
        if ep < 1:
            raise ValueError(f'Expected ep >= 1, got {ep}')
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.group_size = group_size
        # The MXFP4 checkpoint contract and the TurboMind channel are fixed
        # at 32 elements per scale group (e2m1 codes packed 16-per-byte
        # lane, one e8m0 scale per 32 elements). Fail at construction rather
        # than silently mismatching the packed layout if a future spec
        # changes the group size.
        if group_size != 32:
            raise ValueError(f'MXFP4 MoE requires group_size == 32, got {group_size}')
        self.renormalize = renormalize
        self.ep = ep
        # The activation dtype the route probed with. The mxfp4 families
        # compute in bf16; the plan must be queried with the same dtype the
        # activations will have.
        self._activation_dtype = output_dtype or torch.bfloat16
        # A custom gated activation (e.g. gpt-oss clamped silu-mul) is not
        # the plain SiLU the fused-SiLU epilogue bakes in, so the fused
        # probe is skipped entirely and gate/up pack with epilogue kNone.
        self._act_func = act_func
        self._linear = None
        # The device that owns the packed handles; recorded at the first
        # successful pack for the __del__ mid-pack-failure fallback.
        self._pack_device: torch.device | None = None
        self._plan: dict = {}
        self._exec_plan_cache: dict = {}
        self._weight_version: int = 0
        self._w_gate: Weight | None = None
        self._w_up: Weight | None = None
        self._w_down: Weight | None = None
        self._w13: Weight | None = None
        self._gate_up_bias: torch.Tensor | None = None
        self._down_bias: torch.Tensor | None = None
        # False until the first pack published. Hot updates must not publish
        # while a concurrent forward may run on any engine stream.
        self._published = False
        self._ready_event: torch.cuda.Event | None = None
        self._ready_waited_streams: set[int] = set()
        # None means the fusion probe has not run yet. False is sticky:
        # re-probing on every hot update would waste a failed pack.
        self._fused_silu: bool | None = None

    def _weight_plan(self, linear, fusion_type: str | None, dtype: torch.dtype):
        """Cached registry plan.

        The query is deterministic per format.
        """
        key = fusion_type or 'plain'
        if key not in self._plan:
            (_, _, MXFP4Format, _), err = _load_turbomind_channel()
            if MXFP4Format is None:
                raise RuntimeError(
                    'TurboMind grouped MoE channel is unavailable on this installation.'
                ) from err
            self._plan[key] = linear.get_weight_plan(
                weight_format=MXFP4Format(),
                dtype=dtype,
                grouped=True,
                fusion_type=fusion_type,
            )
        return self._plan[key]

    @staticmethod
    def _expert_views(tensor: torch.Tensor) -> list[torch.Tensor]:
        """Split one stacked expert tensor into its per-expert views."""
        return [tensor[expert] for expert in range(tensor.shape[0])]

    def _block_views(self, blocks: torch.Tensor) -> list[torch.Tensor]:
        """Per-expert block views in the orientation MXFP4Format consumes.

        The module stores checkpoint-native ``[E, N, K // 2]`` bytes; the
        format's normalize expects the two packed codes per byte exposed as
        16 u4 lanes per group: ``[N, K // group_size, 16]``.
        """
        groups = blocks.shape[-1] * 2 // self.group_size
        return [blocks[expert].unflatten(-1, (groups, 16)) for expert in range(blocks.shape[0])]

    def clear_exec_plan_cache(self) -> None:
        """Drop cached execution plans (e.g. after tuning or cache import)."""
        self._exec_plan_cache.clear()

    def tm_tune_targets(self) -> list[dict]:
        """Return unique TurboMind grouped-GEMM tuning target descriptors."""
        return _build_moe_tune_targets(
            'mxfp4',
            self.group_size,
            self._linear,
            self._w13,
            self._w_gate,
            self._w_up,
            self._w_down,
            self._fused_silu,
            self.hidden_dim,
            self.ffn_dim,
            self.num_experts,
            self.top_k,
            self.ep,
            self._activation_dtype,
        )

    def _release(self, retire_sync: bool = True):
        weights = (self._w_gate, self._w_up, self._w_down, self._w13)
        self._w_gate = self._w_up = self._w_down = self._w13 = None
        self._ready_event = None
        self._ready_waited_streams.clear()
        self._exec_plan_cache.clear()
        self._weight_version += 1
        if all(weight is None for weight in weights):
            # Nothing was ever published (or everything already released):
            # no forward can be reading the biases, drop them immediately.
            self._gate_up_bias = self._down_bias = None
            self._linear = None
            return
        if retire_sync:
            # Forward is asynchronous and may use any engine stream. Release the
            # prepared weights — and the bias copies a concurrent forward may
            # still be reading — only after all device work completes.
            torch.cuda.synchronize()
        self._gate_up_bias = self._down_bias = None
        for weight in weights:
            if weight is not None:
                weight.close()
        self._linear = None

    def __del__(self):
        try:
            linear = self._linear
            handles = (self._w_gate, self._w_up, self._w_down, self._w13)
            if linear is None and all(weight is None for weight in handles):
                return
            if linear is not None:
                # GC may run with another thread-local current device; close
                # on the device that owns the packed weights.
                with torch.cuda.device(linear.device):
                    self._release()
            else:
                # A pack that failed mid-way leaves handles behind with no
                # linear yet: close them on the recorded pack device so a
                # mismatched thread-local current device cannot free the
                # wrong context's memory.
                device = self._pack_device
                if device is not None:
                    with torch.cuda.device(device):
                        self._release()
                else:
                    self._release()
        except Exception:
            pass

    def update_weights(
        self,
        gate_up_blocks: torch.Tensor,
        gate_up_scales: torch.Tensor,
        gate_up_bias: torch.Tensor | None,
        down_blocks: torch.Tensor,
        down_scales: torch.Tensor,
        down_bias: torch.Tensor | None,
    ):
        """Pack the checkpoint-native MXFP4 expert tensors into the channel."""
        loaded, err = _load_turbomind_channel()
        if loaded is None:
            raise RuntimeError(
                'TurboMind grouped MoE channel is unavailable on this installation.'
            ) from err
        if self._act_func is None and gate_up_bias is not None:
            # Without a python-side activation override the route tries the
            # fused SiLU lane, whose epilogue bakes the activation into gate
            # and up and has nowhere to put their bias. Fail here, at pack
            # time, instead of on every forward call (and before retiring
            # previously packed handles).
            raise ValueError(
                'The TurboMind grouped MXFP4 fused SiLU lane cannot apply gate/up bias '
                '(the epilogue fuses gate and up); the checkpoint provides gate_up bias '
                'and no act_func override is configured. Use the split lane (pass an '
                'act_func) or drop the bias.')
        # Retire the previous handles after the upfront checks: an unavailable
        # channel or invalid bias configuration keeps serving the previous good
        # weights. Release happens before packing to avoid holding 2x packed
        # expert VRAM; if packing fails past this point, any intermediate
        # handles are closed below and the layer stays handle-less until a
        # subsequent update_weights() succeeds.
        self._release()
        get_linear, _, _, _ = loaded

        linear = get_linear()
        # Record where the packed handles live so __del__ can scope a
        # stranded mid-pack failure to the right device.
        self._pack_device = linear.device

        # The module deinterleaved the fused output dim at load: the gate
        # rows occupy the first ffn_dim slots, the up rows the second.
        gate_blocks = gate_up_blocks[..., :self.ffn_dim, :]
        up_blocks = gate_up_blocks[..., self.ffn_dim:, :]
        gate_scales = gate_up_scales[..., :self.ffn_dim, :]
        up_scales = gate_up_scales[..., self.ffn_dim:, :]

        dtype = self._activation_dtype
        new_w13 = new_w_gate = new_w_up = new_w_down = None
        ready_event: torch.cuda.Event | None = None
        try:
            if self._act_func is not None:
                self._fused_silu = False
            elif self._fused_silu is None:
                # Plain SiLU-mul: the fused lane is legal, probe it once. The
                # probe is the pack itself: families without a fusion block
                # reject inside fuse_weight, and the fallback packing below
                # keeps the layer on the non-fused path.
                try:
                    new_w13 = linear.fuse_weight(
                        (self._block_views(gate_blocks), self._block_views(up_blocks)),
                        plan=self._weight_plan(linear, 'silu', dtype),
                        scales=(self._expert_views(gate_scales), self._expert_views(up_scales)),
                    )
                    self._fused_silu = True
                except NotImplementedError:
                    # Sticky: the sticky flag spares hot updates a repeated
                    # failed pack on devices without a fused family.
                    self._fused_silu = False

            if self._fused_silu:
                if new_w13 is None:
                    new_w13 = linear.fuse_weight(
                        (self._block_views(gate_blocks), self._block_views(up_blocks)),
                        plan=self._weight_plan(linear, 'silu', dtype),
                        scales=(self._expert_views(gate_scales), self._expert_views(up_scales)),
                    )
            else:
                plan = self._weight_plan(linear, None, dtype)
                constraints = getattr(plan, 'shape_constraints', None)
                if constraints is not None and len(constraints) == 2:
                    (_, min_n), (_, align_n) = constraints
                else:
                    min_n, align_n = 1, 1
                packed_n = 2 * self.ffn_dim
                if packed_n >= min_n and packed_n % align_n == 0:
                    try:
                        new_w13 = linear.prepare_weight(
                            self._block_views(gate_up_blocks),
                            plan=plan,
                            scales=self._expert_views(gate_up_scales),
                        )
                    except (NotImplementedError, ValueError, RuntimeError) as e:
                        if isinstance(e, torch.cuda.OutOfMemoryError):
                            raise
                        logger.debug(
                            f'Single packed MXFP4 gate_up weight failed (n={packed_n}); '
                            f'falling back to split handles: {e}')
                        new_w13 = None
                if new_w13 is None:
                    new_w_gate = linear.prepare_weight(
                        self._block_views(gate_blocks),
                        plan=plan,
                        scales=self._expert_views(gate_scales),
                    )
                    new_w_up = linear.prepare_weight(
                        self._block_views(up_blocks),
                        plan=plan,
                        scales=self._expert_views(up_scales),
                    )
            new_w_down = linear.prepare_weight(
                self._block_views(down_blocks),
                plan=self._weight_plan(linear, None, dtype),
                scales=self._expert_views(down_scales),
            )

            # Bias has no kernel epilogue on this route. Keep rank-local device
            # copies for forward: the source parameters are CPU-resident under
            # the CPU-direct flow (and the caller may pass device tensors in
            # tests), so the forward-side copies are explicitly moved. They are
            # freed in ``_release`` (hot update, sleep) so they never outlive
            # the packed weights.
            new_gate_up_bias = None if gate_up_bias is None else gate_up_bias.detach().to(dtype).cuda().contiguous()
            new_down_bias = None if down_bias is None else down_bias.detach().to(dtype).cuda().contiguous()

            if self._published:
                # Hot update: a concurrent forward may execute on any engine
                # stream. Forward reads the handle fields directly, so none of
                # them may point at in-flight packing — publish everything only
                # after the packing work completes.
                torch.cuda.current_stream().synchronize()
            else:
                # Initial load: no forward is in flight while weights load, so
                # the per-module sync is dropped. Record the packing completion
                # as an event instead; each consuming stream waits on it once
                # before its first use of the handles.
                stream = torch.cuda.current_stream()
                ready_event = torch.cuda.Event()
                ready_event.record(stream)
        except BaseException:
            handles = (new_w13, new_w_gate, new_w_up, new_w_down)
            if any(h is not None for h in handles) and torch.cuda.is_available():
                try:
                    torch.cuda.current_stream().synchronize()
                except Exception:
                    pass
            for handle in handles:
                if handle is not None:
                    handle.close()
            raise

        self._ready_event = ready_event
        self._ready_waited_streams = {stream.cuda_stream} if ready_event is not None else set()
        self._exec_plan_cache.clear()
        self._weight_version += 1
        self._published = True
        self._w13 = new_w13
        self._w_gate = new_w_gate
        self._w_up = new_w_up
        self._w_down = new_w_down
        self._gate_up_bias = new_gate_up_bias
        self._down_bias = new_down_bias
        self._linear = linear

    def sleep_release(self, retire_sync: bool = True):
        """Free the packed expert handles and device bias copies so sleep
        actually releases GPU memory.

        ``ModelAgent.sleep`` moves registered torch Parameters to CPU/meta,
        but the packed expert weights and the bias copies held here are not
        registered tensors and would otherwise stay allocated.
        """
        self._release(retire_sync=retire_sync)
        self._published = False

    def _slot_experts(self, offsets: torch.Tensor, slots: int) -> torch.Tensor:
        """Expert id of every blocked slot.

        The skip block past
        ``offsets[num_experts]`` parks at expert 0; its rows are zeroed
        downstream before the weighted reduce.
        """
        counts = offsets[1:self.num_experts + 1] - offsets[:self.num_experts]
        tail = slots - offsets[self.num_experts:self.num_experts + 1]
        counts = torch.cat((counts, tail)).long()
        ids = torch.arange(self.num_experts + 1, device=offsets.device, dtype=torch.long)
        # ``slots`` is known statically (num_tokens * top_k), so the repeat
        # needs no device->host sync: tensor-repeat without ``output_size``
        # synchronizes and is illegal inside a CUDA graph capture.
        return torch.repeat_interleave(ids % self.num_experts, counts, output_size=slots)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
    ):
        """Run the routed experts on the blocked slot layout and reduce."""
        if self._w_down is None or (self._w13 is None and (self._w_gate is None or self._w_up is None)):
            raise RuntimeError('update_weights() must run before forward (TM packed expert weights missing)')
        # Initial load publishes the packed handles while their packing
        # kernels may still run on the loading stream. Wait on the recorded
        # readiness event once per consuming stream and drop it once completed.
        ready_event = self._ready_event
        if ready_event is not None:
            if ready_event.query():
                self._ready_event = None
                self._ready_waited_streams.clear()
            else:
                stream = torch.cuda.current_stream()
                if stream.cuda_stream not in self._ready_waited_streams:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            'TurboMind MoE weight packing is still in flight '
                            'during CUDA graph capture; run an eager warmup or '
                            'synchronize before capturing.'
                        )
                    ready_event.wait(stream)
                    self._ready_waited_streams.add(stream.cuda_stream)

        linear = self._linear

        x = hidden_states.flatten(0, -2)
        if not x.is_contiguous():
            x = x.contiguous()
        num_tokens = x.shape[0]
        if num_tokens == 0:
            return x.new_zeros((0, self.hidden_dim))

        if self._fused_silu and self._gate_up_bias is not None:
            raise RuntimeError(
                'The fused SiLU lane cannot apply gate/up bias python-side '
                '(the epilogue fuses gate and up); use the split lane.')

        silu_and_mul, _, tm_blocked_route, tm_moe_combine, tm_moe_add_expert_bias_inplace = _get_moe_kernels()

        # slot_experts is only needed for in-place gate_up bias; down_bias is
        # indexed directly from topk_ids inside tm_moe_combine.
        indices, offsets, inv_slots, slot_experts = tm_blocked_route(
            topk_ids,
            self.num_experts,
            need_slot_experts=(self._gate_up_bias is not None),
        )
        slots = indices.shape[0]
        weight_version = self._weight_version

        if self._fused_silu:
            exec13 = _get_exec_plan(
                self._exec_plan_cache,
                ('g13', slots, x.dtype, weight_version),
                linear,
                x,
                self._w13,
                offsets=offsets,
                indices=indices,
            )
            inter, _ = linear.forward_moe(x, self._w13, exec_plan=exec13, offsets=offsets, indices=indices)
            if inter.shape[-1] != self.ffn_dim:
                raise RuntimeError(
                    f'The fused SiLU family returned {inter.shape[-1]} columns, expected {self.ffn_dim}; '
                    'the family does not apply the epilogue activation it advertised.')
        else:
            if self._w13 is not None:
                exec13 = _get_exec_plan(
                    self._exec_plan_cache,
                    ('g13', slots, x.dtype, weight_version),
                    linear,
                    x,
                    self._w13,
                    offsets=offsets,
                    indices=indices,
                )
                inter_gu, _ = linear.forward_moe(x, self._w13, exec_plan=exec13, offsets=offsets, indices=indices)
            else:
                exec13 = _get_exec_plan(
                    self._exec_plan_cache,
                    ('g13', slots, x.dtype, weight_version),
                    linear,
                    x,
                    self._w_gate,
                    offsets=offsets,
                    indices=indices,
                )
                gate, _ = linear.forward_moe(x, self._w_gate, exec_plan=exec13, offsets=offsets, indices=indices)
                up, _ = linear.forward_moe(x, self._w_up, exec_plan=exec13, offsets=offsets, indices=indices)
                inter_gu = torch.cat((gate, up), dim=-1)
            if self._gate_up_bias is not None:
                # Bias sits on the gate/up projections: add it in place to the
                # concatenated intermediate before the (nonlinear) gated
                # activation, skipping invalid/foreign slots.
                tm_moe_add_expert_bias_inplace(inter_gu, slot_experts, self._gate_up_bias)
            if self._act_func is not None:
                inter = self._act_func(inter_gu)
            else:
                inter = silu_and_mul(inter_gu)

        # The grouped GEMM consumes the slot-major activation with pointer
        # shifts only; rows of the output sit at offsets[e].
        exec2 = _get_exec_plan(
            self._exec_plan_cache,
            ('down', slots, inter.dtype, weight_version),
            linear,
            inter,
            self._w_down,
            offsets=offsets,
        )
        slot_out, _ = linear.forward_moe(inter, self._w_down, exec_plan=exec2, offsets=offsets)
        down_bias = self._down_bias
        return tm_moe_combine(
            slot_out,
            inv_slots,
            topk_weights,
            fp32_acc=True,
            bias=down_bias,
            expert_ids=topk_ids if down_bias is not None else None,
            renormalize=self.renormalize,
        )


# Registry verdicts are deterministic per (dtype, device); cache the translated
# constraints (matching ``tm_probe._PLAN_CONSTRAINTS_CACHE``) so per-layer
# probes do not rebuild executors and synchronize the device repeatedly.
_MXFP4_PLAN_CONSTRAINTS_CACHE: dict = {}


def _mxfp4_registry_constraints(probe_dtype: torch.dtype):
    """Return the grouped MXFP4 registry shape constraints, or a rejection
    string."""
    key = (probe_dtype, torch.cuda.current_device())
    if key in _MXFP4_PLAN_CONSTRAINTS_CACHE:
        return _MXFP4_PLAN_CONSTRAINTS_CACHE[key]

    from lmdeploy.turbomind.linear import get_linear
    from lmdeploy.turbomind.weight_format import MXFP4Format

    try:
        plan = get_linear().get_weight_plan(
            weight_format=MXFP4Format(),
            dtype=probe_dtype,
            grouped=True,
        )
    except NotImplementedError as e:
        logger.debug('TurboMind grouped probe rejected format '
                     f'mxfp4 dtype={probe_dtype}: {e}')
        constraints = f'no grouped GEMM family accepts mxfp4 dtype={probe_dtype}: {e}'
    else:
        constraints = plan.shape_constraints
    _MXFP4_PLAN_CONSTRAINTS_CACHE[key] = constraints
    return constraints


def turbomind_mxfp4_support_reason(in_features: int, out_features: int, dtype: torch.dtype | None = None) -> str | None:
    """Return why the TurboMind grouped MXFP4 route cannot serve this expert
    shape, or None when it can.

    The kernel registry is the ground truth. This probe only translates its verdict into a readable reason.
    """
    if not torch.cuda.is_available():
        return 'CUDA is unavailable'

    from lmdeploy import turbomind
    if not turbomind.is_available():
        return 'TurboMind native modules are not built'

    probe_dtype = torch.bfloat16 if dtype is None else dtype
    constraints = _mxfp4_registry_constraints(probe_dtype)
    if isinstance(constraints, str):
        return constraints

    (min_k, min_n), (align_k, align_n) = constraints
    for name, in_features_dim, out_features_dim in (('gate_up', in_features, out_features),
                                                    ('down', out_features, in_features)):
        if in_features_dim % align_k != 0:
            return f'{name}: K must be a multiple of {align_k}, but got {in_features_dim}'
        if out_features_dim % align_n != 0:
            return f'{name}: N must be a multiple of {align_n}, but got {out_features_dim}'
        if in_features_dim < min_k:
            return f'{name}: K must be at least {min_k}, but got {in_features_dim}'
        if out_features_dim < min_n:
            return f'{name}: N must be at least {min_n}, but got {out_features_dim}'
    return None


def tm_mxfp4_route(dtype: torch.dtype | None,
                   hidden_dim: int,
                   ffn_dim: int,
                   prefix: str = '') -> str | None:
    """Decide the grouped MXFP4 MoE route with the unified TM kernel semantics.

    ``LMDEPLOY_TM_KERNELS`` decides through the ``mxfp4`` class. ``off``
    raises: there is no fallback lane for mxfp4 MoE on SM80 — serving the
    checkpoint without the grouped kernel would require dequantizing it
    offline (the bf16 materialization does not fit typical memory budgets).
    ``auto`` probes and raises on an unsupported layer for the same reason;
    ``on`` raises on the probe reason. Returns None when the TurboMind
    grouped route serves this layer, else the reason string (only reachable
    in diagnostics; both off and a probe failure raise).
    """
    state = _envs.tm_kernel_state('mxfp4')
    label = prefix or 'mxfp4_moe'
    shapes = f'{hidden_dim}x{ffn_dim}'
    if state == 'off':
        raise ValueError(
            f'MXFP4 MoE GEMM backend is off ({label} [{shapes}]); the TurboMind grouped mxfp4 lane is the only '
            'serving path — dequantize the checkpoint offline instead, or unset LMDEPLOY_TM_KERNELS mxfp4=off.')
    reason = turbomind_mxfp4_support_reason(hidden_dim, ffn_dim, dtype)
    if reason is None:
        logger.info(f'MXFP4 MoE GEMM routing: {label} [{shapes}] -> turbomind (backend={state}).')
        return None
    from lmdeploy import turbomind

    cause = turbomind._import_error
    raise RuntimeError(
        f'TurboMind grouped MXFP4 MoE GEMM is unavailable or incompatible: {reason}. '
        'There is no fallback lane for mxfp4 MoE on this device — dequantize the checkpoint offline instead.'
    ) from cause


def _build_fused_moe_tm_mxfp4(spec: FusedMoETmMXFP4BuildSpec) -> FusedMoETmMXFP4Impl:
    """Build the grouped MXFP4 MoE implementation on the TurboMind channel.

    The module builder consults ``tm_mxfp4_route`` before choosing this
    implementation. Reaching the builder with a declined route means an env
    flip between the two build steps. Fail loudly instead of silently
    switching the weight layout.
    """
    if _envs.tm_kernel_state('mxfp4') == 'off':
        raise RuntimeError(
            'TurboMind grouped MXFP4 MoE spec built while the mxfp4 kernel state is off '
            '(LMDEPLOY_TM_KERNELS); the route decision and the operator build disagree.')
    return TurbomindMoeMXFP4Impl(
        top_k=spec.top_k,
        num_experts=spec.num_experts,
        hidden_dim=spec.hidden_dim,
        ffn_dim=spec.ffn_dim,
        group_size=spec.group_size,
        renormalize=spec.renormalize,
        output_dtype=spec.output_dtype,
        act_func=spec.act_func,
        ep=spec.ep,
    )
