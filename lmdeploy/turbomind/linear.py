# Copyright (c) OpenMMLab. All rights reserved.
"""Torch-facing TurboMind linear API.

Use ``Linear.get_weight_plan()`` followed by ``prepare_weight()`` or
``fuse_weight()`` to create a reusable ``Weight``, then obtain an ``ExecPlan``
with ``get_exec_plan()`` or ``tune()`` and execute with ``Linear`` or
``forward_moe()``. Execution uses the current Torch CUDA stream and allocates
outputs from the plan when destinations are omitted.
"""

from __future__ import annotations

import copy
import os
import weakref
from collections.abc import Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

import torch

from . import _tm

if TYPE_CHECKING:
    from .weight_format import WeightFormat

__all__ = ['ExecPlan', 'Linear', 'Weight', 'WeightPlan', 'get_linear']


_TORCH_TO_TM_NAME = {
    torch.uint8: 'TYPE_UINT8',
    torch.int32: 'TYPE_INT32',
    torch.float16: 'TYPE_FP16',
    torch.bfloat16: 'TYPE_BF16',
    torch.float32: 'TYPE_FP32',
    torch.float8_e4m3fn: 'TYPE_FP8_E4M3',
}


def _to_tm_dtype(dtype):
    """Convert a Torch dtype to its TurboMind data type."""
    return getattr(_tm.DataType, _TORCH_TO_TM_NAME[dtype])


def _to_torch_dtype(dtype):
    """Convert a TurboMind data type to its Torch dtype."""
    return next(torch_dtype for torch_dtype, name in _TORCH_TO_TM_NAME.items() if dtype == getattr(_tm.DataType, name))


def _from_dlpack(tensor, device: torch.device):
    """Import a tensor on the stream the native kernels will run on.

    The consuming stream is the current Torch stream of ``device``: execution
    activates the device context bound to that stream. Exporting with it keeps
    torch's stream-aware DLPack exchange capture-safe — a no-stream export
    assumes the legacy default stream as the consumer, which on torch builds
    inside the pytorch/pytorch#150217..#163242 window makes torch issue
    legacy-default-stream work during CUDA graph capture and invalidates the
    capture. CPU tensors take the legacy export (the protocol forbids a
    stream there and the native side never imports them into a graph).
    """
    if tensor.device.type == 'cuda':
        if tensor.device != device:
            raise ValueError(f'Expected CUDA tensor on {device}, but got {tensor.device}')
        stream = torch.cuda.current_stream(device)
        # Stream pointer 0 (legacy default stream) is what a no-stream export
        # already names as the consumer, and producers reject the literal 0.
        if stream.cuda_stream != 0:
            return _tm.from_dlpack(tensor, stream.cuda_stream)
    return _tm.from_dlpack(tensor)


def _apply_bridge(tensor: torch.Tensor, kind: str, bridge, output_dim: int) -> torch.Tensor:
    """Expand one weight component to the kernel's quantization blocking."""
    if kind not in ('scales', 'zeros'):
        return tensor
    replicate_k, replicate_n, scale_dtype, zero_dtype = bridge
    if replicate_k != 1 or replicate_n != 1:
        tensor = tensor.repeat_interleave(replicate_k, dim=-2).repeat_interleave(replicate_n, dim=-1)
        # Block replication rounds the last axis up to whole blocks; the columns
        # past the weight's width are never read and would desync a TP output
        # split, so clamp them off here (zeros go through the same branch).
        if tensor.shape[-1] > output_dim:
            tensor = tensor[..., :output_dim].contiguous()
    dtype = scale_dtype if kind == 'scales' else zero_dtype
    if dtype != _tm.DataType.TYPE_INVALID:
        tensor = tensor.to(_to_torch_dtype(dtype))
    return tensor


class WeightPlan:
    """Selected family and preparation contract for a source weight format."""

    __slots__ = ('_impl', '_weight_format', '_dtype', '_grouped', '_shape_constraints')

    @property
    def shape_constraints(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return minimum and alignment constraints for ``(K, N)``."""
        return self._shape_constraints


class ExecPlan:
    """Selected kernel and output allocation contract for one execution
    problem."""

    __slots__ = ('_impl',)

    @property
    def output(self) -> torch.Tensor:
        """Return a meta tensor describing the required output."""
        spec = self._impl
        return torch.empty_strided(
            spec.output_shape, spec.output_stride, dtype=_to_torch_dtype(spec.output_dtype), device='meta'
        )

    @property
    def output_scales(self) -> torch.Tensor | None:
        """Return a meta tensor describing output scales, if required."""
        spec = self._impl
        if spec.output_scales_dtype == _tm.DataType.TYPE_INVALID:
            return None
        return torch.empty_strided(
            spec.output_scales_shape,
            spec.output_scales_stride,
            dtype=_to_torch_dtype(spec.output_scales_dtype),
            device='meta',
        )


class Weight:
    """Prepared native weight handle owned by the caller."""

    __slots__ = ('_impl', '_experts')

    @property
    def is_graph_compatible(self) -> bool:
        """Return whether the prepared family supports CUDA graph capture."""
        return bool(self._impl.is_graph_compatible)

    def close(self) -> None:
        """Release the prepared weight and any retained expert weights."""
        experts = self._experts
        self._impl = None
        self._experts = None
        if experts is not None:
            for expert in experts:
                expert.close()


class Linear:
    """Plan, prepare, tune, and execute TurboMind linear operations from
    Torch."""

    __slots__ = ('device', '_impl', '_workspaces', '_context', '__weakref__')

    def __init__(self):
        """Create an executor for the current CUDA device."""
        self.device = torch.device('cuda', torch.cuda.current_device())
        self._impl = None
        self._workspaces = {}
        self._context = None
        with self._activate():
            self._impl = _tm.LlamaLinear()

    def __del__(self):
        """Release the native executor when its last reference is dropped."""
        try:
            self.close()
        except Exception:
            pass

    @contextmanager
    def _activate(self):
        """Activate the cached native context for the current Torch CUDA
        stream."""
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            context = self._context
            if context is None or context.stream_ptr != stream.cuda_stream:
                context = _tm.create_device_context(stream.cuda_stream)
                self._context = context
            with context:
                yield stream

    def close(self) -> None:
        """Release the native executor on its device."""
        with self._activate():
            self._impl = None
            # Workspace destruction is a plain cudaFree with no implicit
            # synchronization; ensure all work using them has completed first.
            torch.cuda.synchronize(self.device)
            self._workspaces.clear()
        self._context = None

    def _workspace(self, stream):
        """Default GEMM workspace for a stream, created on first use.

        One per stream, kept for the lifetime of this executor (PyTorch
        convention: like per-stream cuBLAS workspaces).
        """
        ws = self._workspaces.get(stream.cuda_stream)
        if ws is None:
            ws = _tm.GemmWorkspace(stream.cuda_stream)
            self._workspaces[stream.cuda_stream] = ws
        return ws

    def get_weight_plan(
        self,
        *,
        weight_format: WeightFormat,
        dtype: torch.dtype,
        input_dtype: torch.dtype | None = None,
        output_dtype: torch.dtype | None = None,
        grouped: bool = False,
        fusion_type: Literal['silu'] | None = None,
    ) -> WeightPlan:
        """Select a weight family and expose its source-shape constraints."""
        weight_format = copy.copy(weight_format)
        data_format = weight_format.make_data_format()
        query = _tm.WeightQuery()
        query.weight_format = data_format
        query.data_type = _to_tm_dtype(dtype)
        query.input_dtype = _to_tm_dtype(dtype if input_dtype is None else input_dtype)
        query.output_dtype = _to_tm_dtype(dtype if output_dtype is None else output_dtype)
        query.grouped = grouped

        impl = self._impl.get_weight_plan(query)
        if impl is None:
            raise NotImplementedError(
                f'no GEMM family accepts format={data_format}, dtype={dtype}, '
                f'input_dtype={input_dtype}, output_dtype={output_dtype}, grouped={grouped}'
            )

        minimum, alignment = impl.shape_constraints
        min_k, min_n = minimum

        if fusion_type == 'silu':
            minimum = (min_k, (min_n + 1) // 2)

        result = WeightPlan()
        result._impl = impl
        result._weight_format = weight_format
        result._dtype = dtype
        result._grouped = grouped
        result._shape_constraints = (minimum, alignment)
        return result

    def _normalize_params(self, weight_format, weight, scales, zeros, bridge, global_scale=None):
        """Normalize source weight components into TurboMind logical layouts
        and expand their quantization blocking to the kernel's.

        The format's ``finalize`` runs last, so callers pass raw
        checkpoint-layout tensors end to end (per-channel FP8 scales are
        expanded to the K-grouped layout and the NVFP4 per-tensor global
        scale becomes the epilogue reciprocal here). The TM builder path
        applies the same ``finalize`` on its side; the two entry points
        share one convention.
        """
        raw = {'weight': weight, 'scales': scales, 'zeros': zeros, 'global_scale': global_scale}
        raw = {kind: tensor for kind, tensor in raw.items() if tensor is not None}
        # Stage CPU-resident INT4/UINT4 packed tensors onto self.device before
        # bit-level nibble unpack/transpose/bridge so heavy u4 normalization runs
        # on GPU HBM instead of host threads (copy_from sends them there next
        # regardless). Scoped to TYPE_UINT4 so dense BF16/FP8/NVFP4/MXFP4 paths
        # (e.g. tight-VRAM H200 checkpoints) keep identical allocation behavior.
        # Callers execute inside _activate(), where `stream` IS
        # torch.cuda.current_stream(self.device), so PyTorch's caching allocator
        # strictly orders reuse after copy_from/prepare on that stream.
        stage_device = self.device
        if (weight_format.weight_dtype == _tm.DataType.TYPE_UINT4
                and isinstance(stage_device, torch.device) and stage_device.type == 'cuda'
                and any(isinstance(t, torch.Tensor) and t.device != stage_device for t in raw.values())):
            raw = {
                kind: tensor.to(stage_device) if isinstance(tensor, torch.Tensor) and tensor.device != stage_device else
                tensor
                for kind, tensor in raw.items()
            }
        normalized = {kind: weight_format.normalize(tensor, kind).contiguous() for kind, tensor in raw.items()}
        if weight_format.zeros_dtype != _tm.DataType.TYPE_INVALID and 'zeros' not in normalized:
            normalized['zeros'] = weight_format.synthesize_zeros(normalized['scales']).contiguous()
        if 'zeros' in normalized:
            normalized['zeros'] = normalized['zeros'].to(normalized['scales'].dtype).contiguous()
        normalized = weight_format.finalize(normalized)
        output_dim = int(normalized['weight'].shape[-1])
        return {kind: _apply_bridge(tensor, kind, bridge, output_dim) for kind, tensor in normalized.items()}

    def _copy_param(self, impl, name, src, *, logical_shape, logical_dtype, stream):
        """Allocate a native parameter and copy its source bytes on the active
        stream."""
        dst = impl.param(name).alloc(logical_shape, logical_dtype)
        dst.copy_from(src, stream.cuda_stream)

    def _prepare_one(self, normalized, *, weight_format, plan, dtype, stored_output_dim, stream):
        """Allocate and pack one normalized weight with a selected native
        plan."""
        source_weight = normalized['weight']
        input_dim = source_weight.shape[0]

        data_format = weight_format.make_data_format()
        config = _tm.LinearConfig()
        config.input_dim = input_dim
        config.output_dim = stored_output_dim
        config.data_type = _to_tm_dtype(dtype)
        config.format = data_format
        config.has_bias = False

        impl = _tm.LinearWeight(config)
        impl.set_plan(plan)
        packed = {kind: weight_format.pack(tensor, kind) for kind, tensor in normalized.items()}
        for kind, item in packed.items():
            tensor = item.tensor
            logical_shape = (list(tensor.shape) if item.alloc_shape is None else list(item.alloc_shape))
            logical_dtype = (_to_tm_dtype(tensor.dtype) if item.alloc_dtype is None else item.alloc_dtype)
            self._copy_param(
                impl, kind, tensor, logical_shape=logical_shape, logical_dtype=logical_dtype, stream=stream
            )

        impl.prepare()

        handle = Weight()
        handle._impl = impl
        handle._experts = None
        return handle

    def _prepare_grouped(self, normalized_experts, *, weight_format, plan, dtype, stored_output_dim, stream):
        """Prepare expert weights and link them into one grouped weight
        handle.

        Accepts any iterable of normalized parameter dicts and releases each
        expert's staging buffers right after ``impl.prepare()`` so peak
        transient VRAM stays ``O(1)`` in the expert count.
        """
        experts = []
        try:
            for params in normalized_experts:
                out_dim = params['weight'].shape[1] if stored_output_dim is None else stored_output_dim
                experts.append(
                    self._prepare_one(
                        params,
                        weight_format=weight_format,
                        plan=plan,
                        dtype=dtype,
                        stored_output_dim=out_dim,
                        stream=stream,
                    )
                )

            if not experts:
                raise IndexError('grouped weight preparation requires at least one expert')

            impl = _tm.LinkLinearExperts([expert._impl for expert in experts])
            handle = Weight()
            handle._impl = impl
            handle._experts = experts
            return handle
        except Exception:
            for expert in reversed(experts):
                expert.close()
            raise

    def prepare_weight(
        self,
        weight: torch.Tensor | Sequence[torch.Tensor],
        *,
        plan: WeightPlan,
        scales: torch.Tensor | Sequence[torch.Tensor] | None = None,
        zeros: torch.Tensor | Sequence[torch.Tensor] | None = None,
        global_scale: torch.Tensor | Sequence[torch.Tensor] | None = None,
    ) -> Weight:
        """Normalize and pack a dense weight or sequence of expert weights.

        Inputs are raw checkpoint-layout tensors; the format's ``finalize``
        runs inside (per-channel FP8 scales expand to the kernel's K-grouped
        layout, the NVFP4 per-tensor global scale becomes the epilogue
        reciprocal).
        """
        weight_format = plan._weight_format
        dtype = plan._dtype
        impl_plan = plan._impl

        if not plan._grouped:
            with self._activate() as stream:
                normalized = self._normalize_params(weight_format, weight, scales, zeros, impl_plan.bridge,
                                                    global_scale)
                return self._prepare_one(
                    normalized,
                    weight_format=weight_format,
                    plan=impl_plan,
                    dtype=dtype,
                    stored_output_dim=normalized['weight'].shape[1],
                    stream=stream,
                )

        weights = list(weight)
        count = len(weights)
        if count == 0:
            raise IndexError('grouped prepare_weight requires at least one expert')
        expert_scales = [None] * count if scales is None else list(scales)
        expert_zeros = [None] * count if zeros is None else list(zeros)
        expert_global_scales = ([None] * count if global_scale is None else list(global_scale))
        if (len(expert_scales) != count or len(expert_zeros) != count or len(expert_global_scales) != count):
            raise ValueError('grouped prepare_weight inputs must have matching lengths')

        with self._activate() as stream:
            first = self._normalize_params(weight_format, weights[0], expert_scales[0], expert_zeros[0],
                                           impl_plan.bridge, expert_global_scales[0])
            stored_output_dim = first['weight'].shape[1]

            def _iter_experts():
                yield first
                for idx in range(1, count):
                    yield self._normalize_params(weight_format, weights[idx], expert_scales[idx], expert_zeros[idx],
                                                 impl_plan.bridge, expert_global_scales[idx])

            return self._prepare_grouped(
                _iter_experts(),
                weight_format=weight_format,
                plan=impl_plan,
                dtype=dtype,
                stored_output_dim=stored_output_dim,
                stream=stream,
            )

    def _interleave_gate_up(self, gate, up, groups):
        """Interleave gate and up components in the selected family block
        layout."""
        gate_groups = gate.unflatten(-1, (groups, -1))
        up_groups = up.unflatten(-1, (groups, -1))
        return torch.stack((gate_groups, up_groups), dim=-2).flatten(-3, -1).contiguous()

    def fuse_weight(
        self,
        weight: tuple[torch.Tensor | Sequence[torch.Tensor], torch.Tensor | Sequence[torch.Tensor]],
        *,
        plan: WeightPlan,
        scales: tuple[torch.Tensor | Sequence[torch.Tensor], torch.Tensor | Sequence[torch.Tensor]] | None = None,
        zeros: tuple[torch.Tensor | Sequence[torch.Tensor], torch.Tensor | Sequence[torch.Tensor]] | None = None,
        global_scale: torch.Tensor | Sequence[torch.Tensor] | None = None,
    ) -> Weight:
        """Normalize, bridge, interleave, and pack gate/up weights for fused
        SiLU execution (raw checkpoint-layout inputs; see ``prepare_weight``).

        ``global_scale`` is rejected: the fused-SiLU lane has a single
        per-tensor scale slot, and one scalar cannot serve two
        differently-scaled projections -- load gate/up through the split
        path (``prepare_weight`` per projection) instead.
        """
        if global_scale is not None:
            raise ValueError(
                'fuse_weight cannot carry a per-tensor global scale: the fused-SiLU lane has one '
                'scale slot for two projections. Use the split path (prepare_weight per '
                'projection) for globally scaled formats.')
        weight_format = plan._weight_format
        dtype = plan._dtype
        impl_plan = plan._impl
        gate_weight, up_weight = weight

        if plan._grouped:
            gate_weights = list(gate_weight)
            up_weights = list(up_weight)
        else:
            gate_weights = [gate_weight]
            up_weights = [up_weight]

        count = len(gate_weights)
        if scales is None:
            gate_scales = [None] * count
            up_scales = [None] * count
        else:
            gate_scale_arg, up_scale_arg = scales
            gate_scales = list(gate_scale_arg) if plan._grouped else [gate_scale_arg]
            up_scales = list(up_scale_arg) if plan._grouped else [up_scale_arg]

        if zeros is None:
            gate_zeros = [None] * count
            up_zeros = [None] * count
        else:
            gate_zero_arg, up_zero_arg = zeros
            gate_zeros = list(gate_zero_arg) if plan._grouped else [gate_zero_arg]
            up_zeros = list(up_zero_arg) if plan._grouped else [up_zero_arg]

        if (len(up_weights) != count or len(gate_scales) != count or len(up_scales) != count
                or len(gate_zeros) != count or len(up_zeros) != count):
            raise ValueError('fuse_weight inputs must have matching lengths')
        if count == 0:
            raise IndexError('grouped fuse_weight requires at least one expert')

        with self._activate() as stream:
            # Validate the SiLU fusion contract on the first expert before
            # allocating any native LinearWeight handles.
            first_gate = self._normalize_params(weight_format, gate_weights[0], gate_scales[0], gate_zeros[0],
                                                impl_plan.bridge)
            first_up = self._normalize_params(weight_format, up_weights[0], up_scales[0], up_zeros[0], impl_plan.bridge)
            projection_n = first_gate['weight'].shape[1]
            activation = _tm.ActivationType.kSilu
            gate_up_block = impl_plan.gate_up(activation, projection_n)
            if not gate_up_block:
                raise NotImplementedError('selected family cannot represent SiLU fusion')
            groups = projection_n // gate_up_block
            stored_output_dim = projection_n * 2

            first_combined = {
                kind: self._interleave_gate_up(first_gate[kind], first_up[kind], groups)
                for kind in first_gate
            }
            del first_gate, first_up
            if not plan._grouped:
                return self._prepare_one(
                    first_combined,
                    weight_format=weight_format,
                    plan=impl_plan,
                    dtype=dtype,
                    stored_output_dim=stored_output_dim,
                    stream=stream,
                )

            def _iter_combined():
                yield first_combined
                for idx in range(1, count):
                    gate = self._normalize_params(weight_format, gate_weights[idx], gate_scales[idx], gate_zeros[idx],
                                                  impl_plan.bridge)
                    up = self._normalize_params(weight_format, up_weights[idx], up_scales[idx], up_zeros[idx],
                                                impl_plan.bridge)
                    yield {kind: self._interleave_gate_up(gate[kind], up[kind], groups) for kind in gate}

            return self._prepare_grouped(
                _iter_combined(),
                weight_format=weight_format,
                plan=impl_plan,
                dtype=dtype,
                stored_output_dim=stored_output_dim,
                stream=stream,
            )

    def get_exec_plan(
        self,
        x: torch.Tensor,
        weight: Weight,
        *,
        offsets: torch.Tensor | None = None,
        indices: torch.Tensor | None = None,
    ) -> ExecPlan:
        """Select an immutable execution plan for an input and prepared
        weight."""
        stream = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device):
            workspace = self._workspace(stream)
        impl = self._impl.get_exec_plan(
            workspace,
            weight._impl,
            _from_dlpack(x, self.device),
            None if indices is None else _from_dlpack(indices, self.device),
            None if offsets is None else _from_dlpack(offsets, self.device),
        )
        if impl is None:
            raise NotImplementedError('no GEMM kernel accepts the execution problem')
        exec_plan = ExecPlan()
        exec_plan._impl = impl
        return exec_plan

    def _allocate_output(
        self, spec, out: torch.Tensor | None, out_scales: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Allocate any omitted output tensors according to an execution
        plan."""
        if out is None:
            out = torch.empty_strided(
                spec.output_shape, spec.output_stride, dtype=_to_torch_dtype(spec.output_dtype), device=self.device
            )
        if out_scales is None and spec.output_scales_dtype != _tm.DataType.TYPE_INVALID:
            out_scales = torch.empty_strided(
                spec.output_scales_shape,
                spec.output_scales_stride,
                dtype=_to_torch_dtype(spec.output_scales_dtype),
                device=self.device,
            )
        return out, out_scales

    def __call__(
        self,
        x: torch.Tensor,
        weight: Weight,
        *,
        exec_plan: ExecPlan,
        out: torch.Tensor | None = None,
        input_scales: torch.Tensor | None = None,
        out_scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute a dense linear operation with an explicit execution plan."""
        with self._activate():
            out, out_scales = self._allocate_output(exec_plan._impl, out, out_scales)
            self._impl.forward_dense(
                self._workspace(torch.cuda.current_stream(self.device)),
                exec_plan._impl,
                _from_dlpack(x, self.device),
                weight._impl,
                _from_dlpack(out, self.device),
                None if input_scales is None else _from_dlpack(input_scales, self.device),
                None if out_scales is None else _from_dlpack(out_scales, self.device),
            )
        return out, out_scales

    def forward_moe(
        self,
        x: torch.Tensor,
        weight: Weight,
        *,
        exec_plan: ExecPlan,
        offsets: torch.Tensor,
        out: torch.Tensor | None = None,
        indices: torch.Tensor | None = None,
        input_scales: torch.Tensor | None = None,
        out_scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute a grouped linear operation with optional indexed input."""
        with self._activate():
            out, out_scales = self._allocate_output(exec_plan._impl, out, out_scales)
            self._impl.forward_moe(
                self._workspace(torch.cuda.current_stream(self.device)),
                exec_plan._impl,
                _from_dlpack(x, self.device),
                weight._impl,
                None if indices is None else _from_dlpack(indices, self.device),
                _from_dlpack(offsets, self.device),
                _from_dlpack(out, self.device),
                None if input_scales is None else _from_dlpack(input_scales, self.device),
                None if out_scales is None else _from_dlpack(out_scales, self.device),
            )
        return out, out_scales

    def tune(
        self,
        x: torch.Tensor,
        weight: Weight,
        *,
        offsets: torch.Tensor | None = None,
        indices: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        input_scales: torch.Tensor | None = None,
        out_scales: torch.Tensor | None = None,
    ) -> tuple[ExecPlan, torch.Tensor, torch.Tensor | None]:
        """Measure feasible kernels and return the selected execution plan and
        outputs."""
        input_impl = _from_dlpack(x, self.device)
        indices_impl = None if indices is None else _from_dlpack(indices, self.device)
        offsets_impl = None if offsets is None else _from_dlpack(offsets, self.device)
        input_scales_impl = None if input_scales is None else _from_dlpack(input_scales, self.device)
        with self._activate():
            output_spec = self._impl._get_output_spec(weight._impl, input_impl, indices_impl)
            out, out_scales = self._allocate_output(output_spec, out, out_scales)
            impl = self._impl.tune(
                self._workspace(torch.cuda.current_stream(self.device)),
                input_impl,
                weight._impl,
                indices_impl,
                offsets_impl,
                _from_dlpack(out, self.device),
                input_scales_impl,
                None if out_scales is None else _from_dlpack(out_scales, self.device),
            )
        if impl is None:
            raise NotImplementedError('no GEMM kernel accepts the execution problem')
        exec_plan = ExecPlan()
        exec_plan._impl = impl
        return exec_plan, out, out_scales

    def set_measure(self, measure: bool) -> None:
        """Select measurement (``True``) or cache-reuse (``False``) dispatch."""
        self._impl.set_measure(bool(measure))

    def get_tuning_seq(self) -> list[int]:
        """Return the configured tuning batch-size sequence."""
        return [int(v) for v in self._impl.get_tuning_seq()]

    def import_records(self, path: str | os.PathLike[str]) -> int:
        """Import cached kernel-selection records from a file."""
        return int(self._impl.import_records(os.fspath(path)))

    def export_records(self, path: str | os.PathLike[str]) -> int:
        """Export cached kernel-selection records to a file."""
        return int(self._impl.export_records(os.fspath(path)))


_linears: weakref.WeakValueDictionary[int, Linear] = weakref.WeakValueDictionary()


def get_linear() -> Linear:
    """Return the functional Linear module for the current CUDA device."""
    device = torch.cuda.current_device()
    linear = _linears.get(device)
    if linear is None:
        linear = Linear()
        _linears[device] = linear
    return linear
