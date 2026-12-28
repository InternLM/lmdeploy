# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend (NPU) piecewise prefill graph runtime.

Device-generic port of ``lmdeploy/pytorch/backends/cuda/graph_runner/piecewise.py``
(``PiecewiseGraphPlan`` / ``_CaptureBuilder`` / bridge pool) onto the NPU graph
API. The CUDA-specific ``trace_piecewise_cuda_graph`` entry is intentionally
NOT imported anywhere; the ascend runtime mirrors its behaviour with
``trace_piecewise_npu_graph``.

NPU-specific facts this port relies on (Phase-0 gate evidence,
``runs/piecewise_prefill_design/PHASE0_GATE_RESULT.md``):

- Default-stream capture is rejected by torch_npu; capture must run on a
  dedicated side stream, with ``torch.npu.synchronize()`` before every
  capture (24+20+5 fresh processes, 0 dumps).
- ``torch.npu.NPUGraph`` capture is driven through the
  ``torch.npu.graph(g, auto_dispatch_capture=True, pool=..., stream=...)``
  context manager (capture_begin/capture_end are exposed through it).
- Weak NPU views must use the torch_npu storage/tensor reconstruction APIs
  (``torch_npu._C._construct_storage_from_data_pointer`` +
  ``_construct_NPU_Tensor_From_Storage_And_Metadata``), not generic
  ``torch._C._construct_storage_from_data_pointer`` + ``Tensor.set_``: the
  generic storage is not an ``NPUStorageImpl`` and the NPU ``set_`` kernel
  reads past it (intermittent segfaults during plan build / engine warmup).
- Replay host cost is ~14-25 us per segment (gate: >0.5 ms per forward fails
  the Phase-1 kill line).
"""
from __future__ import annotations

import os

from lmdeploy.pytorch import envs as _envs
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Any, Protocol, TypeVar, overload

import torch
from torch.profiler import record_function

# Eager boundary declaration and output binding.


class UnsupportedBoundaryError(RuntimeError):
    """Raised when an eager boundary cannot feed a later graph safely."""


class PiecewiseGraphGuardError(RuntimeError):
    """Raised before replay when a request does not satisfy plan guards."""


def _make_weak_npu_view(tensor: torch.Tensor) -> torch.Tensor:
    """Keep tensor metadata without owning graph-pool storage.

    NPU equivalent of the CUDA weak view (Phase-0 g2 probe: round-trip view
    equality True on Ascend). A captured graph keeps its private pool alive;
    this view lets later eager replay use the captured address without
    preventing that pool from reusing the allocation after the eager call's
    position in the recorded order.
    """
    if tensor.device.type != 'npu' or tensor.numel() == 0:
        return tensor

    import torch_npu

    storage = tensor.untyped_storage()
    data_ptr = storage.data_ptr()
    nbytes = storage.nbytes()
    # torch_npu's own graph tree uses the NPU-specific constructors so the
    # storage carries a real NPUStorageImpl/NPUStorageDesc (the generic
    # torch._C storage + NPU Tensor.set_ path reads invalid desc memory).
    weak_storage = torch_npu._C._construct_storage_from_data_pointer(
        data_ptr,
        tensor.device,
        nbytes,
    )
    metadata = dict(
        data_ptr=data_ptr,
        nbytes=nbytes,
        size=tuple(tensor.shape),
        stride=tuple(tensor.stride()),
        dtype=tensor.dtype,
        device=tensor.device,
        storage_offset=tensor.storage_offset(),
        npu_format=torch_npu.get_npu_format(tensor),
        layout=tensor.layout,
        requires_grad=tensor.requires_grad,
    )
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, weak_storage)


# Historic name kept for the device-generic callers ported from CUDA.
weak_npu_view = _make_weak_npu_view


class BoundaryAdapter(Protocol):
    """Stabilize one eager result for a following graph piece."""

    def allocate(
        self,
        output: Any,
        boundary_input_storages: frozenset[int],
        bridge_pool: AscendReusableBridgePool | None = None,
    ) -> Any:
        ...

    def copy(self, destination: Any, source: Any) -> None:
        ...


class FixedOutputAdapter:
    """Require an eager result with a fixed tensor-pytree contract."""

    def allocate(
        self,
        output: Any,
        boundary_input_storages: frozenset[int],
        _bridge_pool: AscendReusableBridgePool | None = None,
    ) -> Any:
        return _allocate_bridge(output, boundary_input_storages)

    def copy(self, destination: Any, source: Any) -> None:
        _copy_tree(destination, source)


@dataclass(frozen=True)
class PiecewiseGraphExecution:
    """Logical token extent for one bucket-shaped construction or replay."""

    raw_tokens: int
    token_bucket: int


_ACTIVE_EXECUTION: ContextVar[PiecewiseGraphExecution | None] = ContextVar(
    'piecewise_npu_graph_execution', default=None)


@contextmanager
def piecewise_graph_execution(raw_tokens: int, token_bucket: int):
    """Bind logical token metadata for eager boundaries and their adapters."""
    execution = PiecewiseGraphExecution(raw_tokens=raw_tokens, token_bucket=token_bucket)
    token = _ACTIVE_EXECUTION.set(execution)
    try:
        yield execution
    finally:
        _ACTIVE_EXECUTION.reset(token)


def get_piecewise_graph_execution() -> PiecewiseGraphExecution | None:
    """Return the active bucket execution, if piecewise execution owns it."""
    return _ACTIVE_EXECUTION.get()


class PaddedTensorOutputAdapter:
    """Bind a raw-token eager tensor into bucket-shaped stable storage."""

    def __init__(self, token_axis: int = 0) -> None:
        self.token_axis = token_axis

    def allocate(
        self,
        output: Any,
        boundary_input_storages: frozenset[int],
        bridge_pool: AscendReusableBridgePool | None = None,
    ) -> torch.Tensor:
        execution = _ACTIVE_EXECUTION.get()
        if execution is None:
            raise UnsupportedBoundaryError('padded output allocation requires an active piecewise execution')
        if not isinstance(output, torch.Tensor):
            raise UnsupportedBoundaryError('padded output adapter requires one tensor output')
        if output.layout is not torch.strided:
            raise UnsupportedBoundaryError(f'only strided tensor outputs are supported, got {output.layout}')
        aliases_boundary_input = output.untyped_storage().data_ptr() in boundary_input_storages
        if aliases_boundary_input or output._is_view() or output._base is not None or output.storage_offset() != 0:
            raise UnsupportedBoundaryError('view or aliased tensor outputs are not supported by the padded adapter')
        if output.ndim == 0 or not -output.ndim <= self.token_axis < output.ndim:
            raise UnsupportedBoundaryError('padded output adapter has an invalid token axis')
        token_axis = self.token_axis % output.ndim
        if output.size(token_axis) != execution.raw_tokens:
            raise UnsupportedBoundaryError('eager output does not match the active raw-token extent')
        if not output.is_contiguous():
            raise UnsupportedBoundaryError('padded output adapter requires a contiguous eager output')

        shape = list(output.shape)
        shape[token_axis] = execution.token_bucket
        if bridge_pool is None:
            return output.new_empty(tuple(shape))
        return bridge_pool.allocate_padded_tensor(output, shape, token_axis)

    def copy(self, destination: Any, source: Any) -> None:
        execution = _ACTIVE_EXECUTION.get()
        token_axis = self.token_axis % destination.ndim
        destination.narrow(token_axis, 0, execution.raw_tokens).copy_(source)
        if execution.raw_tokens < execution.token_bucket:
            destination.narrow(token_axis, execution.raw_tokens,
                               execution.token_bucket - execution.raw_tokens).zero_()


class ViewTolerantPaddedAdapter:
    """Bind a raw-token eager result into bucket-shaped stable storage.

    Like :class:`PaddedTensorOutputAdapter`, but accepts view or aliased eager
    outputs (e.g. an MLA head slice or a kernel-returned view) by copying
    their data into a fresh bucket-shaped bridge.
    """

    def __init__(self, token_axis: int = 0) -> None:
        self.token_axis = token_axis

    def allocate(
        self,
        output: Any,
        boundary_input_storages: frozenset[int],
        bridge_pool: AscendReusableBridgePool | None = None,
    ) -> torch.Tensor:
        execution = _ACTIVE_EXECUTION.get()
        if execution is None:
            raise UnsupportedBoundaryError('padded output allocation requires an active piecewise execution')
        if not isinstance(output, torch.Tensor):
            raise UnsupportedBoundaryError('padded output adapter requires one tensor output')
        if output.layout is not torch.strided:
            raise UnsupportedBoundaryError(f'only strided tensor outputs are supported, got {output.layout}')
        if output.ndim == 0 or not -output.ndim <= self.token_axis < output.ndim:
            raise UnsupportedBoundaryError('padded output adapter has an invalid token axis')
        token_axis = self.token_axis % output.ndim
        if output.size(token_axis) != execution.raw_tokens:
            raise UnsupportedBoundaryError('eager output does not match the active raw-token extent')

        shape = list(output.shape)
        shape[token_axis] = execution.token_bucket
        if bridge_pool is None:
            return output.new_empty(tuple(shape))
        return bridge_pool.allocate_padded_tensor(output, shape, token_axis)

    def copy(self, destination: Any, source: Any) -> None:
        execution = _ACTIVE_EXECUTION.get()
        token_axis = self.token_axis % destination.ndim
        destination.narrow(token_axis, 0, execution.raw_tokens).copy_(source)
        if execution.raw_tokens < execution.token_bucket:
            destination.narrow(token_axis, execution.raw_tokens,
                               execution.token_bucket - execution.raw_tokens).zero_()


@dataclass(frozen=True)
class BoundaryDeclaration:
    """Immutable metadata attached to one eager boundary."""

    func: Callable[..., Any]
    adapter_factory: Callable[[], BoundaryAdapter] | None
    reuse_bridge_after_next_step: bool


class _Builder(Protocol):
    """Minimum interface used by an eager boundary wrapper."""

    inside_eager_boundary: bool

    def call_eager(self, declaration: BoundaryDeclaration, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        ...


_ACTIVE_BUILDER: ContextVar[_Builder | None] = ContextVar('piecewise_npu_graph_builder', default=None)
_CallableT = TypeVar('_CallableT', bound=Callable[..., Any])


@overload
def eager_boundary(func: _CallableT) -> _CallableT:
    ...


@overload
def eager_boundary(
    func: None = None,
    *,
    adapter_factory: Callable[[], BoundaryAdapter] | None = None,
    reuse_bridge_after_next_step: bool = False,
    eager_only_output: bool = False,
) -> Callable[[_CallableT], _CallableT]:
    ...


def eager_boundary(
    func: _CallableT | None = None,
    *,
    adapter_factory: Callable[[], BoundaryAdapter] | None = None,
    reuse_bridge_after_next_step: bool = False,
    eager_only_output: bool = False,
) -> _CallableT | Callable[[_CallableT], _CallableT]:
    """Declare a function that must execute eagerly between graph pieces.

    The wrapper is transparent unless a piecewise plan builder is active.
    Nested declarations belong to the outermost eager boundary.
    ``eager_only_output`` keeps a dynamic Python result for later eager steps;
    that result must never be consumed by a captured graph piece.
    """

    if func is None:
        return lambda decorated: eager_boundary(
            decorated,
            adapter_factory=adapter_factory,
            reuse_bridge_after_next_step=reuse_bridge_after_next_step,
            eager_only_output=eager_only_output,
        )

    if eager_only_output and (adapter_factory is not None or reuse_bridge_after_next_step):
        raise ValueError('an eager-only output cannot also use a graph bridge')

    declaration = BoundaryDeclaration(
        func=func,
        adapter_factory=None if eager_only_output else adapter_factory or FixedOutputAdapter,
        reuse_bridge_after_next_step=reuse_bridge_after_next_step,
    )

    @wraps(func)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        builder = _ACTIVE_BUILDER.get()
        if builder is None or builder.inside_eager_boundary:
            return func(*args, **kwargs)
        return builder.call_eager(declaration, args, kwargs)

    return wrapped  # type: ignore[return-value]


@dataclass(frozen=True)
class _FrameValueRef:
    """Reference one live input from the current request frame."""

    name: str


@dataclass
class _EagerValueSlot:
    """Hold a Python value produced and consumed only by eager steps."""

    capture_value: Any
    current: Any

    def bind(self, output: Any) -> None:
        self.current = output


_EAGER_CONSTANT_TYPES = (type(None), bool, int, float, str, bytes, torch.dtype, torch.device)


def _resolve_eager_argument(value: Any, frame_inputs: Mapping[str, Any]) -> Any:
    if isinstance(value, _FrameValueRef):
        return frame_inputs[value.name]
    if isinstance(value, _EagerValueSlot):
        return value.current
    return value


@dataclass(frozen=True)
class _BridgeOutput:
    """Copy an eager tensor result into stable graph-visible storage."""

    bridge: Any
    adapter: BoundaryAdapter

    def bind(self, output: Any) -> None:
        self.adapter.copy(self.bridge, output)


_EagerOutputBinding = _BridgeOutput | _EagerValueSlot


def _tensor_storage_pointers(value: Any) -> tuple[int, ...]:
    if isinstance(value, torch.Tensor):
        return (value.untyped_storage().data_ptr(), )
    if isinstance(value, (tuple, list)):
        pointers: list[int] = []
        for item in value:
            pointers.extend(_tensor_storage_pointers(item))
        return tuple(pointers)
    if isinstance(value, dict):
        pointers = []
        for item in value.values():
            pointers.extend(_tensor_storage_pointers(item))
        return tuple(pointers)
    return ()


@dataclass
class _ReusableTensorSlot:
    tensor: torch.Tensor
    available: bool = True


class AscendReusableBridgePool:
    """Own stable tensor storage shared by mutually exclusive plans.

    Releasing a bridge only makes its address eligible for a later boundary;
    the storage remains alive for every NPUGraph that captured that address.
    """

    def __init__(self) -> None:
        self._tensor_slots: list[_ReusableTensorSlot] = []

    def begin_plan(self) -> None:
        """Make all slots available while constructing another serial plan."""
        for slot in self._tensor_slots:
            slot.available = True

    def allocate_padded_tensor(self, output: torch.Tensor, shape: Sequence[int], token_axis: int = 0) -> torch.Tensor:
        """Return a contiguous slot, allowing a larger token axis to back
        it."""
        shape = tuple(shape)
        token_axis %= len(shape)
        candidates = [
            slot for slot in self._tensor_slots
            if slot.available and slot.tensor.dtype == output.dtype and slot.tensor.device == output.device
            and slot.tensor.ndim == len(shape)
            and all(slot.tensor.size(axis) == size for axis, size in enumerate(shape) if axis != token_axis)
            and slot.tensor.size(token_axis) >= shape[token_axis]
        ]
        if candidates:
            slot = min(candidates, key=lambda item: item.tensor.size(token_axis))
            slot.available = False
            return slot.tensor.narrow(token_axis, 0, shape[token_axis])

        tensor = output.new_empty(shape)
        self._tensor_slots.append(_ReusableTensorSlot(tensor=tensor, available=False))
        return tensor

    def release(self, bridge: Any) -> None:
        """Logically release pool-owned tensors contained in a bridge tree."""
        pointers = frozenset(_tensor_storage_pointers(bridge))
        for slot in self._tensor_slots:
            if slot.tensor.untyped_storage().data_ptr() in pointers:
                slot.available = True

    def reset(self) -> None:
        self._tensor_slots.clear()

    @property
    def allocated_bytes(self) -> int:
        """Return physical bridge capacity retained by this pool."""
        return sum(slot.tensor.numel() * slot.tensor.element_size() for slot in self._tensor_slots)


# CUDA-port alias (device-generic callers import ReusableBridgePool).
ReusableBridgePool = AscendReusableBridgePool


def _allocate_bridge(value: Any, boundary_input_storages: frozenset[int]) -> Any:
    if isinstance(value, torch.Tensor):
        if value.layout is not torch.strided:
            raise UnsupportedBoundaryError(f'only strided tensor outputs are supported, got {value.layout}')
        aliases_boundary_input = value.untyped_storage().data_ptr() in boundary_input_storages
        if aliases_boundary_input or value._is_view() or value._base is not None or value.storage_offset() != 0:
            raise UnsupportedBoundaryError('view or aliased tensor outputs require an operator-owned adapter')
        return torch.empty_strided(value.size(), value.stride(), dtype=value.dtype, device=value.device)
    if isinstance(value, tuple) and not hasattr(value, '_fields'):
        return tuple(_allocate_bridge(item, boundary_input_storages) for item in value)
    if isinstance(value, list):
        return [_allocate_bridge(item, boundary_input_storages) for item in value]
    if isinstance(value, dict):
        return {key: _allocate_bridge(item, boundary_input_storages) for key, item in value.items()}
    raise UnsupportedBoundaryError(f'eager output type {type(value).__name__} is not a supported tensor pytree')


def _copy_tree(destination: Any, source: Any) -> None:
    if isinstance(destination, torch.Tensor):
        if not isinstance(source, torch.Tensor):
            raise UnsupportedBoundaryError('eager output structure changed at replay')
        if (destination.shape != source.shape or destination.stride() != source.stride()
                or destination.dtype != source.dtype or destination.device != source.device):
            raise UnsupportedBoundaryError('eager output shape, stride, dtype, or device changed at replay')
        destination.copy_(source)
        return
    if isinstance(destination, tuple):
        if not isinstance(source, tuple) or len(destination) != len(source):
            raise UnsupportedBoundaryError('eager output tuple changed at replay')
        for destination_item, source_item in zip(destination, source):
            _copy_tree(destination_item, source_item)
        return
    if isinstance(destination, list):
        if not isinstance(source, list) or len(destination) != len(source):
            raise UnsupportedBoundaryError('eager output list changed at replay')
        for destination_item, source_item in zip(destination, source):
            _copy_tree(destination_item, source_item)
        return
    if isinstance(destination, dict):
        if not isinstance(source, dict) or destination.keys() != source.keys():
            raise UnsupportedBoundaryError('eager output mapping changed at replay')
        for key in destination:
            _copy_tree(destination[key], source[key])
        return
    raise AssertionError(f'unexpected bridge type: {type(destination).__name__}')


# Ascend graph API (device-generic seam used by the builder).


class AscendGraphAPI:
    """Thin seam over the torch_npu graph API.

    Every device-specific call the piecewise builder makes goes through this
    class, so a future backend swap edits one class. Capture goes through the
    ``torch.npu.graph`` context manager (the only capture entry proven on this
    CANN version); ``capture_begin`` returns the entered context token and
    ``capture_end`` closes it.
    """

    @staticmethod
    def new_graph() -> torch.npu.NPUGraph:
        return torch.npu.NPUGraph()

    @staticmethod
    def capture_begin(graph: torch.npu.NPUGraph,
                      *,
                      pool: tuple[int, int] | None = None,
                      stream: torch.npu.Stream | None = None) -> Any:
        """Enter graph capture; return the token to pass to capture_end."""
        ctx = torch.npu.graph(graph, auto_dispatch_capture=True, pool=pool, stream=stream)
        ctx.__enter__()
        return ctx

    @staticmethod
    def capture_end(token: Any) -> None:
        token.__exit__(None, None, None)

    @staticmethod
    def replay(graph: torch.npu.NPUGraph) -> None:
        graph.replay()

    @staticmethod
    def current_stream(device: torch.device | int | None = None) -> torch.npu.Stream:
        return torch.npu.current_stream(device)

    @staticmethod
    def new_stream(device: torch.device | int | None = None) -> torch.npu.Stream:
        return torch.npu.Stream(device=device)

    @staticmethod
    def synchronize() -> None:
        torch.npu.synchronize()

    @staticmethod
    def graph_pool_handle() -> tuple[int, int]:
        return torch.npu.graph_pool_handle()


@dataclass(frozen=True)
class GraphStep:
    """One captured graph executable in an ordered piecewise plan."""

    index: int
    graph: torch.npu.NPUGraph

    @property
    def label(self) -> str:
        return f'graph:{self.index}'

    def run(self, _frame_inputs: Mapping[str, Any] | None = None) -> None:
        with record_function(f'piecewise::{self.label}'):
            AscendGraphAPI.replay(self.graph)


@dataclass(frozen=True)
class EagerStep:
    """One eager boundary and its plan-owned result binding."""

    declaration: BoundaryDeclaration
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    output: _EagerOutputBinding

    @property
    def label(self) -> str:
        return f'eager:{self.declaration.func.__qualname__}'

    def run(self, frame_inputs: Mapping[str, Any] | None = None) -> None:
        frame_inputs = {} if frame_inputs is None else frame_inputs
        with record_function(f'piecewise::{self.label}'):
            args = tuple(_resolve_eager_argument(value, frame_inputs) for value in self.args)
            kwargs = {name: _resolve_eager_argument(value, frame_inputs) for name, value in self.kwargs.items()}
            self.output.bind(self.declaration.func(*args, **kwargs))


PlanStep = GraphStep | EagerStep


# Captured plan construction and replay.


class PiecewiseGraphPlan:
    """Own fixed inputs, captured pieces, eager calls, and replay ordering."""

    def __init__(
        self,
        *,
        static_inputs: Sequence[torch.Tensor],
        output: Any,
        steps: Iterable[PlanStep],
        stream: torch.npu.Stream,
    ) -> None:
        self._static_inputs = tuple(static_inputs)
        self.output = output
        self.steps = tuple(steps)
        self._stream = stream
        self._device = next(value.device for value in self._static_inputs if value.device.type == 'npu')

    def replay(self, *inputs: torch.Tensor) -> Any:
        """Fill static inputs and replay graph/eager steps in original
        order."""
        if len(inputs) != len(self._static_inputs):
            raise PiecewiseGraphGuardError(f'expected {len(self._static_inputs)} inputs, got {len(inputs)}')
        for static, current in zip(self._static_inputs, inputs):
            if (static.shape != current.shape or static.stride() != current.stride() or static.dtype != current.dtype
                    or static.device != current.device):
                raise PiecewiseGraphGuardError('input shape, stride, dtype, or device differs from the trace')

        def bind(static_inputs: tuple[torch.Tensor, ...]) -> None:
            for static, current in zip(static_inputs, inputs):
                static.copy_(current)

        return self.replay_with_input_binder(bind)

    def replay_with_input_binder(
        self,
        bind: Callable[[tuple[torch.Tensor, ...]], None],
        frame_inputs: Mapping[str, Any] | None = None,
    ) -> Any:
        """Fill plan-owned inputs on the replay stream, then execute the
        plan."""
        frame_inputs = {} if frame_inputs is None else frame_inputs
        caller_stream = AscendGraphAPI.current_stream(self._device)
        if self._stream is not caller_stream:
            self._stream.wait_stream(caller_stream)
        with torch.npu.stream(self._stream), torch.inference_mode():
            bind(self._static_inputs)
            for step in self.steps:
                step.run(frame_inputs)
        if self._stream is not caller_stream:
            caller_stream.wait_stream(self._stream)
        return self.output

    def reset(self) -> None:
        """Release capture-time NPUGraph handles owned by this plan."""
        for step in self.steps:
            graph = getattr(step, 'graph', None)
            if graph is not None and hasattr(graph, 'reset'):
                graph.reset()


class _CaptureBuilder:
    """Ephemeral direct-execution tracer for one piecewise plan."""

    def __init__(
        self,
        *,
        graph_pool: tuple[int, int],
        stream: torch.npu.Stream,
        bridge_pool: AscendReusableBridgePool,
        frame_inputs: Mapping[str, Any],
    ) -> None:
        self._graph_pool = graph_pool
        self._stream = stream
        self._bridge_pool = bridge_pool
        self._capture_frame = tuple(frame_inputs.items())
        self._steps: list[PlanStep] = []
        self._eager_values: dict[int, _EagerValueSlot] = {}
        self.inside_eager_boundary = False
        self._active_capture: Any | None = None
        self._active_graph: torch.npu.NPUGraph | None = None
        self._previous_reusable_bridge: Any | None = None

    def build(self, func: Callable[..., Any], static_inputs: Sequence[torch.Tensor]) -> PiecewiseGraphPlan:
        self._bridge_pool.begin_plan()
        token = _ACTIVE_BUILDER.set(self)
        try:
            self._begin_piece()
            output = func(*static_inputs)
            self._finish_piece_and_replay()
            # Published steps keep the slots, but never construction metadata.
            for slot in self._eager_values.values():
                slot.capture_value = None
                slot.current = None
        except BaseException:
            self._discard_active_capture()
            self._steps.clear()
            raise
        finally:
            _ACTIVE_BUILDER.reset(token)

        return PiecewiseGraphPlan(
            static_inputs=static_inputs,
            output=output,
            steps=self._steps,
            stream=self._stream,
        )

    def call_eager(self, declaration: BoundaryDeclaration, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        self._finish_piece_and_replay()

        self.inside_eager_boundary = True
        try:
            with record_function(f'piecewise::trace_eager:{declaration.func.__qualname__}'):
                output = declaration.func(*args, **kwargs)
        finally:
            self.inside_eager_boundary = False

        if self._previous_reusable_bridge is not None:
            self._bridge_pool.release(self._previous_reusable_bridge)
            self._previous_reusable_bridge = None

        replay_args = tuple(self._bind_eager_argument(value) for value in args)
        replay_kwargs = {name: self._bind_eager_argument(value) for name, value in kwargs.items()}
        result, output_binding = self._bind_eager_output(declaration, output, args, kwargs)
        self._steps.append(EagerStep(declaration, replay_args, replay_kwargs, output_binding))
        if declaration.reuse_bridge_after_next_step:
            self._previous_reusable_bridge = result
        self._begin_piece()
        return result

    def _bind_eager_output(
        self,
        declaration: BoundaryDeclaration,
        output: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[Any, _EagerOutputBinding]:
        """Bind an eager-only value or a graph-visible tensor bridge."""
        adapter_factory = declaration.adapter_factory
        if adapter_factory is None:
            output_binding = _EagerValueSlot(capture_value=output, current=output)
            self._eager_values[id(output)] = output_binding
            return output, output_binding

        input_storages = frozenset(_tensor_storage_pointers(args) + _tensor_storage_pointers(kwargs))
        adapter = adapter_factory()
        pool = self._bridge_pool if declaration.reuse_bridge_after_next_step else None
        bridge = adapter.allocate(output, input_storages, pool)
        adapter.copy(bridge, output)
        return bridge, _BridgeOutput(bridge, adapter)

    def _bind_eager_argument(self, value: Any) -> Any:
        slot = self._eager_values.get(id(value))
        if slot is not None and slot.capture_value is value:
            return slot
        if not isinstance(value, _EAGER_CONSTANT_TYPES):
            for name, captured in self._capture_frame:
                if captured is value:
                    return _FrameValueRef(name)
        if isinstance(value, torch.Tensor):
            return _make_weak_npu_view(value)
        return value

    def _begin_piece(self) -> None:
        """Start one graph piece on the dedicated side stream.

        torch_npu rejects default-stream capture and is intolerant of
        in-flight work at capture entry, so every piece begins from a device
        synchronize (Phase-0 precedent: 0 dumps across 49 fresh processes).
        """
        if self._active_graph is not None:
            raise RuntimeError('a graph piece is already being captured')
        AscendGraphAPI.synchronize()
        graph = AscendGraphAPI.new_graph()
        self._active_capture = AscendGraphAPI.capture_begin(graph, pool=self._graph_pool, stream=self._stream)
        self._active_graph = graph

    def _finish_piece_and_replay(self) -> None:
        graph = self._active_graph
        if graph is None:
            raise RuntimeError('no graph piece is being captured')
        AscendGraphAPI.capture_end(self._active_capture)
        self._active_capture = None
        self._active_graph = None
        index = sum(isinstance(step, GraphStep) for step in self._steps)
        self._steps.append(GraphStep(index, graph))
        AscendGraphAPI.replay(graph)

    def _discard_active_capture(self) -> None:
        """End a failed capture best-effort and preserve its original error."""
        if self._active_capture is None:
            return
        try:
            AscendGraphAPI.capture_end(self._active_capture)
        except Exception:
            pass
        self._active_capture = None
        self._active_graph = None


def trace_piecewise_npu_graph(
    func: Callable[..., Any],
    example_inputs: Sequence[torch.Tensor],
    *,
    warmup_iterations: int = 3,
    warmup_func: Callable[..., Any] | None = None,
    bridge_pool: AscendReusableBridgePool | None = None,
    frame_inputs: Mapping[str, Any] | None = None,
    stream: torch.npu.Stream | None = None,
) -> PiecewiseGraphPlan:
    """Warm up and directly trace a fixed-shape callable into a plan.

    NPU port of the CUDA ``trace_piecewise_cuda_graph``: warmup runs on the
    dedicated side stream, the device is synchronized once before capture, and
    construction happens on the same stream (proven by the Phase-0 g2/g3
    prototypes).
    """
    if not example_inputs:
        raise ValueError('at least one tensor input is required')
    npu_inputs = [value for value in example_inputs if value.device.type == 'npu']
    if not npu_inputs:
        raise ValueError('piecewise NPU graph tracing requires an NPU input')
    device = npu_inputs[0].device
    if any(value.device != device for value in npu_inputs):
        raise ValueError('all NPU inputs must be on the same device')
    if warmup_iterations < 0:
        raise ValueError('warmup_iterations must be non-negative')

    static_inputs = tuple(
        torch.empty_strided(value.size(), value.stride(), dtype=value.dtype, device=value.device)
        for value in example_inputs)
    capture_stream = AscendGraphAPI.new_stream(device) if stream is None else stream
    if capture_stream.device != device:
        raise ValueError('the piecewise stream must use the same device as the NPU inputs')
    caller_stream = AscendGraphAPI.current_stream(device)
    capture_stream.wait_stream(caller_stream)

    with torch.npu.stream(capture_stream), torch.inference_mode():
        for static, example in zip(static_inputs, example_inputs):
            static.copy_(example)
        run_warmup = func if warmup_func is None else warmup_func
        for _ in range(warmup_iterations):
            run_warmup(*static_inputs)
        # Warmup may mutate explicit state inputs. Restore the supplied
        # baseline so construction performs exactly one logical forward from
        # that state.
        for static, example in zip(static_inputs, example_inputs):
            static.copy_(example)
    capture_stream.synchronize()

    graph_pool = AscendGraphAPI.graph_pool_handle()
    bridge_pool = AscendReusableBridgePool() if bridge_pool is None else bridge_pool
    frame_inputs = {} if frame_inputs is None else frame_inputs
    with torch.npu.stream(capture_stream), torch.inference_mode():
        plan = _CaptureBuilder(graph_pool=graph_pool, stream=capture_stream,
                               bridge_pool=bridge_pool, frame_inputs=frame_inputs).build(func, static_inputs)
    capture_stream.synchronize()
    caller_stream.wait_stream(capture_stream)
    return plan


# Runner-local plan lifecycle.


@dataclass(frozen=True)
class PiecewiseGraphBuild:
    """A publishable plan and the startup output produced while building."""

    plan: Any
    output: Any


class PiecewiseGraphRuntime(Protocol):
    """Model integration consumed by the runner-local plan manager.

    Warmup and build execute startup dummy requests. A serving request only
    replays a plan that was published successfully during startup.
    """

    def get_capture_token_sizes(self) -> Sequence[int]:
        ...

    def get_piecewise_graph_descriptor(self, context: Any, kwargs: Mapping[str, Any]) -> Hashable | None:
        ...

    def warmup(self, descriptor: Any, kwargs: Mapping[str, Any]) -> None:
        ...

    def build(
        self,
        descriptor: Any,
        kwargs: Mapping[str, Any],
        bridge_pool: AscendReusableBridgePool,
        stream: torch.npu.Stream,
    ) -> PiecewiseGraphBuild:
        ...

    def replay(self, plan: Any, kwargs: Mapping[str, Any]) -> Any:
        ...


class PiecewiseGraphManager:
    """Own shared NPU piecewise resources and every runner-local prepared
    plan."""

    def __init__(self, runtime: PiecewiseGraphRuntime, stream: torch.npu.Stream | None = None) -> None:
        self._runtime = runtime
        self._plans: dict[Hashable, Any] = {}
        self._bridge_pool = AscendReusableBridgePool()
        self._stream = stream

    def get_capture_token_sizes(self) -> list[int]:
        """Return every token size that startup must prepare."""
        return list(self._runtime.get_capture_token_sizes())

    def get_piecewise_graph_descriptor(self, context: Any, kwargs: Mapping[str, Any]) -> Hashable | None:
        """Return a supported descriptor without changing runtime state."""
        return self._runtime.get_piecewise_graph_descriptor(context, kwargs)

    def has_plan(self, descriptor: Hashable) -> bool:
        """Return whether startup published this exact plan."""
        return descriptor in self._plans

    def prepare(self, descriptor: Hashable, kwargs: Mapping[str, Any]) -> Any:
        """Warm up and publish one plan; any failure aborts engine warmup."""
        self._runtime.warmup(descriptor, kwargs)
        # Keep stream=None so trace_piecewise_npu_graph allocates its own
        # side stream; capturing on the default stream raises on Ascend.
        stream = self._stream
        build = self._runtime.build(descriptor, kwargs, self._bridge_pool, stream)
        self._plans[descriptor] = build.plan
        return build.output

    def replay(self, descriptor: Hashable, kwargs: Mapping[str, Any]) -> Any:
        """Replay a prepared plan. Replay failures always propagate."""
        with record_function('forward_piecewise_npugraph'):
            return self._runtime.replay(self._plans[descriptor], kwargs)

    def reset(self) -> None:
        """Drop every plan and reset captured step graphs before releasing
        their shared bridge storage."""
        for plan in self._plans.values():
            reset = getattr(plan, 'reset', None)
            if callable(reset):
                try:
                    reset()
                except Exception:
                    pass
        self._plans.clear()
        self._bridge_pool.reset()


# NCP prefill piecewise configuration (fail-soft env switches).
#
# Phase-2 switch contract (frozen 2026-12-25, piecewise_p2_contract_and_sg_refresh):
#   NCP_PREFILL_PIECEWISE      default 1  (unchanged; 2026-12-24 ABBA)
#   NCP_PREFILL_STAGES         default 'all' (2026-12-26 gate_stagesall_20261226 PASS;
#                              encoder via env for revert; 'encoder'|'all')
#   NCP_PREFILL_GRAPH_BUCKETS  default unset -> DEFAULT_GRAPH_BUCKETS=(1024,) (unchanged)
#   NCP_PREFILL_GDN_GRAPH      default 0  (Phase-2 D1 GDN-in-graph static metadata path)
#   NCP_PREFILL_MLA_SPLIT      default 0  (Phase-2 D2 MLA projection downshift)
# New-path defaults only flip after their own gates pass (never inside a
# worker direction).


def piecewise_enabled() -> bool:
    """NCP_PREFILL_PIECEWISE turns the runtime on; default on (2026-12-24 ABBA), 0 disables."""
    return _envs.ncp_prefill_piecewise


def graph_buckets() -> list[int] | None:
    """NCP_PREFILL_GRAPH_BUCKETS overrides the auto bucket set (CSV ints)."""
    raw = _envs.ncp_prefill_graph_buckets
    if not raw:
        return None
    try:
        return sorted({int(x) for x in raw.replace(' ', '').split(',') if x})
    except ValueError:
        return None


def piecewise_stages() -> str:
    """NCP_PREFILL_STAGES selects which stacks get plans: encoder|all.

    Default 'all' (predictor + decoder stages join the captured prefill graphs)
    since gate_stagesall_20261226 PASS (prefill_b1 -31.94%, worst other +1.38%,
    free-run 16/16, golden real-b1 4093 / random-b1 4096). Set 'encoder' to
    revert to the encoder-only plans.
    """
    return _envs.ncp_prefill_stages or 'all'


def gdn_graph_enabled() -> bool:
    """NCP_PREFILL_GDN_GRAPH: Phase-2 D1 GDN-in-graph static metadata path.

    Default OFF. When on, GDN layers join the captured stage segments with
    per-step padded metadata instead of the whole-``_forward`` eager boundary;
    every replay must pass the :class:`StageLayoutKey` guard and miss -> eager.
    """
    return _envs.ncp_prefill_gdn_graph


def mla_split_enabled() -> bool:
    """NCP_PREFILL_MLA_SPLIT: Phase-2 D2 MLA projection downshift.

    Default OFF. When on, ``forward_compact`` splits into an in-graph
    projection/RoPE segment and an eager page-write/attention-core boundary;
    per-head scale stays fp32-dot-then-multiply-sc (bit-identity contract).
    """
    return _envs.ncp_prefill_mla_split


# Fail-soft degradation counters (six categories, Phase-2 contract).
#
# Counting never changes control flow: every counted site already falls back
# to eager (capture/poison) or propagates (replay). Summaries are read via
# failsoft_counts() for gate evidence and debug dumps.

FAILSOFT_CATEGORIES = (
    'no_plan',          # serving hit without a published plan
    'bucket_mismatch',  # rows outside every bucket / over stage capacity
    'layout_key_miss',  # StageLayoutKey guard mismatch (D1/D2 static metadata)
    'capture_error',    # capture/build failure -> poison bucket + eager
    'replay_error',     # replay failure (counted, then re-raised)
    'oom',              # out-of-memory during capture or replay
)

_FAILSOFT_COUNTS: dict[str, int] = {name: 0 for name in FAILSOFT_CATEGORIES}
_FAILSOFT_LAST: dict[str, str] = {}


def count_failsoft(category: str, detail: str = '') -> None:
    """Record one fail-soft degradation of `category` (best-effort, silent)."""
    if category not in _FAILSOFT_COUNTS:
        category = 'capture_error'
    _FAILSOFT_COUNTS[category] += 1
    if detail:
        _FAILSOFT_LAST[category] = detail


def failsoft_counts() -> dict[str, int]:
    """Return a copy of the six-category degradation counters."""
    return dict(_FAILSOFT_COUNTS)


def failsoft_summary() -> str:
    """One-line counter report for logs and gate evidence."""
    counts = ' '.join(f'{name}={_FAILSOFT_COUNTS[name]}' for name in FAILSOFT_CATEGORIES)
    return f'piecewise failsoft: {counts}'


def _is_oom_error(exc: BaseException) -> bool:
    oom = getattr(torch, 'OutOfMemoryError', None)
    if oom is not None and isinstance(exc, oom):
        return True
    name = type(exc).__name__
    return name in ('OutOfMemoryError', 'NPUOutOfMemoryError') or 'out of memory' in str(exc).lower()


# StageStatic contract (frozen 2026-12-25 for Phase-2 D1/D2).
#
# Each static buffer is a fixed-shape, graph-visible tensor owned by the stage
# graph. The per-step binder writes it before replay; padding rows must hold
# legal, inert values (MLA positions 0, GDN counts 0) and padding rows must
# never advance state or page writes. Buffer shapes participate in the layout
# key, so a shape change is a guard miss -> eager, never a silent replay.


@dataclass(frozen=True)
class StageStaticMLABuffers:
    """MLA static buffers written per step by the binder (D2 contract).

    positions: long[bucket] rotary positions, padding rows = 0.
    inv_freq: float[head_dim/2] rotary frequencies (step-invariant).
    attention_factor: float[] mscale factor (step-invariant; refresh on
        reload re-copies in place, never re-binds).
    """

    positions: torch.Tensor
    inv_freq: torch.Tensor
    attention_factor: torch.Tensor


@dataclass(frozen=True)
class StageStaticGDNBuffers:
    """GDN static metadata buffers written per step by the binder (D1 contract).

    Field names mirror ``GatedDeltaChunkMetadata`` (backends/gated_delta_chunk.py):
    starts/counts per request, state_ids (device) + state_ids_cpu mirror,
    input_slots/cu_seqlens packed-row plumbing, and the optional checkpoint
    snapshot fields. All are padded to the bucket capacity; padding rows carry
    count 0 and are excluded from state advance and page writes.
    """

    starts: torch.Tensor          # long[requests_cap] first chunk index
    counts: torch.Tensor          # long[requests_cap] chunk count per request
    state_ids: torch.Tensor       # long[state_cap] framework state slot ids
    state_ids_cpu: torch.Tensor   # long[state_cap] host mirror of state_ids
    input_slots: torch.Tensor | None
    cu_seqlens: torch.Tensor      # int32[requests_cap + 1] row prefix sums
    checkpoint_starts: torch.Tensor | None
    checkpoint_state_ids: torch.Tensor | None


@dataclass(frozen=True)
class StageLayoutKey:
    """Exact padded-layout identity for one static-metadata replay (Phase-2).

    Replays may only reuse a captured plan when every component matches the
    layout the plan was captured with. Anything else is a guard miss -> count
    ``layout_key_miss`` and run eager (never re-capture while serving).
    """

    bucket: int
    requests: int
    chunk_counts: tuple[int, ...]
    token_extents: tuple[int, ...]
    batched: bool
    exact: bool  # True when raw_tokens == bucket (no padding rows)

    def mismatches(self, other: 'StageLayoutKey') -> tuple[str, ...]:
        """Return the field names that differ (empty tuple = compatible)."""
        if not isinstance(other, StageLayoutKey):
            return ('type', )
        return tuple(
            field for field in (
                'bucket', 'requests', 'chunk_counts', 'token_extents', 'batched', 'exact')
            if getattr(self, field) != getattr(other, field))


class StageLayoutGuard:
    """Fail-soft guard comparing the live layout key against a plan's key."""

    def __init__(self, captured: StageLayoutKey) -> None:
        self.captured = captured

    def check(self, live: StageLayoutKey) -> None:
        """Raise PiecewiseGraphGuardError (counted) when `live` mismatches."""
        fields = self.captured.mismatches(live)
        if fields:
            count_failsoft('layout_key_miss', f'fields={fields} captured={self.captured} live={live}')
            raise PiecewiseGraphGuardError(
                f'stage layout key mismatch on {fields}: captured={self.captured} live={live}')


# Boundary adapter ABI (frozen 2026-12-25 for Phase-2 D2, 3-tensor MLA bridge).
#
#   * FixedOutputAdapter is THE multi-output ABI: its tensor-pytree
#     _allocate_bridge/_copy_tree handles (q_all, record_all, scale_new)
#     tuples and dicts, including view/alias-free fresh tensors.
#   * PaddedTensorOutputAdapter stays single-tensor-only. It must never carry
#     the MLA 3-tensor boundary: it raises UnsupportedBoundaryError on any
#     non-tensor output (message below names the rule).
#   * StageStatic fixed-buffer write-back is the alternative when the
#     consumer is itself a captured segment reading a stage-owned buffer.
#   * Padding-row semantics: padded rows are zeroed by the adapter copy and
#     excluded from attention/state/page-write effects by the consumer.
