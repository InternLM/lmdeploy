# Copyright (c) OpenMMLab. All rights reserved.
"""Linear weight bundle and composable dimension operations.

Two weight types flow through the TurboMind weight loading pipeline:

- ``Linear`` -- a bundle of tensors for a single linear layer (weight +
  optional scales, zeros, bias).
- Raw ``torch.Tensor`` -- everything else (norms, embeddings, scalars).
"""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .. import _tm

if TYPE_CHECKING:
    from ..weight_format import WeightFormat


# ---------------------------------------------------------------------------
# Linear dataclass with methods
# ---------------------------------------------------------------------------


@dataclass
class Linear:
    """Bundle of tensors for a single linear layer.

    ``tensors`` maps a closed-set TM weight kind (e.g. ``"weight"``,
    ``"scales"``, ``"zeros"``, ``"bias"``, ``"qweight"``) to the actual
    tensor.

    **Layout contract**: all ``Linear`` objects are in TM layout with
    axis 0 as the input dimension and axis -1 as the output dimension.
    ``commit_linear`` assumes this layout and does not re-transpose.
    1-D tensors (e.g. bias) only have an output dimension (axis 0).
    """

    tensors: dict[str, Tensor]
    weight_format: WeightFormat = field(compare=False, repr=False)


def _build_linear(fmt: WeightFormat, available: dict[str, Tensor]) -> Linear:
    """Normalize resolved checkpoint tensors into a build-time Linear."""
    tensors = {kind: fmt.normalize(available[s], kind) for s, kind in fmt.suffix_map.items() if s in available}
    if fmt.zeros_dtype != _tm.DataType.TYPE_INVALID and 'zeros' not in tensors:
        tensors['zeros'] = fmt.synthesize_zeros(tensors['scales'])
    if 'zeros' in tensors:
        tensors['zeros'] = tensors['zeros'].to(tensors['scales'].dtype)
    tensors = fmt.finalize(tensors)
    return Linear(tensors=tensors, weight_format=fmt)


# ---------------------------------------------------------------------------
# Format / compatibility utilities
# ---------------------------------------------------------------------------


def _dequant_linear(linear: Linear, *, dtype: torch.dtype) -> Linear:
    """Dequantize a quantized Linear to trivial.

    ``TrivialFormat.dequant`` is identity, so already-trivial inputs round-trip
    safely.  ``AWQFormat.dequant``, ``CompressedTensorFormat.dequant`` and
    ``FP8Format.dequant`` do real work. GPTQ / MXFP4 inherit the base-class
    ``NotImplementedError`` — calling ``_dequant_linear`` on one of those is a
    broken-fusion-group configuration, and the raise names it at the call site.
    """
    from ..weight_format import TrivialFormat
    from ._base import _torch_dtype_to_cpp

    fmt = linear.weight_format
    new_tensors = {
        kind: tensor.to(dtype)
        for kind, tensor in fmt.dequant(
            linear.tensors,
            dtype,
        ).items()
    }
    trivial = TrivialFormat(weight_dtype=_torch_dtype_to_cpp(dtype))
    return Linear(tensors=new_tensors, weight_format=trivial)


# A fused linear has only one epilogue scalar per kind, independent of its output width.
_PER_TENSOR_KINDS = frozenset({'global_scale'})


def _per_tensor_mismatch(linears: list[Linear]) -> str | None:
    """Check that all inputs can share one set of per-tensor scalars."""
    if len(linears) < 2:
        return None
    for kind in _PER_TENSOR_KINDS:
        values = [value for linear in linears if (value := linear.tensors.get(kind)) is not None]
        if not values:
            continue
        if len(values) != len(linears):
            return f'inconsistent per-tensor {kind!r} presence across Linear inputs'
        if any(value.numel() != 1 for value in values):
            return f'expected a single per-tensor {kind!r} value per Linear input'
        # Match the tolerance used for gate/up fusion in _check_w1w3_global_scales.
        first = values[0].float().reshape(())
        if not all(torch.allclose(first, value.to(first).reshape(()), rtol=1e-5, atol=0) for value in values[1:]):
            return f'mismatched per-tensor {kind!r} values across Linear inputs'
    return None


def dequant_mixed(*linears: Linear | None, dtype: torch.dtype) -> tuple[Linear | None, ...]:
    """Dequantize linears when formats or per-tensor values differ.

    A fused quantized tensor can retain only one value for each per-tensor kind. Equal formats are therefore
    insufficient: Q/K/V projections with distinct NVFP4 global scales must first become ordinary dense weights.
    """
    present = [linear for linear in linears if linear is not None]
    formats = {linear.weight_format for linear in present}
    if len(formats) <= 1 and _per_tensor_mismatch(present) is None:
        return linears
    return tuple(
        _dequant_linear(linear, dtype=dtype) if linear is not None else linear
        for linear in linears
    )


# ---------------------------------------------------------------------------
# Linear-level transform decorators
# ---------------------------------------------------------------------------


def transform_output_dim(fn):
    """Decorator that lifts a tensor-level transform to Linear-level.

    For output-dim operations: 1-D tensors (bias) are unsqueezed to 2-D
    before calling *fn*, then squeezed back. Per-tensor kinds (a single
    scalar with no output dimension, e.g. ``global_scale``) bypass the
    transform and duplicate into every output bucket. Convention: args that
    are ``Linear`` instances are treated as tensor inputs; all other args
    pass through unchanged. Return type is detected at runtime:
    ``Tensor`` -> single ``Linear``, ``tuple`` -> tuple of ``Linear`` objects.
    """
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        linears = [v for v in bound.arguments.values() if isinstance(v, Linear)]
        mismatch = _per_tensor_mismatch(linears)
        if mismatch:
            raise ValueError(f'{fn.__name__}: {mismatch}. Call dequant_mixed() before combining.')
        first = linears[0]
        out_buckets = None
        deferred_scalar: list[str] = []

        for kind in first.tensors:
            if kind in _PER_TENSOR_KINDS:
                deferred_scalar.append(kind)
                continue
            was_1d = False
            fn_kwargs = {}

            for name, val in bound.arguments.items():
                if isinstance(val, Linear):
                    t = val.tensors[kind]
                    if t.dim() == 1:
                        was_1d = True
                        t = t.unsqueeze(0)
                    fn_kwargs[name] = t
                else:
                    fn_kwargs[name] = val

            result = fn(**fn_kwargs)
            if not isinstance(result, tuple):
                result = (result,)
            if out_buckets is None:
                out_buckets = [{} for _ in result]
            for i, item in enumerate(result):
                out_buckets[i][kind] = item.squeeze(0) if was_1d else item

        if out_buckets is None:
            out_buckets = [{}]
        for kind in deferred_scalar:
            for bucket in out_buckets:
                bucket[kind] = first.tensors[kind]

        outputs = tuple(
            Linear(ts, weight_format=first.weight_format) for ts in out_buckets
        )
        return outputs if len(outputs) > 1 else outputs[0]

    return wrapper


def transform_input_dim(fn):
    """Decorator that lifts a tensor-level transform to Linear-level.

    For input-dim operations: 1-D tensors (bias) have no input dimension
    and are **passed through unchanged**.  The inner function only ever
    sees 2-D tensors for each kind.  For multi-output functions, 1-D
    tensors are duplicated into every output bucket.
    """
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        first = next(
            v for v in bound.arguments.values() if isinstance(v, Linear)
        )
        out_buckets = None
        deferred_1d: list[str] = []

        for kind in first.tensors:
            fn_kwargs = {}
            is_1d = False

            for name, val in bound.arguments.items():
                if isinstance(val, Linear):
                    t = val.tensors[kind]
                    if t.dim() < 2:
                        is_1d = True
                        break
                    fn_kwargs[name] = t
                else:
                    fn_kwargs[name] = val

            if is_1d:
                deferred_1d.append(kind)
                continue

            result = fn(**fn_kwargs)
            if not isinstance(result, tuple):
                result = (result,)
            if out_buckets is None:
                out_buckets = [{} for _ in result]
            for i, item in enumerate(result):
                out_buckets[i][kind] = item

        for kind in deferred_1d:
            for bucket in out_buckets:
                bucket[kind] = first.tensors[kind]

        outputs = tuple(
            Linear(ts, weight_format=first.weight_format) for ts in out_buckets
        )
        return outputs if len(outputs) > 1 else outputs[0]

    return wrapper


# ---------------------------------------------------------------------------
# Group-based padding
# ---------------------------------------------------------------------------


@transform_output_dim
def pad_output_groups(t: torch.Tensor, *, src_groups: int,
                      dst_groups: int) -> torch.Tensor:
    """Pad output dim by src_groups → dst_groups, viewing it as (groups,
    -1)."""
    t = t.reshape(t.shape[:-1] + (src_groups, -1))
    pad = t.new_zeros(t.shape[:-2] + (dst_groups - src_groups, t.shape[-1]))
    return torch.cat([t, pad], dim=-2).reshape(t.shape[:-2] + (-1,))


@transform_input_dim
def pad_input_groups(t: torch.Tensor, *, src_groups: int,
                     dst_groups: int) -> torch.Tensor:
    """Pad input dim by src_groups → dst_groups, viewing it as (groups, -1)."""
    t = t.reshape((src_groups, -1) + t.shape[1:])
    block = t.shape[1]
    pad = t.new_zeros((dst_groups - src_groups, block) + t.shape[2:])
    return torch.cat([t, pad], dim=0).reshape((dst_groups * block,) + t.shape[2:])


def _round_up(src_groups: int, div: int) -> int:
    """Round *src_groups* up to the nearest multiple of *div*."""
    return ((src_groups + div - 1) // div) * div


def round_up_output_groups(linear: Linear, groups: int,
                           div: int) -> Linear:
    """Pad output-dim groups to ``round_up(groups, div)``."""
    dst = _round_up(groups, div)
    if dst == groups:
        return linear
    return pad_output_groups(linear, src_groups=groups, dst_groups=dst)
