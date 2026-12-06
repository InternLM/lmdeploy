# Copyright (c) OpenMMLab. All rights reserved.
"""Private CUTLASS MLIR/DSL compatibility wrappers and shared Self-MUDD
constants.

All private ``cutlass._mlir``, ``cutlass.base_dsl._mlir_helpers`` and
``dsl_user_op`` imports for Hopper Self-MUDD are confined to this module so
``nvidia-cutlass-dsl`` upgrades only need to audit one place.
"""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Uint32
from cutlass._mlir.dialects import arith as _mlir_arith
from cutlass._mlir.dialects import vector as _mlir_vector
from cutlass.base_dsl._mlir_helpers import arith as _dsl_arith
from cutlass.cutlass_dsl import dsl_user_op

HIDDEN_DIM = 4096
DEFAULT_EPS = 1e-6
PRED_GROUPS = 8
ADD = operator.add


@dsl_user_op
def max_fp32(a, b, *, loc=None, ip=None):
    """IEEE maxnum on FP32 scalars inside CuTe kernels."""
    left = cutlass.Float32(a).ir_value(loc=loc, ip=ip)
    right = cutlass.Float32(b).ir_value(loc=loc, ip=ip)
    return cutlass.Float32(_mlir_arith.maxnumf(left, right, loc=loc, ip=ip))


@dsl_user_op
def min_i32(a, b, *, loc=None, ip=None):
    """Signed 32-bit integer min for row-coordinate clamps."""
    left = cutlass.Int32(a).ir_value(loc=loc, ip=ip)
    right = cutlass.Int32(b).ir_value(loc=loc, ip=ip)
    return cutlass.Int32(_mlir_arith.minsi(left, right, loc=loc, ip=ip))


def tbitcast(t, dtype):
    """Element-wise bit reinterpretation of a TensorSSA (same total width)."""
    return cute.TensorSSA(_dsl_arith.bitcast(t.ir_value(), dtype.mlir_type), t.shape, dtype)


def expand_bf16_words(u, shape, nwords):
    """Exact BF16->FP32 expansion from packed 32-bit words.

    ``u`` holds two BF16 values per word as a Uint32 TensorSSA of ``nwords``
    elements; the result is a Float32 TensorSSA of ``2*nwords`` elements in the
    same memory order (word k -> elements 2k, 2k+1). One shift for the low half
    and one mask for the high half replace the compiler's per-element sequence.
    """
    lo = tbitcast(u << 16, Float32)
    hi = tbitcast(u & Uint32(0xFFFF0000), Float32)
    mask = [i // 2 + (i % 2) * nwords for i in range(2 * nwords)]
    return cute.TensorSSA(_mlir_vector.shuffle(lo.ir_value(), hi.ir_value(), mask), shape, Float32)
