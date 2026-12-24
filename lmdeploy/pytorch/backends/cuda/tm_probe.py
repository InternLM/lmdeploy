# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Support checks for TurboMind W4A16 and MXFP4 kernels."""

import sys

import torch

from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

# Cache constraints per format, fusion and device so each layer probe
# avoids creating and synchronizing another short-lived executor.
_PLAN_CONSTRAINTS_CACHE: dict = {}


def hopper_unsupported_reason(lane: str) -> str | None:
    """Exclude the SM90 mixed GEMMs. SM100 and SM120 can reuse SM80 kernels."""
    if not torch.cuda.is_available() or getattr(torch.version, 'hip', None) is not None:
        return None
    capability = torch.cuda.get_device_capability(torch.cuda.current_device())
    if capability is not None and capability[0] == 9:
        return f'TurboMind {lane} is currently unsupported on Hopper (SM90)'
    return None


def turbomind_import_error() -> Exception | None:
    """Return cached TurboMind import error without importing the package."""
    return getattr(sys.modules.get('lmdeploy.turbomind'), '_import_error', None)


def _silu_constraints(plan):
    from lmdeploy.turbomind import _tm

    # Zero is aligned to every block. Check each layer's actual N below.
    try:
        gate_up_block = plan._impl.gate_up(_tm.ActivationType.kSilu, 0)
    except (AttributeError, NotImplementedError) as e:
        return f'cannot query SiLU gate/up support: {e}'
    if not gate_up_block:
        return 'selected GEMM family cannot represent SiLU fusion'
    return plan.shape_constraints, gate_up_block


def _registry_constraints(group_size: int, probe_dtype: torch.dtype, fusion_type: str | None = None):
    """Return ``(shape_constraints, gate_up_block)`` or a rejection string."""
    key = (group_size, probe_dtype, fusion_type, torch.cuda.current_device())
    if key in _PLAN_CONSTRAINTS_CACHE:
        return _PLAN_CONSTRAINTS_CACHE[key]

    from lmdeploy.turbomind.linear import get_linear
    from lmdeploy.turbomind.weight_format import AWQFormat

    try:
        plan = get_linear().get_weight_plan(
            weight_format=AWQFormat(block_in=group_size),
            dtype=probe_dtype,
            fusion_type=fusion_type,
        )
    except NotImplementedError as e:
        logger.debug('TurboMind GEMM probe rejected format '
                     f'awq group_size={group_size} dtype={probe_dtype} fusion_type={fusion_type}: {e}')
        result = f'no GEMM family accepts awq group_size={group_size} dtype={probe_dtype}: {e}'
    else:
        result = _silu_constraints(plan) if fusion_type == 'silu' else (plan.shape_constraints, None)
    _PLAN_CONSTRAINTS_CACHE[key] = result
    return result


def turbomind_support_reason(in_features: int,
                             out_features: int,
                             w_bit: int,
                             group_size: int,
                             dtype: torch.dtype | None = None,
                             fusion_type: str | None = None) -> str | None:
    """Return the TurboMind GEMM rejection reason or None if supported."""
    if w_bit != 4:
        return f'w_bit must be 4, but got {w_bit}'
    if group_size <= 0:
        return f'group_size must be positive, but got {group_size}'
    if fusion_type not in (None, 'silu'):
        return f'unsupported fusion_type {fusion_type!r}'
    if not torch.cuda.is_available():
        return 'CUDA is unavailable'
    if reason := hopper_unsupported_reason('W4A16 GEMM'):
        return reason

    from lmdeploy import turbomind
    if not turbomind.is_available():
        return 'TurboMind native modules are not built'

    probe_dtype = torch.float16 if dtype is None else dtype
    result = _registry_constraints(group_size, probe_dtype, fusion_type=fusion_type)
    if isinstance(result, str):
        return result

    constraints, gate_up_block = result
    (min_k, min_n), (align_k, align_n) = constraints
    if in_features % align_k != 0:
        return f'K must be a multiple of {align_k}, but got {in_features}'
    if out_features % align_n != 0:
        return f'N must be a multiple of {align_n}, but got {out_features}'
    if in_features < min_k:
        return f'K must be at least {min_k}, but got {in_features}'
    if out_features < min_n:
        return f'N must be at least {min_n}, but got {out_features}'
    if gate_up_block is not None and out_features % gate_up_block != 0:
        return f'N must be a multiple of SiLU gate/up block {gate_up_block}, but got {out_features}'
    return None
