# Copyright (c) OpenMMLab. All rights reserved.
"""Unified block pool (DESIGN.md v8)."""

from .contracts import HOLDER_KINDS, BlockPoolProtocol, HolderRef, UnitFamily
from .geometry import (
                       StateFamilySpec,
                       StateSubSpecPlacement,
                       UnifiedPoolGeometry,
                       build_off_mode_geometry,
                       build_unified_pool_geometry,
                       compute_kv_page_bytes,
                       compute_unified_block_bytes,
                       derive_state_families,
                       validate_state_capacity_for_pool,
                       validate_unified_pool_geometry,
)
from .pool import BlockPool
from .sizing import check_pinned_num_gpu_blocks_floor, compute_unified_num_gpu_blocks, unified_pool_budget_bytes

__all__ = [
    'HOLDER_KINDS', 'BlockPoolProtocol', 'HolderRef', 'UnitFamily', 'StateFamilySpec',
    'StateSubSpecPlacement', 'UnifiedPoolGeometry', 'build_off_mode_geometry',
    'build_unified_pool_geometry', 'compute_kv_page_bytes', 'compute_unified_block_bytes',
    'derive_state_families', 'validate_state_capacity_for_pool', 'validate_unified_pool_geometry',
    'unified_pool_budget_bytes', 'compute_unified_num_gpu_blocks',
    'check_pinned_num_gpu_blocks_floor', 'BlockPool'
]
