# Copyright (c) OpenMMLab. All rights reserved.
"""Explicit MACA runtime initialization without LMDeploy/Transformers monkey-
patching."""

from functools import lru_cache


@lru_cache(None)
def initialize():
    """Validate MACA runtime and lazily probe optional MetaX extensions."""
    from lmdeploy.utils import get_logger

    from .version import ensure_maca_runtime

    logger = get_logger('lmdeploy')
    parsed_torch, maca_version = ensure_maca_runtime(require_metax_build=True)

    try:
        import mcoplib._C  # noqa: F401
        import mcoplib._moe_C  # noqa: F401
        has_mc = True
    except Exception:
        has_mc = False

    maca_str = '.'.join(map(str, maca_version)) if maca_version is not None else 'unknown'
    logger.debug(
        'Initialized native MACA backend (torch=%s, maca=%s, mcoplib=%s).',
        parsed_torch,
        maca_str,
        has_mc,
    )
