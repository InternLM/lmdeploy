# Copyright (c) OpenMMLab. All rights reserved.
"""Version validation for the native MetaX MACA backend."""

import re

import torch
from packaging.version import InvalidVersion, Version

MIN_TORCH_VERSION = Version('2.8.0')
MIN_MACA_VERSION = (3, 10, 0)
RECOMMENDED_MACA_VERSION = 'mc3.10.3.1'

_METAX_LOCAL_RE = re.compile(r'metax(\d+(?:\.\d+)*)', re.IGNORECASE)
_DOTTED_VERSION_RE = re.compile(r'^(\d+(?:\.\d+)*)')


def parse_maca_version(raw_torch_version: str) -> tuple[int, ...] | None:
    """Extract the MetaX MACA version tuple from a torch version string."""
    match = _METAX_LOCAL_RE.search(raw_torch_version)
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split('.'))


def detect_maca_version(torch_version: str | None = None) -> tuple[int, ...] | None:
    """Detect MetaX MACA version from a torch version string or
    ``torch.version.maca``."""
    raw_version = torch.__version__ if torch_version is None else torch_version
    parsed = parse_maca_version(raw_version)
    if parsed is not None or torch_version is not None:
        return parsed
    maca_attr = getattr(getattr(torch, 'version', None), 'maca', None)
    if isinstance(maca_attr, str):
        match = _DOTTED_VERSION_RE.match(maca_attr.strip())
        if match is not None:
            return tuple(int(part) for part in match.group(1).split('.'))
    return None


def is_maca_pytorch_build() -> bool:
    """Return True when the active PyTorch package is a MetaX MACA build."""
    return detect_maca_version() is not None


def ensure_maca_runtime(
    torch_version: str | None = None,
    check_graph_api: bool = True,
    require_metax_build: bool = False,
) -> tuple[Version, tuple[int, ...] | None]:
    """Validate the MetaX MACA PyTorch runtime environment."""
    raw_version = torch.__version__ if torch_version is None else torch_version
    try:
        parsed_torch = Version(raw_version)
    except InvalidVersion as exc:
        raise RuntimeError(
            f'Invalid torch version {raw_version!r}; LMDeploy native MACA backend requires '
            f'torch>={MIN_TORCH_VERSION} with MACA>={".".join(map(str, MIN_MACA_VERSION))} '
            f'(recommended {RECOMMENDED_MACA_VERSION}).'
        ) from exc

    if Version(parsed_torch.base_version) < MIN_TORCH_VERSION:
        raise RuntimeError(
            f'Unsupported torch version {parsed_torch}; LMDeploy native MACA backend requires '
            f'torch>={MIN_TORCH_VERSION} (recommended {RECOMMENDED_MACA_VERSION}).'
        )

    maca_version = detect_maca_version(torch_version)
    if require_metax_build and maca_version is None:
        raise RuntimeError(
            f'Expected a MetaX MACA PyTorch build (+metax...), got torch {raw_version!r}.'
        )
    if maca_version is not None and maca_version[:len(MIN_MACA_VERSION)] < MIN_MACA_VERSION:
        ver_str = '.'.join(map(str, maca_version))
        min_str = '.'.join(map(str, MIN_MACA_VERSION))
        raise RuntimeError(
            f'Unsupported MetaX MACA runtime version {ver_str}; LMDeploy native MACA backend '
            f'requires MACA>={min_str} (recommended {RECOMMENDED_MACA_VERSION}).'
        )

    if check_graph_api:
        graph_cls = getattr(getattr(torch, 'cuda', None), 'CUDAGraph', None)
        if graph_cls is None:
            raise RuntimeError('torch.cuda.CUDAGraph is unavailable in this MACA PyTorch build.')

    return parsed_torch, maca_version
