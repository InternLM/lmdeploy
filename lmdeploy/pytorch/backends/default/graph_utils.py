# Copyright (c) OpenMMLab. All rights reserved.
"""Capture-mode detection helpers shared by Default*Impl graph-safe paths."""
import torch

from lmdeploy.pytorch import envs as _envs


def stream_capturing(tensor: torch.Tensor | None) -> bool:
    """Return True when the current NPU stream is capturing a graph.

    Host-sync operations (``tolist``/``item``/boolean-mask indexing, which
    trigger nonzero + D2H) are illegal inside NPUGraph capture. Default*Impl
    branches use this flag to select static-shape, device-side equivalents;
    the eager path stays untouched.
    """
    if tensor is None or tensor.device.type != 'npu':
        return False
    try:
        import torch_npu
        return bool(torch_npu.npu.graphs.is_current_stream_capturing())
    except (ImportError, AttributeError):
        return False


def graph_read_window() -> int:
    """Static per-request KV read window captured into the decode graph.

    The eager decode read window is ``arange(history + 1)`` derived from host
    history lengths, which a graph would bake at capture time. The capture
    branch instead gathers a fixed ``window`` of positions per request and
    masks lanes past the fill-refreshed device ``kv_seqlens`` row (= history
    + 1 for live rows, 0 for padding), so one graph replays correctly for
    any history <= window. Requests longer than the window fall back to
    eager decode via the host guard in ``NCPGraphMixin.support_cuda_graph``
    (mirrors CUDA-graph session-length limits).
    """
    return max(1, _envs.ncp_graph_window)
