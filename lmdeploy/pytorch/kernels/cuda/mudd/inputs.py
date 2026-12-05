# Copyright (c) OpenMMLab. All rights reserved.
"""Tensor contracts for fused Cross-MUDD routing."""
import torch
import triton
import triton.language as tl


@triton.jit
def load_gain(ptr, offsets, PREPARED: tl.constexpr):
    """Load a prepared gain or round (zero-centered BF16 weight + 1) to
    BF16."""
    gain = tl.load(ptr + offsets).to(tl.float32)
    if not PREPARED:
        gain = (gain + 1.0).to(tl.bfloat16).to(tl.float32)
    return gain


def validate_cross_inputs(current, sources, streams, reciprocal, weights, source_rows=None):
    """Check row alignment, source count and layout-independent weight
    dimensions."""
    if current.ndim != 2:
        raise ValueError('Cross-MUDD requires a matrix of hidden rows.')
    rows, hidden = current.shape
    count = len(sources)
    width = 4 * count
    if hidden != 4096 or count not in (3, 5) or len(streams) != 4 or reciprocal.shape != (rows, 1):
        raise ValueError('Cross-MUDD requires width 4096, 3 or 5 sources, four streams and a per-row reciprocal RMS.')
    if source_rows is not None and (source_rows.shape != (rows,) or source_rows.device != current.device
                                    or source_rows.dtype != torch.int64 or not source_rows.is_contiguous()):
        raise ValueError('Cross source indices must be contiguous int64 text-row indices on the input device.')
    source_shape = current.shape if source_rows is None else (sources[0].shape[0], hidden)
    if (any(x.shape != source_shape for x in sources) or any(x.shape != current.shape for x in streams)
            or any(x.device != current.device or x.dtype != current.dtype for x in (*sources, *streams))):
        raise ValueError('Cross sources and residual streams must match the input rows.')
    if (not current.is_cuda or current.dtype != torch.bfloat16 or reciprocal.device != current.device
            or reciprocal.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError('Cross-MUDD requires CUDA BF16 rows with reciprocal RMS on the same device.')
    parameters = ((weights.router_w1, (width, hidden)), (weights.router_w2, (width, width)),
                  (weights.static_logits, (4, count)), (weights.gate, (4,)), (weights.router_norm, (hidden,)),
                  (weights.source_norm, (hidden,)), (weights.post_norm, (4, hidden)))
    gains = ((weights.router_gain, (hidden,)), (weights.source_gain, (hidden,)), (weights.post_gain, (4, hidden)))
    present_gains = ((v, shape) for v, shape in gains if v is not None)
    for value, shape in (*parameters, *present_gains):
        if value.shape != shape or value.device != current.device or value.dtype != current.dtype:
            raise ValueError('Cross weights and prepared gains must match the BF16 rows and routing dimensions.')
