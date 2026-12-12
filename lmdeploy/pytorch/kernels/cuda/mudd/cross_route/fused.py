# Copyright (c) OpenMMLab. All rights reserved.
"""Single-launch Cross-MUDD for the four row-aligned NCP streams."""

from threading import Lock
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

if TYPE_CHECKING:
    from lmdeploy.pytorch.backends.mudd import CrossMuddWeights, MuddStreams

from ..inputs import load_gain, validate_cross_inputs


@triton.jit
def _fill_gelu_table(Table, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = index.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    gelu = (0.5 * x * (1.0 + libdevice.erf(x * 0.7071067811865476))).to(tl.bfloat16)
    tl.store(Table + index, gelu)


_gelu_table_lock = Lock()
_GELU_TABLE_CACHE: dict[int, torch.Tensor] = {}


def create_cross_gelu_table(device: torch.device | str) -> torch.Tensor:
    """Get the immutable 128 KiB BF16 GELU table for a CUDA device before graph
    capture."""
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('Cross-MUDD GELU tables require a CUDA device.')
    index = torch.cuda.current_device() if device.index is None else device.index
    table = _GELU_TABLE_CACHE.get(index)
    if table is not None:
        return table
    with _gelu_table_lock:
        table = _GELU_TABLE_CACHE.get(index)
        if table is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Cross-MUDD GELU table must be created before CUDA graph capture.')
            with torch.cuda.device(index):
                table = torch.empty(1 << 16, device='cuda', dtype=torch.bfloat16)
                _fill_gelu_table[(table.numel() // 256,)](table, 256)
                ready = torch.cuda.Event()
                ready.record()
                ready.synchronize()
            _GELU_TABLE_CACHE[index] = table
        return table


# The contiguous index slice may start at an odd offset. Each program
# loads only a scalar index, so its pointer alignment does not affect the tile.
@triton.jit(do_not_specialize=['rows'], do_not_specialize_on_alignment=['SourceRows'])
def _cross_route_full(Current, InvRms, RouterGain, W1, W2, Bias, Sources, Streams, SourceGain, PostGain, Gate,
                      GeluTable, Out, SourceRows, rows, SOURCES: tl.constexpr, HIDDEN: tl.constexpr,
                      BLOCK_K: tl.constexpr, ROUTER_PREPARED: tl.constexpr, SOURCE_PREPARED: tl.constexpr,
                      POST_PREPARED: tl.constexpr,
                      GATE_PREPARED: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    width: tl.constexpr = 4 * SOURCES
    channels = tl.arange(0, triton.next_power_of_2(width))
    tile = tl.arange(0, BLOCK_K)
    inv = tl.load(InvRms + row).to(tl.float32)
    proj = tl.full((triton.next_power_of_2(width), BLOCK_K), 0, tl.float32)
    for block in range(HIDDEN // BLOCK_K):
        features = block * BLOCK_K + tile
        x = tl.load(Current + row * HIDDEN + features).to(tl.float32)
        gain = load_gain(RouterGain, features, ROUTER_PREPARED)
        normalized = ((x * inv) * gain).to(tl.bfloat16).to(tl.float32)
        w1 = tl.load(W1 + channels[:, None] * HIDDEN + features[None, :], channels[:, None] < width, 0)
        proj = tl.fma(w1.to(tl.float32), normalized[None, :], proj)

    # The router rounds both its first projection and GELU to BF16.
    projected = tl.sum(proj, 1).to(tl.bfloat16)
    activated = tl.load(GeluTable + projected.to(tl.uint16, bitcast=True).to(tl.int32)).to(tl.float32)
    w2 = tl.load(W2 + channels[:, None] * width + channels[None, :],
                 (channels[:, None] < width) & (channels[None, :] < width), 0).to(tl.float32)
    scores = tl.sum(w2 * activated[None, :], 1).to(tl.bfloat16).to(tl.float32)
    scores += tl.load(Bias + channels, channels < width, 0).to(tl.float32)

    features = tl.arange(0, HIDDEN)
    source_gain = load_gain(SourceGain, features, SOURCE_PREPARED)
    source_row = row if SourceRows is None else tl.load(SourceRows + row)
    normalized_sources = ()
    for source in tl.static_range(SOURCES):
        values = tl.load(Sources[source] + source_row * HIDDEN + features).to(tl.float32)
        inv_source = libdevice.rsqrt(tl.sum(values * values, 0) / HIDDEN + EPS)
        normalized_sources += ((values * inv_source) * source_gain,)

    for role in tl.static_range(4):
        offset = role * SOURCES
        logits = tl.where((channels >= offset) & (channels < offset + SOURCES), scores, -float('inf'))
        prob = libdevice.exp(logits - tl.max(logits, 0))
        denominator = tl.sum(prob, 0)
        if SOURCES == 5:
            prob = prob / denominator
        mixed = tl.full((HIDDEN,), 0., tl.float32)
        for source in tl.static_range(SOURCES):
            if SOURCES == 5:
                weight = tl.sum(tl.gather(prob, tl.full((1,), offset + source, tl.int32), 0), 0)
            else:
                weight = tl.sum(tl.where(channels == offset + source, prob, 0.), 0)
            mixed = tl.fma(normalized_sources[source], weight, mixed)

        # For three sources, absorb the shared positive softmax denominator into RMS.
        if SOURCES == 3:
            inv_output = libdevice.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + (EPS * denominator) * denominator)
        else:
            inv_output = libdevice.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
        post_gain = load_gain(PostGain, role * HIDDEN + features, POST_PREPARED)
        gate = tl.load(Gate + role).to(tl.float32)
        if not GATE_PREPARED:
            gate = libdevice.tanh(gate)
        residual = tl.load(Streams[role] + row * HIDDEN + features).to(tl.float32)
        result = tl.fma(gate, (mixed * inv_output) * post_gain, residual)
        tl.store(Out + (role * rows + row) * HIDDEN + features, result)


def cross_route_full(current: torch.Tensor, sources: tuple[torch.Tensor, ...], streams: 'MuddStreams',
                     reciprocal: torch.Tensor, weights: 'CrossMuddWeights', gelu_table: torch.Tensor, *,
                     gate_tanh: torch.Tensor | None = None, eps: float = 1e-6,
                     source_rows: torch.Tensor | None = None) -> 'MuddStreams':
    """Mix three or five raw BF16 sources into four gated residual streams.

    Rows are independent. The caller supplies current's reciprocal RMS and row-aligned sources and residuals. Optional
    FP32 gate_tanh must be refreshed when loading new layer weights.
    """
    validate_cross_inputs(current, sources, streams, reciprocal, weights, source_rows)
    if gelu_table.shape != (65536,) or gelu_table.dtype != torch.bfloat16 or gelu_table.device != current.device:
        raise ValueError('Cross-MUDD GELU tables must contain 65536 BF16 values on the input device.')
    if gate_tanh is not None and (gate_tanh.shape != (4,) or gate_tanh.dtype != torch.float32
                                  or gate_tanh.device != current.device):
        raise ValueError('Prepared Cross-MUDD gates must be four FP32 values on the input device.')
    n = current.size(0)
    out = current.new_empty((4, n, 4096))
    if n:
        router = weights.router_gain
        source = weights.source_gain
        post = weights.post_gain
        _cross_route_full[(n,)](
            current.contiguous(), reciprocal.contiguous(),
            (weights.router_norm if router is None else router).contiguous(),
            weights.router_w1.contiguous(), weights.router_w2.contiguous(), weights.static_logits.contiguous(),
            tuple(x.contiguous() for x in sources), tuple(x.contiguous() for x in streams),
            (weights.source_norm if source is None else source).contiguous(),
            (weights.post_norm if post is None else post).contiguous(),
            (weights.gate if gate_tanh is None else gate_tanh).contiguous(), gelu_table.contiguous(), out, source_rows,
            n, len(sources), 4096, 1024 if len(sources) == 3 else 512,
            router is not None, source is not None, post is not None, gate_tanh is not None, eps, num_warps=4)
    return out.unbind()
