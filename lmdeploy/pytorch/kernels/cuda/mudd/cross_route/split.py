# Copyright (c) OpenMMLab. All rights reserved.
"""Split Cross-MUDD for raw, row-aligned NCP sources and BF16 router
activations."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..inputs import load_gain, validate_cross_inputs


@triton.jit
def _gather_source_rms(banks, strides, inverse, row, source_row, source, rows, SOURCES: tl.constexpr):
    ptr = banks[0]
    step = strides[0]
    for i in tl.static_range(1, SOURCES):
        ptr = tl.where(source == i, banks[i], ptr)
        step = tl.where(source == i, strides[i], step)
    features = tl.arange(0, 4096)
    values = tl.load(ptr + source_row * step + features).to(tl.float32)
    tl.store(inverse + source * rows + row, libdevice.rsqrt(tl.sum(values * values, 0) / 4096. + 1.e-6))


# The contiguous index slice may start at an odd offset. Each program
# loads only a scalar index, so its pointer alignment does not affect the tile.
@triton.jit(do_not_specialize=['rows'], do_not_specialize_on_alignment=['source_rows'])
def _project_and_norm(current, reciprocal, gain, w1, banks, bank_strides, partials, inverse, source_rows, rows,
                      stride_row: tl.constexpr, stride_inv: tl.constexpr, SOURCES: tl.constexpr,
                      GROUPS: tl.constexpr, ZERO_CENTERED: tl.constexpr, ROW_TILE: tl.constexpr):
    # Projection groups and independent source RMS reductions share a launch.
    tile = tl.program_id(0)
    task = tl.program_id(1)
    width: tl.constexpr = 4 * SOURCES
    columns = tl.arange(0, triton.next_power_of_2(width))
    if task < GROUPS:
        if ROW_TILE == 1:
            hidden = task * (4096 // GROUPS) + tl.arange(0, 4096 // GROUPS)
            x = tl.load(current + tile * stride_row + hidden).to(tl.float32)
            inv = tl.load(reciprocal + tile * stride_inv).to(tl.float32)
            norm = (x * inv * load_gain(gain, hidden, not ZERO_CENTERED)).to(tl.bfloat16)
            weights = tl.load(w1 + columns[:, None] * 4096 + hidden[None, :], columns[:, None] < width, 0.)
            sums = tl.sum(weights.to(tl.float32) * norm.to(tl.float32)[None, :], 1)
            tl.store(partials + (tile * GROUPS + task) * width + columns, sums, columns < width)
        else:
            batch = tile * ROW_TILE + tl.arange(0, ROW_TILE)
            inv_batch = tl.load(reciprocal + batch * stride_inv, batch < rows, 0.).to(tl.float32)
            accumulator = tl.full((ROW_TILE, triton.next_power_of_2(width)), 0, tl.float32)
            for block in range(4096 // GROUPS // 64):
                k = task * (4096 // GROUPS) + block * 64 + tl.arange(0, 64)
                raw = tl.load(current + batch[:, None] * stride_row + k[None, :], batch[:, None] < rows, 0.)
                normalized = (raw.to(tl.float32) * inv_batch[:, None] *
                              load_gain(gain, k, not ZERO_CENTERED)[None, :]).to(tl.bfloat16)
                matrix = tl.load(w1 + columns[None, :] * 4096 + k[:, None], columns[None, :] < width, 0.)
                accumulator = tl.dot(normalized, matrix, accumulator)
            offsets = (batch[:, None] * GROUPS + task) * width + columns[None, :]
            tl.store(partials + offsets, accumulator, (batch[:, None] < rows) & (columns[None, :] < width))
    else:
        work = task - GROUPS
        row = tile * ROW_TILE + work // SOURCES
        if row < rows:
            source_row = row if source_rows is None else tl.load(source_rows + row)
            _gather_source_rms(banks, bank_strides, inverse, row, source_row, work % SOURCES, rows, SOURCES)


@triton.jit
def _router_activation(partials, row, channels, WIDTH: tl.constexpr, GROUPS: tl.constexpr):
    split = tl.arange(0, GROUPS)
    parts = tl.load(partials + (row * GROUPS + split[:, None]) * WIDTH + channels[None, :],
                    channels[None, :] < WIDTH, 0.)
    hidden = tl.sum(parts, 0).to(tl.bfloat16).to(tl.float32)
    return (0.5 * hidden * (1. + libdevice.erf(hidden * 0.7071067811865476))).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _coefficients(partials, w2, bias, inverse, row, group, rows,
                  SOURCES: tl.constexpr, ROLES: tl.constexpr, GROUPS: tl.constexpr):
    width: tl.constexpr = 4 * SOURCES
    slots: tl.constexpr = triton.next_power_of_2(SOURCES)
    feature = tl.arange(0, triton.next_power_of_2(width))
    hidden = _router_activation(partials, row, feature, width, GROUPS)
    idx = tl.arange(0, ROLES * slots)
    source = idx % slots
    dest = (group * ROLES + idx // slots) * SOURCES + source
    weight = tl.load(w2 + dest[:, None] * width + feature[None, :],
                     (source[:, None] < SOURCES) & (feature[None, :] < width), 0.)
    scores = tl.sum(weight.to(tl.float32) * hidden[None, :], 1).to(tl.bfloat16).to(tl.float32)
    scores += tl.load(bias + dest, source < SOURCES, 0.).to(tl.float32)
    scores = tl.reshape(tl.where(source < SOURCES, scores, -float('inf')), (ROLES, slots))
    numerator = libdevice.exp(scores - tl.max(scores, 1)[:, None])
    src = tl.arange(0, slots)
    scale = tl.load(inverse + src * rows + row, src < SOURCES, 0.)
    return numerator * (1. / tl.sum(numerator, 1))[:, None] * scale[None, :]


@triton.jit(do_not_specialize=['rows'])
def _store_coefficients(partials, w2, bias, inverse, coefficients, rows, SOURCES: tl.constexpr, GROUPS: tl.constexpr):
    row = tl.program_id(0)
    values = _coefficients(partials, w2, bias, inverse, row, 0, rows, SOURCES, 4, GROUPS)
    role = tl.arange(0, 4)
    src = tl.arange(0, triton.next_power_of_2(SOURCES))
    tl.store(coefficients + (row * 4 + role[:, None]) * SOURCES + src[None, :], values, src[None, :] < SOURCES)


@triton.jit(do_not_specialize=['rows'], do_not_specialize_on_alignment=['source_rows'])
def _score_and_mix(partials, w2, bias, inverse, banks, bank_strides, streams, stream_strides,
                   source_gain, post_gain, gate, output, source_rows, rows, SOURCES: tl.constexpr, GROUPS: tl.constexpr,
                   ROLES: tl.constexpr, RAW_SOURCE_GAIN: tl.constexpr, RAW_POST_GAIN: tl.constexpr):
    row = tl.program_id(0)
    width: tl.constexpr = 4 * SOURCES
    channels = tl.arange(0, triton.next_power_of_2(width))
    hidden = _router_activation(partials, row, channels, width, GROUPS)
    weights = tl.load(w2 + channels[:, None] * width + channels[None, :],
                      (channels[:, None] < width) & (channels[None, :] < width), 0.)
    scores = tl.sum(weights.to(tl.float32) * hidden[None, :], 1).to(tl.bfloat16).to(tl.float32)
    scores += tl.load(bias + channels, channels < width, 0.).to(tl.float32)
    features = tl.arange(0, 4096)

    source_row = row if source_rows is None else tl.load(source_rows + row)
    # Reduce each role to scalar source probabilities before reading the wide source rows.
    for offset in tl.static_range(ROLES):
        role = tl.program_id(1) * ROLES + offset
        valid = (channels >= role * SOURCES) & (channels < (role + 1) * SOURCES)
        peak = tl.max(tl.where(valid, scores, -float('inf')), 0)
        numerator = tl.where(valid, libdevice.exp(scores - peak), 0.)
        probabilities = numerator / tl.sum(numerator, 0)
        mixed = tl.full((4096,), 0., tl.float32)
        for i in tl.static_range(SOURCES):
            probability = tl.sum(tl.where(channels == role * SOURCES + i, probabilities, 0.), 0)
            scale = tl.load(inverse + i * rows + row)
            source = tl.load(banks[i] + source_row * bank_strides[i] + features).to(tl.float32)
            mixed = tl.fma(source, probability * scale, mixed)
        mixed *= load_gain(source_gain, features, not RAW_SOURCE_GAIN)
        rms = libdevice.rsqrt(tl.sum(mixed * mixed, 0) / 4096. + 1.e-6)
        residual = streams[0]
        stride = stream_strides[0]
        for i in tl.static_range(1, 4):
            residual = tl.where(role == i, streams[i], residual)
            stride = tl.where(role == i, stream_strides[i], stride)
        base = tl.load(residual + row * stride + features).to(tl.float32)
        post = load_gain(post_gain, role * 4096 + features, not RAW_POST_GAIN)
        multiplier = libdevice.tanh(tl.load(gate + role).to(tl.float32))
        tl.store(output + (role * rows + row) * 4096 + features, tl.fma(multiplier, mixed * rms * post, base))


@triton.jit(do_not_specialize=['rows'], do_not_specialize_on_alignment=['source_rows'])
def _mix_streams(coefficients, banks, bank_strides, streams, stream_strides, source_gain, post_gain, gate, output,
                 source_rows, rows, SOURCES: tl.constexpr, ROLES: tl.constexpr, RAW_SOURCE_GAIN: tl.constexpr,
                 RAW_POST_GAIN: tl.constexpr):
    group = tl.program_id(0) % (4 // ROLES)
    row = tl.program_id(0) // (4 // ROLES)
    roles = group * ROLES + tl.arange(0, ROLES)
    source_row = row if source_rows is None else tl.load(source_rows + row)
    hidden = tl.arange(0, 4096)
    mixed = tl.full((ROLES, 4096), 0, tl.float32)
    for i in tl.static_range(SOURCES):
        values = tl.load(banks[i] + source_row * bank_strides[i] + hidden).to(tl.float32)
        prob = tl.load(coefficients + (row * 4 + roles) * SOURCES + i)
        mixed = tl.fma(prob[:, None], values[None, :], mixed)
    mixed *= load_gain(source_gain, hidden, not RAW_SOURCE_GAIN)[None, :]
    rms = libdevice.rsqrt(tl.sum(mixed * mixed, 1) / 4096. + 1.e-6)
    residual = tl.full((ROLES,), 0, tl.int32) + streams[0]
    stride = tl.full((ROLES,), stream_strides[0], tl.int64)
    for i in tl.static_range(1, 4):
        residual = tl.where(roles == i, streams[i], residual)
        stride = tl.where(roles == i, stream_strides[i], stride)
    base = tl.load(residual[:, None] + row * stride[:, None] + hidden[None, :]).to(tl.float32)
    post = load_gain(post_gain, roles[:, None] * 4096 + hidden[None, :], not RAW_POST_GAIN)
    multiplier = libdevice.tanh(tl.load(gate + roles).to(tl.float32))
    y = tl.fma(mixed * rms[:, None] * post, multiplier[:, None], base)
    tl.store(output + (roles[:, None] * rows + row) * 4096 + hidden[None, :], y)


def cross_route_split(current, sources, streams, reciprocal, weights, *, separate_coefficients=False,
                      projection_groups=None, roles_per_block=None, tiled_projection=False, source_rows=None):
    """Compute a two- or three-launch BF16 Cross route using the caller's
    reciprocal RMS.

    Sources contain raw, row-aligned embeddings. The caller may alias input streams. The first launch produces FP32 W1
    partials and source RMS factors. With separate_coefficients the middle launch writes just four coefficients per
    source and row. All four outputs occupy distinct slices.
    """
    validate_cross_inputs(current, sources, streams, reciprocal, weights, source_rows)
    rows, hidden = current.shape
    count = len(sources)
    width = 4 * count
    # Splitting W1 changes its FP32 reduction order before the BF16 GELU input.
    # The two-launch 20-channel projection uses four groups at every row count.
    if projection_groups is None:
        projection_groups = 4 if count == 5 and not separate_coefficients else 16
    if roles_per_block is None:
        roles_per_block = 2 if separate_coefficients else 1
    if projection_groups not in (4, 8, 16, 32) or roles_per_block not in (1, 2, 4):
        raise ValueError('Unsupported projection group count or output roles per block.')

    output = current.new_empty((4, rows, hidden))
    if not rows:
        return output.unbind()
    # A row slice may share storage with other routes. Keep its row stride;
    # materialize only feature-strided or non-contiguous parameter views.
    x = current if current.stride(1) == 1 else current.contiguous()
    banks = tuple(t if t.stride(1) == 1 else t.contiguous() for t in sources)
    residuals = tuple(t if t.stride(1) == 1 else t.contiguous() for t in streams)
    bank_strides = tuple(t.stride(0) for t in banks)
    residual_strides = tuple(t.stride(0) for t in residuals)
    router = weights.router_gain if weights.router_gain is not None else weights.router_norm
    source = weights.source_gain if weights.source_gain is not None else weights.source_norm
    post = weights.post_gain if weights.post_gain is not None else weights.post_norm
    partials = current.new_empty((rows, projection_groups, width), dtype=torch.float32)
    inverse = current.new_empty((count, rows), dtype=torch.float32)
    tile = 16 if tiled_projection else 1
    _project_and_norm[(triton.cdiv(rows, tile), projection_groups + tile * count)](
        x, reciprocal, router.contiguous(), weights.router_w1.contiguous(), banks, bank_strides, partials, inverse,
        source_rows,
        rows, x.stride(0), reciprocal.stride(0), count, projection_groups, weights.router_gain is None, tile,
        num_warps=4)
    w2 = weights.router_w2.contiguous()
    bias = weights.static_logits.contiguous()
    mix_args = (banks, bank_strides, residuals, residual_strides, source.contiguous(), post.contiguous(),
                weights.gate.contiguous(), output, source_rows, rows)
    raw_gains = (weights.source_gain is None, weights.post_gain is None)
    if separate_coefficients:
        coefficients = current.new_empty((rows, 4, count), dtype=torch.float32)
        _store_coefficients[(rows,)](partials, w2, bias, inverse, coefficients, rows, count, projection_groups,
                                     num_warps=4)
        _mix_streams[(rows * (4 // roles_per_block),)](coefficients, *mix_args, count, roles_per_block,
                                                       *raw_gains, num_warps=8)
    else:
        _score_and_mix[(rows, 4 // roles_per_block)](partials, w2, bias, inverse, *mix_args, count, projection_groups,
                                                      roles_per_block, *raw_gains, num_warps=16)
    return output.unbind()
