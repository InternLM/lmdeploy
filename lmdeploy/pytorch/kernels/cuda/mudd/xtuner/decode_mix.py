# Copyright (c) OpenMMLab. All rights reserved.
"""Per-stream Cross-MUDD decode fusion for aligned BF16 sources."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _softmax(scores, static, row, role, S: tl.constexpr):
    logits = ()
    for s in tl.static_range(S):
        offset = role * S + s
        v = tl.load(scores + row * 4 * S + offset).to(tl.float32) + tl.load(static + offset).to(tl.float32)
        logits += (v,)
    maximum = logits[0]
    for s in tl.static_range(1, S):
        maximum = tl.maximum(maximum, logits[s])
    exps = ()
    for s in tl.static_range(S):
        exps += (libdevice.exp(logits[s] - maximum),)
    total = exps[0]
    for s in tl.static_range(1, S):
        total += exps[s]
    probs = ()
    for s in tl.static_range(S):
        probs += (exps[s] / total,)
    return probs


@triton.jit
def _weighted_write(Banks, Streams, gain, post, gate, scores, static, result, rows: tl.constexpr,
                    S: tl.constexpr, BLOCK: tl.constexpr, SHARED: tl.constexpr):
    row = tl.program_id(0)
    role = tl.program_id(1)
    base = row * 4096
    lane = tl.arange(0, BLOCK)
    probs = _softmax(scores, static, row, role, S)
    invs = ()
    cached = ()
    # Reuse each BF16 vector after its source RMS becomes available.
    for s in tl.static_range(S):
        squares = tl.full((BLOCK,), 0, tl.float32)
        for chunk in tl.static_range(4096 // BLOCK):
            vector = tl.load(Banks[s] + base + chunk * BLOCK + lane)
            cached += (vector,)
            values = vector.to(tl.float32)
            squares = tl.fma(values, values, squares)
        invs += (libdevice.rsqrt(tl.sum(squares, 0) / 4096. + 1.e-6),)
    mix = ()
    for chunk in tl.static_range(4096 // BLOCK):
        col = chunk * BLOCK + lane
        scale = tl.load(gain + col).to(tl.float32)
        acc = tl.full((BLOCK,), 0, tl.float32)
        for s in tl.static_range(S):
            x = cached[s * (4096 // BLOCK) + chunk].to(tl.float32)
            normalized = (x * invs[s]) * scale
            acc = tl.fma(normalized, probs[s], acc)
        mix += (acc,)
    squares = tl.full((BLOCK,), 0, tl.float32)
    # The shared-stream reduction visits all chunks in order. The distinct
    # stream reference visits chunks 1 and 0 first for K, V and residual.
    if SHARED:
        squares = tl.fma(mix[0], mix[0], squares)
        squares = tl.fma(mix[1], mix[1], squares)
    else:
        first = tl.where(role == 0, mix[0], mix[1])
        second = tl.where(role == 0, mix[1], mix[0])
        squares = tl.fma(first, first, squares)
        squares = tl.fma(second, second, squares)
    for chunk in tl.static_range(2, 4096 // BLOCK):
        squares = tl.fma(mix[chunk], mix[chunk], squares)
    inv = libdevice.rsqrt(tl.sum(squares, 0) / 4096. + 1.e-6)
    gate_value = libdevice.tanh(tl.load(gate + role).to(tl.float32))
    stream = Streams[0]
    if role == 1:
        stream = Streams[1]
    if role == 2:
        stream = Streams[2]
    if role == 3:
        stream = Streams[3]
    for chunk in tl.static_range(4096 // BLOCK):
        col = chunk * BLOCK + lane
        w = tl.load(post + role * 4096 + col).to(tl.float32)
        old = tl.load(stream + base + col).to(tl.float32)
        y = tl.fma(gate_value, (mix[chunk] * inv) * w, old)
        tl.store(result + (role * rows + row) * 4096 + col, y)


def decode_mix(scores, weights, bank, streams, materialize_projection):
    """Fuse static-logit softmax, normalized source mix, output RMS and gated
    residual writeback."""
    rows, _, sources = scores.shape
    shared = sources == 3 and all(x.data_ptr() == streams[0].data_ptr() and x.stride() == streams[0].stride()
                                  for x in streams[1:])
    block = 512 if shared and materialize_projection else 1024
    gain = weights.source_gain if weights.source_gain is not None else weights.source_norm + 1.0
    post = weights.post_gain if weights.post_gain is not None else weights.post_norm + 1.0
    output = scores.new_empty((4, rows, 4096))
    _weighted_write[(rows, 4)](tuple(x.contiguous() for x in bank), tuple(x.contiguous() for x in streams),
                               gain, post, weights.gate, scores, weights.static_logits, output, rows,
                               sources, block, shared, num_warps=8)
    return output.unbind()
