# Copyright (c) OpenMMLab. All rights reserved.
"""Hopper Self writeback for adjacent Encoder layers, including the next
attention RMS."""
from triton.experimental import gluon
from triton.experimental.gluon import language as tl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout
from triton.experimental.gluon.language.extra import libdevice


@gluon.jit
def _halves(x, width: tl.constexpr):
    pair = tl.permute(tl.reshape(x, (2, width // 2)), (1, 0))
    return tl.split(tl.convert_layout(pair, tl.constexpr(BlockedLayout([4, 2], [32, 1], [16, 1], [1, 0]))))


@gluon.jit
def _inv_rms(x, block: tl.constexpr):
    # Match the producer's grouping before the final across-lane reduction.
    if block == 4096:
        ss = x * x
    else:
        lo, hi = _halves(x, 4096)
        if block == 2048:
            ss = tl.fma(hi, hi, lo * lo)
        else:
            a, b = _halves(lo, 2048)
            c, d = _halves(hi, 2048)
            ss = tl.fma(d, d, tl.fma(c, c, tl.fma(b, b, a * a)))
    if block == 1024:
        ss = tl.convert_layout(ss, tl.constexpr(SliceLayout(0, BlockedLayout([1, 4], [1, 32], [2, 8], [1, 0]))))
    elif block == 2048:
        ss = tl.convert_layout(ss, tl.constexpr(BlockedLayout([4], [32], [16], [0])))
    else:
        ss = tl.convert_layout(ss, tl.constexpr(BlockedLayout([8], [32], [16], [0])))
    return libdevice.rsqrt(tl.sum(ss, 0) / 4096.0 + 1.e-6)


@gluon.jit
def _mix_attention_inputs(history, current, sums, logits, bias, probs, source_gain, post_gain,
                          input_gain, output, rows, sources: tl.constexpr, inputs: tl.constexpr):
    row = tl.program_id(0)
    stream = tl.program_id(1)
    # MLA consumes Q/K and still needs the unnormalized residual.
    role = tl.where(stream == inputs, 3, stream)
    group = (row * 4 + role) * sources
    layout: tl.constexpr = BlockedLayout([8], [32], [16], [0])
    col = tl.arange(0, 4096, layout=tl.constexpr(layout))
    offset = row * 4096 + col
    gain = tl.load(source_gain + col).to(tl.float32)
    x = tl.load(current + offset).to(tl.float32)
    mixed = tl.full((4096,), 0., tl.float32, layout=tl.constexpr(layout))
    for i in tl.static_range(sources):
        if i == sources - 1:
            value = x
            inv = libdevice.rsqrt(tl.load(sums + row) / 4096.0 + 1.e-6)
        else:
            value = tl.load(history[i] + offset).to(tl.float32)
            inv = _inv_rms(value, 1024)
        if sources == 2:
            prob = tl.load(probs + group + i).to(tl.float32)
        else:
            score = tl.load(logits + group + i).to(tl.float32) + tl.load(bias + role * sources + i).to(tl.float32)
            prob = libdevice.exp(score - tl.load(probs + group)) / tl.load(probs + group + 1)
        normalized = (value * inv) * gain
        if i == 0:
            first = normalized
            first_prob = prob
        elif i == 1:
            if sources == 2:
                # Match the packed pair in the Hopper two-source kernel: which product rounds
                # before the FMA alternates between the low and high BF16 lanes.
                even = col % 2 == 0
                left = tl.where(even, normalized, first)
                lp = tl.where(even, prob, first_prob)
                right = tl.where(even, first, normalized)
                rp = tl.where(even, first_prob, prob)
                mixed = tl.fma(left, lp, libdevice.mul_rn(right, rp))
            else:
                mixed = tl.fma(first, first_prob, libdevice.mul_rn(normalized, prob))
        else:
            mixed = tl.fma(normalized, prob, mixed)
    routed = tl.fma(mixed * _inv_rms(mixed, 1024), tl.load(post_gain + role * 4096 + col).to(tl.float32), x)
    if stream < inputs:
        # Preserve the BF16 materialization between Self and the next RMSNorm.
        rounded = routed.to(tl.bfloat16).to(tl.float32)
        inv = _inv_rms(rounded, 4096 if inputs == 3 else 2048)
        routed = (rounded * inv) * tl.load(input_gain + col).to(tl.float32)
    tl.store(output + stream * rows * 4096 + offset, routed)


def mix_attention_inputs(current, history, sums, scores, probabilities, weights, input_norm):
    gain, inputs = input_norm
    rows = len(current)
    output = current.new_empty((inputs + 1, rows, 4096))
    source_gain = weights.source_gain if weights.source_gain is not None else weights.source_norm + 1.
    post_gain = weights.post_gain if weights.post_gain is not None else weights.post_norm + 1.
    _mix_attention_inputs[(rows, inputs + 1)](
        tuple(x.contiguous() for x in history), current.contiguous(), sums, scores, weights.static_weight,
        probabilities, source_gain, post_gain, gain, output, rows, len(history) + 1, inputs, num_warps=16)
    streams = output.unbind()
    if inputs == 2:
        q, k, residual = streams
        return q, k, k, residual
    return streams
