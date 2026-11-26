# Copyright (c) OpenMMLab. All rights reserved.
"""Register-resident, per-role Self-MUDD mixing for small decode batches."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _mix(history, current, current_ss, scores, bias, source_gain, post_gain, out,
         rows, sources: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    role = tl.program_id(1)
    lane = tl.arange(0, block)
    group = row * 4 + role
    logits = ()
    maximum = -float('inf')
    for i in tl.static_range(sources):
        x = tl.load(scores + group * sources + i).to(tl.float32)
        x += tl.load(bias + role * sources + i).to(tl.float32)
        logits += (x,)
        maximum = tl.maximum(maximum, x)
    exps = ()
    total = 0.
    for i in tl.static_range(sources):
        e = libdevice.exp(logits[i] - maximum)
        exps += (e,)
        total += e
    probs = ()
    for i in tl.static_range(sources):
        prob = exps[i] / total
        probs += (prob,)

    invs = ()
    for i in tl.static_range(sources - 1):
        ss = tl.full((block,), 0, tl.float32)
        for k in tl.static_range(4096 // block):
            val = tl.load(history[i] + row * 4096 + k * block + lane).to(tl.float32)
            ss += val * val
        invs += (libdevice.rsqrt(tl.sum(ss, 0) / 4096. + 1.e-6),)
    invs += (libdevice.rsqrt(tl.load(current_ss + row) / 4096. + 1.e-6),)
    inputs = history + (current,)
    mixtures = ()
    partial = tl.full((block,), 0, tl.float32)
    for k in tl.static_range(4096 // block):
        col = k * block + lane
        addr = row * 4096 + col
        gain = tl.load(source_gain + col).to(tl.float32)
        mixed = tl.full((block,), 0., tl.float32)
        for i in tl.static_range(sources):
            value = tl.load(inputs[i] + addr).to(tl.float32)
            normalized = (value * invs[i]) * gain
            if i == 0:
                first = normalized
            elif i == 1:
                # The reference rounds the second product before the first FMA.
                mixed = tl.fma(first, probs[0], libdevice.mul_rn(normalized, probs[i]))
            else:
                mixed = tl.fma(normalized, probs[i], mixed)
        partial = tl.fma(mixed, mixed, partial)
        if sources == 4:
            # This reference path stores a BF16 mixture, but accumulates its FP32 square.
            mixed = mixed.to(tl.bfloat16).to(tl.float32)
        mixtures += (mixed,)
    inv = libdevice.rsqrt(tl.sum(partial, 0) / 4096. + 1.e-6)
    for k in tl.static_range(4096 // block):
        col = k * block + lane
        addr = row * 4096 + col
        residual = tl.load(current + addr).to(tl.float32)
        gain = tl.load(post_gain + role * 4096 + col).to(tl.float32)
        tl.store(out + role * rows * 4096 + addr, tl.fma(mixtures[k] * inv, gain, residual))


def decode_self_mix(current, history, scores, sums, weights):
    rows = len(current)
    sources = len(history) + 1
    block = 512 if sources == 4 else 1024
    gain = weights.source_gain if weights.source_gain is not None else weights.source_norm + 1.0
    post = weights.post_gain if weights.post_gain is not None else weights.post_norm + 1.0
    output = current.new_empty((4, rows, 4096))
    _mix[(rows, 4)](tuple(x.contiguous() for x in history), current.contiguous(), sums, scores,
                        weights.static_weight, gain, post, output, rows, sources, block, num_warps=8)
    return output.unbind()
