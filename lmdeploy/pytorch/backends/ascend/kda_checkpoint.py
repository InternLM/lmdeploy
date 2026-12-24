# Copyright (c) OpenMMLab. All rights reserved.
"""Export exact GLM KDA state at a prefix boundary within one Ascend prefill."""
import torch


def bind_checkpoints(boundaries, plan, capacity):
    """Bind scheduled rows to all reserved local and Store destinations."""
    sources, targets = plan
    if (len(sources) != len(targets) or len(set(targets)) != len(targets)
            or not set(sources).isdisjoint(targets)
            or any(not 0 <= x < capacity for x in (*sources, *targets))):
        raise ValueError('Invalid Ascend checkpoint slot ownership.')
    jobs = {}
    seen = set()
    for row, src, step, offset in boundaries:
        if (src in seen or row in jobs or row < 0 or offset <= 0 or offset % 64
                or step < offset or step % 64):
            raise ValueError('Invalid Ascend checkpoint row or alignment.')
        seen.add(src)
        dest = tuple(d for s, d in zip(sources, targets) if s == src)
        if dest:
            jobs[row] = (offset, step, dest)
    return jobs


def _save_snapshot(raw, conv, recurrent, state, step, targets):
    """The conv ring is indexed by absolute token position, not the chunk offset."""
    ring = recurrent.dim() == 5
    width = 4 if ring else 3
    start = (step - width) % conv.size(1) if ring else 0
    first = min(width, conv.size(1) - start)
    for dst in targets:
        line = conv[dst]
        line.zero_()
        line[start:start + first].copy_(raw[:first])
        if first < width:
            line[:width - first].copy_(raw[first:width])
        if ring:
            recurrent[dst].zero_()
            recurrent[dst, step % recurrent.size(1)].copy_(state[0])
        else:
            recurrent[dst].copy_(state[0])


def checkpoint_prefill(run, tensors, initial, cu, jobs, raw, conv, recurrent):
    """Split only the KDA scan, keeping full FP32 carries and one model forward.

    The public chunk op exposes reduced-precision intermediate states. Its final
    state is FP32. Use the latter at both ends without reprocessing any token.
    """
    if any(i >= len(cu) - 1 for i in jobs):
        raise ValueError('Ascend checkpoint row outside packed batch.')
    outputs, finals = [], []
    for row, (begin, end) in enumerate(zip(cu, cu[1:])):
        carry = initial[row:row + 1]
        if row in jobs:
            offset, step, targets = jobs[row]
            if offset >= end - begin:
                raise ValueError('Internal checkpoint must precede the tail.')
            cut = begin + offset
            out, carry = run(tuple(x[:, begin:cut] for x in tensors), carry, [0, offset])
            outputs.append(out)
            width = 4 if recurrent.dim() == 5 else 3
            _save_snapshot(raw[0, cut - width:cut], conv, recurrent, carry, step, targets)
            begin = cut
        if end > begin:
            out, carry = run(tuple(x[:, begin:end] for x in tensors), carry, [0, end - begin])
            outputs.append(out)
        finals.append(carry)
    return torch.cat(outputs, dim=1), torch.cat(finals, dim=0)
