# Copyright (c) OpenMMLab. All rights reserved.
"""Export exact GLM KDA state at a prefix boundary within one Ascend
prefill."""

import os

import torch

from lmdeploy.pytorch.consts import GLM5_KDA_CONV_STATE, GLM5_KDA_RECURRENT_STATE
from lmdeploy.pytorch.long_context import plan_long_context_chunk


def supports_checkpoints(cache, model):
    """Only GLM with token-major KDA state can write these legacy snapshot
    slots."""
    if (
        os.getenv('LMDEPLOY_ASCEND_KDA_PREFILL_CHECKPOINT') != '1'
        or not cache.enable_prefix_caching
        or cache.enable_replayssm
        or cache.prefill_save_alignment % 64
        or cache.compact_state_capacity is not None
    ):
        return False
    names = {s.name for s in model.state_cache_specs if s.prefix_checkpoint}
    return names == {GLM5_KDA_CONV_STATE, GLM5_KDA_RECURRENT_STATE}


def plan_checkpoints(messages, save_steps):
    """Use the same boundary for local reservations and Store prefix hashes."""
    steps = list(save_steps) if save_steps is not None else [seq.num_valid_ids for seq in messages]
    boundaries = []
    for row, (seq, end) in enumerate(zip(messages, steps)):
        start = seq.num_history_ids
        plan = plan_long_context_chunk(seq, end - start, include_multimodals=False)
        if plan.chunk_end != end:
            raise ValueError('Ascend checkpoint planning disagrees with the scheduled forward end.')
        if start < plan.checkpoint_step < end:
            step = plan.checkpoint_step
            steps[row] = step
            boundaries.append((row, int(seq.logical_state), step, step - start))
    return tuple(steps), tuple(boundaries)


def bind_checkpoints(boundaries, plan, capacity):
    """Bind scheduled rows to all reserved local and Store destinations."""
    sources, targets = plan
    if (
        len(sources) != len(targets)
        or len(set(targets)) != len(targets)
        or not set(sources).isdisjoint(targets)
        or any(not 0 <= x < capacity for x in (*sources, *targets))
    ):
        raise ValueError('Invalid Ascend checkpoint slot ownership.')
    destinations = {}
    for source, target in zip(sources, targets):
        destinations.setdefault(source, []).append(target)
    jobs = {}
    seen = set()
    seen_rows = set()
    for row, src, step, offset in boundaries:
        if (
            not 0 <= src < capacity
            or src in targets
            or src in seen
            or row in seen_rows
            or row < 0
            or offset <= 0
            or offset % 64
            or step < offset
            or step % 64
        ):
            raise ValueError('Invalid Ascend checkpoint row or alignment.')
        seen.add(src)
        seen_rows.add(row)
        if src in destinations:
            jobs[row] = (offset, step, tuple(destinations[src]))
    return jobs


def _save_snapshot(raw, conv, recurrent, state, step, targets):
    """The conv ring is indexed by absolute token position, not the chunk
    offset."""
    ring = recurrent.dim() == 5
    width = 4 if ring else 3
    start = (step - width) % conv.size(1) if ring else 0
    first = min(width, conv.size(1) - start)
    for dst in targets:
        line = conv[dst]
        line.zero_()
        line[start : start + first].copy_(raw[:first])
        if first < width:
            line[: width - first].copy_(raw[first:width])
        if ring:
            recurrent[dst].zero_()
            recurrent[dst, step % recurrent.size(1)].copy_(state[0])
        else:
            recurrent[dst].copy_(state[0])


def checkpoint_prefill(run, tensors, initial, cu, jobs, raw, conv, recurrent):
    """Split only the KDA scan, keeping full FP32 carries and one model
    forward.

    The public chunk op exposes reduced-precision intermediate states. Its final state is FP32. Use the latter at both
    ends without reprocessing any token.
    """
    if any(not 0 <= i < len(cu) - 1 for i in jobs):
        raise ValueError('Ascend checkpoint row outside packed batch.')
    outputs, finals = [], []
    for row, (begin, end) in enumerate(zip(cu, cu[1:])):
        carry = initial[row : row + 1]
        if row in jobs:
            offset, step, targets = jobs[row]
            if offset >= end - begin:
                raise ValueError('Internal checkpoint must precede the tail.')
            cut = begin + offset
            out, carry = run(tuple(x[:, begin:cut] for x in tensors), carry, [0, offset])
            outputs.append(out)
            width = 4 if recurrent.dim() == 5 else 3
            _save_snapshot(raw[0, cut - width : cut], conv, recurrent, carry, step, targets)
            begin = cut
        if end > begin:
            out, carry = run(tuple(x[:, begin:end] for x in tensors), carry, [0, end - begin])
            outputs.append(out)
        finals.append(carry)
    return torch.cat(outputs, dim=1), torch.cat(finals, dim=0)
