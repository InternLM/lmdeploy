# Copyright (c) OpenMMLab. All rights reserved.
# StepInputs lifecycle in _async_step:
#
# Prefill path:
#   1. reindex(delta)              — shrink batch (finished seqs removed)
#   2. model forward
#   3. merge_prefill(output)       — add prefill result into decode state
#
# Decode path:
#   1. reindex(delta)              — shrink batch
#   2. model forward
#   3. step_decode(output)         — advance to next decode step

from dataclasses import dataclass, field, replace
from typing import Any

import os
import torch
from torch.profiler import record_function

from lmdeploy.pytorch.engine.logits_process import SamplingInputs, SamplingInputsDelta
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

from ..base.model_agent import ExtraInputs, ExtraOutputs, StoppingCriteria
from ..base.step_inputs import StepInputs
from .model_inputs import (get_model_inputs_next_decoding, index_select_model_inputs, merge_model_inputs,
                           select_prefill_model_inputs)


def step_sampling_delta(sampling_delta: SamplingInputsDelta,
                         next_token_ids: torch.Tensor,
                         random_offset_step: int | torch.Tensor = 1) -> SamplingInputsDelta:
    """Advance sampling delta for one decode step."""
    sampling_delta.num_ignore_eos = sampling_delta.num_ignore_eos - 1
    if sampling_delta.random_offsets is not None:
        if _BUNDLED_TAIL:
            # Out-of-place: reindex_sampling_delta may share this tensor with
            # held rows / engine state when the identity fast-path is active;
            # in-place += would corrupt the shared alias.
            sampling_delta.random_offsets = sampling_delta.random_offsets + random_offset_step
        else:
            sampling_delta.random_offsets += random_offset_step
    all_ids = sampling_delta.all_ids
    if all_ids is not None:
        sampling_delta.all_ids = torch.cat([all_ids, next_token_ids[:, None]], 1)
    return sampling_delta


_D3_DUMPED = [0]


def _d3_alloc_dump(tag: str):
    """OOM D3 allocator-stats dump (OOM_ROOTCAUSE_BRIEF_20261224.md).

    Env-gated (NCP_D3_ALLOC_DUMP=1), host-only, first 2 merge calls per
    process: torch.npu.memory_stats() + snapshot-derived largest-free-block
    written to NCP_D3_ALLOC_OUT. No-op (counter check first) otherwise, so
    the merge hot path is untouched without the env var.
    """
    if _D3_DUMPED[0] >= 2:
        return
    if not __import__('os').environ.get('NCP_D3_ALLOC_DUMP'):
        return
    _D3_DUMPED[0] += 1
    try:
        import os
        import json
        stats = torch.npu.memory_stats()
        keep = {k: v for k, v in stats.items()
                if ('allocated_bytes' in k or 'reserved_bytes' in k
                    or 'alloc_retries' in k or 'oom' in k)}
        rec = {
            'tag': tag,
            'call_idx': _D3_DUMPED[0],
            'allocated': torch.npu.memory_allocated(),
            'reserved': torch.npu.memory_reserved(),
            'stats': keep,
        }
        out = os.environ.get('NCP_D3_ALLOC_OUT')
        if out:
            with open(out, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        try:
            snap = torch.npu.memory_snapshot()
            largest_free = 0
            sum_free = 0
            n_seg = 0
            for seg in snap:
                n_seg += 1
                for blk in seg.get('blocks', []):
                    if blk.get('state') == 'FREE':
                        sum_free += blk.get('size', 0)
                        largest_free = max(largest_free, blk.get('size', 0))
            rec2 = {'tag': tag + '_snap', 'n_segments': n_seg,
                    'largest_free_bytes': largest_free,
                    'sum_free_bytes': sum_free}
            if out:
                with open(out, 'a') as f:
                    f.write(json.dumps(rec2) + '\n')
            print(f"[oom_d3_alloc] {tag} alloc={rec['allocated']/1048576:.1f}MiB "
                  f"reserved={rec['reserved']/1048576:.1f}MiB "
                  f"largest_free={largest_free/1048576:.1f}MiB "
                  f"sum_free={sum_free/1048576:.1f}MiB segs={n_seg}", flush=True)
        except Exception as e:  # snapshot API mismatch must never break the run
            if out:
                with open(out, 'a') as f:
                    f.write(json.dumps({'tag': tag + '_snap_err', 'err': str(e)}) + '\n')
            print(f"[oom_d3_alloc] {tag} snapshot unavailable: {e}", flush=True)
    except Exception as e:
        print(f"[oom_d3_alloc] {tag} dump failed: {e}", flush=True)


def merge_sampling_delta(
    sampling_delta: SamplingInputsDelta,
    other: SamplingInputsDelta,
    pad_token_id: int,
) -> SamplingInputsDelta:
    """Merge two sampling deltas by concatenation."""
    _d3_alloc_dump('entry')
    num_ignore_eos = torch.cat([sampling_delta.num_ignore_eos, other.num_ignore_eos], 0)
    random_offsets = torch.cat([sampling_delta.random_offsets, other.random_offsets], 0)

    batch_size = num_ignore_eos.size(0)
    all_ids0 = sampling_delta.all_ids
    all_ids1 = other.all_ids
    if all_ids0 is None and all_ids1 is None:
        all_ids = None
    else:
        # Reindex may leave a [0, old_history_length] tensor. Empty requests
        # must not determine the history width of a newly admitted request.
        max_len0 = all_ids0.size(1) if all_ids0 is not None and all_ids0.size(0) else 0
        max_len1 = all_ids1.size(1) if all_ids1 is not None and all_ids1.size(0) else 0
        max_len = max(max_len0, max_len1)
        if max_len > 100_000 or batch_size > 64:
            # OOM D3 shape guard (OOM_D2_SHAPE_DERIVATION_20261224.md #5):
            # host print only; fires on the abnormal factorizations
            # [2, ~8.8M] / [4096, ~4288] observed 2026-12-24.
            print(f"[oom_shape_guard] batch={batch_size} max_len={max_len} "
                  f"rows0={None if all_ids0 is None else all_ids0.size(0)} w0={max_len0} "
                  f"rows1={None if all_ids1 is None else all_ids1.size(0)} w1={max_len1}",
                  flush=True)
        all_ids = torch.full((batch_size, max_len),
                             pad_token_id,
                             dtype=torch.int64,
                             device=num_ignore_eos.device)
        # Match ARSamplingStrategy: histories are left padded, so appending
        # the next sampled token never inserts padding inside a sequence.
        if max_len0:
            bs0 = all_ids0.size(0)
            all_ids[:bs0, -max_len0:] = all_ids0
        if max_len1:
            bs1 = all_ids1.size(0)
            all_ids[-bs1:, -max_len1:] = all_ids1

    _d3_alloc_dump('post')
    return SamplingInputsDelta(
        num_ignore_eos=num_ignore_eos,
        random_offsets=random_offsets,
        all_ids=all_ids,
    )


def _select_sampling_delta_rows(
    sampling_delta: SamplingInputsDelta,
    indices: list[int],
) -> SamplingInputsDelta:
    """Select row-indexed sampling fields for kept prefill rows."""
    if sampling_delta is None:
        return None

    def select(value):
        if value is None:
            return None
        index = torch.tensor(indices, dtype=torch.long, device=value.device)
        return value[index]

    return SamplingInputsDelta(
        num_ignore_eos=select(sampling_delta.num_ignore_eos),
        random_offsets=select(sampling_delta.random_offsets),
        all_ids=select(sampling_delta.all_ids),
    )


# b32_bundled_tail_cleanup_20261226: AR identity fast-paths (shared helper
# below; consumers never mutate the shared tensors in place).
_BUNDLED_TAIL = os.environ.get('NCP_BUNDLED_TAIL', '1') == '1'


def identity_reindex(delta: ModelInputsDelta, batch_size: int | None = None) -> bool:
    """True when delta.indices is the identity permutation of the full batch.

    Host-side check only (numpy list compare, no device sync); mirrors the
    guard already used in strategies/ar/model_inputs.py, including the
    len(indice_cpu) == len(source batch) condition (a prefix subset such as
    [0, 1] of a 6-row batch is NOT identity -- it must shrink the output).
    """
    indice_cpu = getattr(delta, 'indice_cpu', None)
    if indice_cpu is None:
        return False
    n = len(indice_cpu)
    if batch_size is None or n != batch_size:
        return False
    indices = getattr(delta, 'indices', None)
    if indices is None or getattr(indices, 'ndim', None) != 1 or indices.numel() != n:
        return False
    return all(index == row for row, index in enumerate(indice_cpu))


def reindex_sampling_delta(
    sampling_delta: SamplingInputsDelta,
    delta: ModelInputsDelta,
) -> SamplingInputsDelta:
    """Reindex sampling delta by delta.indices."""
    batch_size = sampling_delta.num_ignore_eos.numel() if sampling_delta.num_ignore_eos is not None else None
    if _BUNDLED_TAIL and identity_reindex(delta, batch_size):
        # Identity reindex: skip the aten::index ops (the 2-D all_ids index
        # alone lowers to 2x Index kernels); consumers never mutate in place
        # (same sharing contract as ARStoppingCriteria.clone()).
        return SamplingInputsDelta(
            num_ignore_eos=sampling_delta.num_ignore_eos,
            random_offsets=sampling_delta.random_offsets,
            all_ids=sampling_delta.all_ids,
        )
    indices = delta.indices
    num_ignore_eos = sampling_delta.num_ignore_eos[indices]
    if sampling_delta.random_offsets is not None:
        random_offsets = sampling_delta.random_offsets[indices]
    else:
        random_offsets = None
    all_ids = sampling_delta.all_ids
    if all_ids is not None:
        all_ids = all_ids[indices]
    return SamplingInputsDelta(
        num_ignore_eos=num_ignore_eos,
        random_offsets=random_offsets,
        all_ids=all_ids,
    )


def _reindex_model_inputs(inputs: ModelInputs, delta: ModelInputsDelta) -> ModelInputs:
    """Reindex model inputs by delta.indices."""
    return index_select_model_inputs(
        inputs=inputs,
        indices=delta.indices,
        indice_cpu=delta.indice_cpu,
        block_offsets=delta.block_offsets,
        max_q_seqlen=delta.max_q_seqlen,
        max_kv_seqlen=delta.max_kv_seqlen,
        sum_kv_seqlen=delta.sum_kv_seqlen,
        num_ignored_history=delta.num_ignored_history,
    )


@dataclass
class ARStepInputs(StepInputs):
    """AR paradigm step inputs."""
    _pad_token_id: int = field(repr=False, default=0)
    _held_rows: tuple | None = field(init=False, default=None, repr=False)

    def prepare_mixed(self, inputs: ModelInputs, stopping_criteria: StoppingCriteria,
                      sampling_inputs: SamplingInputs):
        """Use worker-owned decode tokens/counters; host prefetch is one step
        stale."""
        count = inputs.num_decode_requests
        if self.model_inputs is None or count != len(self.model_inputs.seq_length):
            raise ValueError('Mixed prefill decode count differs from retained worker requests.')
        fresh = sampling_inputs.get_delta()
        fresh = SamplingInputsDelta(
            num_ignore_eos=fresh.num_ignore_eos[count:],
            random_offsets=fresh.random_offsets[count:] if fresh.random_offsets is not None else None,
            all_ids=fresh.all_ids[count:] if fresh.all_ids is not None else None)
        sampling_inputs.update_delta(merge_sampling_delta(self.sampling_delta, fresh, self._pad_token_id))
        stopping_criteria = type(stopping_criteria)(num_appendable_ids=torch.cat([
            self.stopping_criteria.num_appendable_ids, stopping_criteria.num_appendable_ids[count:]]))
        return merge_model_inputs(self.model_inputs, inputs, mixed=True), stopping_criteria

    def finish_mixed(self, inputs: ModelInputs, extra_inputs: ExtraInputs, stopping_criteria: StoppingCriteria,
                     sampling_delta: SamplingInputsDelta, next_token_ids: torch.Tensor, model_metas: Any,
                     extra_outputs: ExtraOutputs):
        """Advance each request once and replace the persistent decode
        batch."""
        self.model_inputs = get_model_inputs_next_decoding(inputs, next_token_ids, max_q_seqlen=1,
                                                          model_metas=model_metas)
        self.extra_inputs = extra_inputs
        self.stopping_criteria = stopping_criteria.clone() if stopping_criteria is not None else None
        self.sampling_delta = step_sampling_delta(sampling_delta, next_token_ids)

    @record_function('StepInputs.merge_prefill')
    def merge_prefill(
        self,
        inputs: ModelInputs,
        extra_inputs: ExtraInputs,
        stopping_criteria: StoppingCriteria,
        sampling_delta: SamplingInputsDelta,
        next_token_ids: torch.Tensor,
        model_metas: Any,
        extra_outputs: ExtraOutputs,
    ):
        """Add prefill result into accumulated decode state."""
        # Host update_running_seqs() keeps only max_new_tokens > 0 requests;
        # scoring-only prefill rows must not enter persistent decode state.
        # Prefill rows have num_new_tokens == 0, so the pre-step criterion
        # (> 0) is the exact host admission mask.
        keep_mask = getattr(stopping_criteria, 'prefill_keep_mask', None)
        if keep_mask is None:
            num_appendable = getattr(stopping_criteria, 'num_appendable_ids', None)
            if num_appendable is not None:
                # _step_postprocess_without_output leaves criteria pre-step.
                keep_mask = num_appendable > 0
        if keep_mask is not None:
            values = keep_mask.reshape(-1).tolist() if isinstance(keep_mask, torch.Tensor) else keep_mask
            keep = [bool(value) for value in values]
            batch_size = int(inputs.seq_length.numel())
            if len(keep) != batch_size:
                raise ValueError(
                    'Prefill keep mask does not match packed prefill rows: '
                    f'{len(keep)} vs {batch_size}')
            if not any(keep):
                return
            if not all(keep):
                keep_cpu = [i for i, item in enumerate(keep) if item]
                inputs = select_prefill_model_inputs(inputs, keep_cpu)
                if model_metas is not None and len(model_metas) == batch_size:
                    model_metas = [model_metas[i] for i in keep_cpu]
                num_appendable = stopping_criteria.num_appendable_ids
                keep_index = torch.tensor(keep_cpu, dtype=torch.long, device=num_appendable.device)
                stopping_criteria = type(stopping_criteria)(
                    num_appendable_ids=num_appendable[keep_index])
                sampling_delta = _select_sampling_delta_rows(sampling_delta, keep_cpu)
                keep_tokens = torch.tensor(keep_cpu, dtype=torch.long, device=next_token_ids.device)
                next_token_ids = next_token_ids[keep_tokens]

        # convert prefill inputs → first decode step
        inputs = get_model_inputs_next_decoding(
            inputs, next_token_ids, max_q_seqlen=1, model_metas=model_metas, ssm_state_cursor=self.ssm_state_cursor)

        # advance sampling state
        stopping_criteria = stopping_criteria.clone()
        sampling_delta = step_sampling_delta(sampling_delta, next_token_ids)

        if self.model_inputs is None:
            self.model_inputs = inputs
            self.extra_inputs = extra_inputs
            self.stopping_criteria = stopping_criteria
            self.sampling_delta = sampling_delta
        else:
            self.model_inputs = merge_model_inputs(self.model_inputs, inputs)
            self.extra_inputs = self.extra_inputs.merge(extra_inputs)
            self.stopping_criteria = self.stopping_criteria.merge(stopping_criteria)
            self.sampling_delta = merge_sampling_delta(
                self.sampling_delta, sampling_delta, self._pad_token_id)

    def reindex(self, delta: ModelInputsDelta):
        """Shrink batch — keep only sequences at delta.indices."""
        if delta.held_indices is not None:
            # Slice from the previous worker batch before compacting it. Request KV
            # and recurrent state remain at their existing slots.
            held = replace(delta, indices=delta.held_indices, indice_cpu=delta.held_indices_cpu,
                           block_offsets=None, num_ignored_history=None)
            info = self.model_inputs.sequence_info
            lengths = [info.history_lengths[i] + 1 for i in held.indice_cpu]
            held.max_kv_seqlen, held.sum_kv_seqlen = max(lengths), sum(lengths)
            self._held_rows = (_reindex_model_inputs(self.model_inputs, held),
                               self.stopping_criteria.update(held), reindex_sampling_delta(self.sampling_delta, held))
        self.model_inputs = _reindex_model_inputs(self.model_inputs, delta)
        # AR has no extra_inputs to reindex
        self.stopping_criteria = self.stopping_criteria.update(delta)
        self.sampling_delta = reindex_sampling_delta(self.sampling_delta, delta)

    @record_function('StepInputs.step_decode')
    def step_decode(
        self,
        model_inputs: ModelInputs,
        extra_inputs: ExtraInputs,
        stopping_criteria: StoppingCriteria,
        sampling_delta: SamplingInputsDelta,
        next_token_ids: torch.Tensor,
        model_metas: Any,
        extra_outputs: ExtraOutputs,
    ):
        """Advance decode state for next step."""
        # advance model state
        model_inputs.is_decoding = True
        model_inputs.model_metas = model_metas
        self.model_inputs = model_inputs.step(next_token_ids, model_inputs.seq_length,
                                              ssm_state_cursor=self.ssm_state_cursor)
        self.extra_inputs = extra_inputs

        # advance sampling state
        self.stopping_criteria = stopping_criteria.clone()
        self.sampling_delta = step_sampling_delta(sampling_delta, next_token_ids)
        if self._held_rows is not None:
            held_inputs, held_stop, held_sampling = self._held_rows
            self.model_inputs = merge_model_inputs(self.model_inputs, held_inputs)
            self.stopping_criteria = self.stopping_criteria.merge(held_stop)
            self.sampling_delta = merge_sampling_delta(self.sampling_delta, held_sampling, self._pad_token_id)
            self._held_rows = None
