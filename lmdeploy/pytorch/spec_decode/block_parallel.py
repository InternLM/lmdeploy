# Copyright (c) OpenMMLab. All rights reserved.
"""Phase-local metadata for fixed-width DFlash-family proposals.

The plan is made from the target's existing host metadata exchange, before sampling. Accepted lengths never participate
in a host collective.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..model_inputs import DPMeta, ModelInputs


@dataclass(frozen=True)
class BlockDraftStepPlan:
    """Immutable per-rank batch sizes and query readiness for one DP draft
    step."""

    batches: tuple[int, ...]
    query_ready: tuple[bool, ...]
    global_is_decoding: bool

    @property
    def query_batches(self):
        return self.batches

    @property
    def run_query(self):
        """Return whether any rank needs a query, requiring all ranks to
        participate."""
        return any(self.query_ready)

    @property
    def batch_bound(self):
        """Return the largest local batch used to size the padded query
        bucket."""
        return max(self.batches)


def context_inputs(inputs: ModelInputs) -> ModelInputs:
    """Detach DP metadata for local-only context KV materialization.

    Callers already select local prefill mode (is_decoding=False). Supported materializers only project/write local KV;
    they do not run DP MLP/MoE collectives or the query graph runner. Attention-TP sharding is unchanged. Never inherit
    the verifier's graph-padded counts or mutate its metadata.
    """
    if inputs.dp_meta is None and inputs.ssm_state_meta is None:
        return inputs
    return inputs.clone(dp_meta=None, ssm_state_meta=None, ssm_prefill_meta=None,
                        ssm_source_state_ids=None)


def has_query(inputs: ModelInputs) -> bool:
    """A context-only rank can still be required to run a padded query for
    peers."""
    if (inputs.is_dummy or getattr(inputs, 'seq_logit_length', None) is not None
            or (inputs.is_chunk and not inputs.is_last_chunk)):
        return False
    layout = getattr(inputs, 'prefill_layout', None)
    return layout is None or inputs.is_mixed_batch or bool(layout.final_rows)


def prepare_query(proposer, inputs: ModelInputs, cache_engine) -> ModelInputs:
    """Pad physical query rows, reusing reserved block 0 for discarded rows.

    The target allocator reserves block 0; draft caches reuse its block tables and have no independent request
    allocator. Dummy writes may overlap there, but must not touch real KV/state. Dummy outputs are unspecified and
    discarded. All participants execute the transformer AND head. Scheduler-visible output slicing is performed only
    after the head has finished.
    """
    # Compact identities belong to the target's recurrent state, not the
    # stateless block draft or its differently sized query graph.
    if inputs.ssm_state_meta is not None:
        inputs = inputs.clone(ssm_state_meta=None, ssm_prefill_meta=None, ssm_source_state_ids=None)
    width = inputs.max_q_seqlen
    batch = inputs.seq_length.numel()
    real = batch if has_query(inputs) else 0
    valid = inputs.seq_length.new_full((), real * width, dtype=torch.int32)
    if inputs.dp_meta is None:
        inputs.moe_valid_token_count = valid
        return inputs
    source_meta = inputs.dp_meta
    plan = source_meta.block_plan
    bound = plan.batch_bound if plan else max(source_meta.dp_batches)
    global_decode = plan.global_is_decoding if plan else source_meta.dp_is_decoding
    model = proposer.model
    eager = model.backend_config.eager_mode
    if global_decode and not eager:
        bound = model._get_capture_tokens(bound)
    bound = max(bound, 1)
    assert real <= bound
    cfg = cache_engine.cache_config
    pages_per_row = (width + cfg.kernel_block_size -
                     1) // cfg.kernel_block_size
    device = inputs.input_ids.device
    table_width = max(inputs.block_offsets.size(1), pages_per_row)
    block_offsets = inputs.block_offsets.new_zeros((bound, table_width))
    if real:
        block_offsets[:real, :inputs.block_offsets.
                      size(1)] = inputs.block_offsets

    row_pad = (0, bound - real)
    ids = F.pad(inputs.input_ids.reshape(batch, width)[:real],
                (0, 0, *row_pad), value=proposer.specdecode_config.mask_token_id)
    ids[real:, 0] = 0
    positions = torch.arange(width, device=device).expand(bound, width).clone()
    if real:
        positions[:real] = inputs.target_position_ids.reshape(batch, width)
    ignored_history = inputs.num_ignored_history
    state_offsets = inputs.state_offsets
    adapter_ids = inputs.local_adapter_ids
    meta = DPMeta.build(bound * width,
                        [bound * width] * len(source_meta.dp_batches))
    meta.dp_batches = [bound] * len(source_meta.dp_batches)
    meta.dp_is_decoding = global_decode
    model.get_meta().padding_batch_size = bound
    out = inputs.clone(
        input_ids=ids.reshape(1, -1),
        seq_length=inputs.seq_length.new_full((bound, ), width),
        history_lengths=F.pad(inputs.history_lengths[:real], row_pad),
        block_offsets=block_offsets,
        num_ignored_history=F.pad(ignored_history[:real], row_pad) if ignored_history is not None else None,
        state_offsets=F.pad(state_offsets[:real], row_pad, value=-1) if state_offsets is not None else None,
        local_adapter_ids=F.pad(adapter_ids[:real], row_pad) if adapter_ids is not None else None,
        target_position_ids=positions.reshape(1, -1),
        mrope_pos_ids=None,
        model_metas=None,
        logits_indices=None,
        seq_logit_length=None,
        max_kv_seqlen=max(inputs.max_kv_seqlen if real else 0, width),
        sum_kv_seqlen=(inputs.sum_kv_seqlen if real else 0) +
        (bound - real) * width,
        dp_meta=meta,
        moe_valid_token_count=valid,
    )
    return model.update_inputs(out)
