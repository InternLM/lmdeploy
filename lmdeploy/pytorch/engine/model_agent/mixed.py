# Copyright (c) OpenMMLab. All rights reserved.
"""One target pass with separate verifier and first-token sampling domains."""
from dataclasses import dataclass

import torch

from ...model_inputs import ModelInputs
from ...strategies.ar.model_inputs import select_prompt_rows
from ...strategies.base.model_agent import ExtraInputs, StoppingCriteria, effective_accepted_lengths


def _join_logprobs(decode, prefill, width):
    if prefill is None:
        return decode

    def join(left, right):
        tail = right.new_full((right.size(0), width, right.size(1)), -1)
        tail[:, 0] = right
        return torch.cat((left, tail.flatten(0, 1)))

    return type(decode)(join(decode.vals, prefill.vals), join(decode.indices, prefill.indices))


@dataclass
class _MixedStepState:
    """Keep rectangular decode state independent of the packed execution
    view."""
    decode_dense: ModelInputs
    decode_exec: ModelInputs
    decode_extra: ExtraInputs
    decode_stopping: StoppingCriteria
    prefill_inputs: ModelInputs
    prefill_extra: ExtraInputs
    prefill_stopping: StoppingCriteria | None

    async def _verify(self, agent, inputs, output, sampling, broadcast):
        from ...strategies.ar_spec.model_agent import ARSpecExtraInputs
        k = inputs.num_decode_seqs
        width = self.decode_dense.max_q_seqlen
        n = self.decode_exec.input_ids.numel()
        logits = output['logits'][0]
        f = sampling.batch_size - k
        if agent.need_output:
            dec = await agent.spec_agent.async_sampling_logits(
                self.decode_exec, self.decode_extra.clone(target_logits=logits[:n]), sampling.select_rows(slice(k)))
            if f:
                final, _ = select_prompt_rows(self.prefill_inputs)
                policy = sampling.select_rows(slice(k, None))
                policy.session_to_cleanup = None
                pre = await agent.spec_agent.async_sampling_logits(
                    final, self.prefill_extra.clone(target_logits=logits[n:]), policy)
                extra = ARSpecExtraInputs(
                    next_token_ids=torch.cat((dec.next_token_ids, pre.next_token_ids)),
                    last_token_indices=torch.cat((dec.last_token_indices, inputs.logits_indices[n:])),
                    output_token_ids=torch.cat((dec.output_token_ids,
                                                torch.nn.functional.pad(pre.output_token_ids,
                                                                        (0, width - 1), value=-1))),
                    num_rejected_tokens=torch.cat((dec.num_rejected_tokens, pre.num_rejected_tokens)),
                    logprobs=_join_logprobs(dec.logprobs, pre.logprobs, width))
            else:
                extra = dec
        else:
            empty = inputs.input_ids.new_empty
            extra = ARSpecExtraInputs(next_token_ids=empty(k + f), last_token_indices=empty(k + f),
                                      output_token_ids=empty((k + f, width)), num_rejected_tokens=empty(k + f))
        def stop_partitions():
            flags, positions, criteria = [], [], []
            for is_decode in (True, False):
                if not is_decode and not f:
                    break
                rows = slice(k) if is_decode else slice(k, None)
                stop = self.decode_stopping if is_decode else self.prefill_stopping
                part = self.decode_dense if is_decode else select_prompt_rows(self.prefill_inputs)[0]
                part_extra = extra.select_rows(rows)
                if not is_decode:
                    part_extra.output_token_ids = part_extra.output_token_ids[:, :1]
                done, pos, updated = stop.step(
                    extra.next_token_ids[rows],
                    sampling.select_rows(rows).stop_words,
                    inputs=part,
                    extra_inputs=part_extra,
                )
                flags.append(done)
                positions.append(pos)
                criteria.append(updated)
            return torch.cat(flags), torch.cat(positions), criteria

        # The existing TP packet carries both the rejection result and the
        # leader's stopping decision. Never commit a provisional acceptance.
        if agent.need_output:
            stopped, extra.stop_pos, criteria = stop_partitions()
        with agent._broadcast_next_token(extra.next_token_ids, extra, enable=broadcast):
            pass
        if not agent.need_output:
            stopped, local_pos, criteria = stop_partitions()
            if extra.stop_pos is None:
                extra.stop_pos = local_pos
        stop_pos = extra.stop_pos
        decode_extra = extra.select_rows(slice(k))
        raw = (width - decode_extra.num_rejected_tokens).clamp_min(0)
        accepted = effective_accepted_lengths(torch.minimum(raw, self.decode_exec.seq_length), stop_pos[:k])
        committed = False
        swa = getattr(agent.cache_config, 'swa_alignment', 0)
        if self.decode_exec.state_offsets is not None:
            if swa:
                committed = agent._commit_swa_decode(self.decode_exec, decode_extra)
                accepted = decode_extra.effective_accepted
                extra.swa_stopped = torch.cat((decode_extra.swa_stopped, stop_pos[k:] >= 0))
            else:
                committed = agent._commit_accepted_state(self.decode_exec, decode_extra, accepted)
        extra.effective_accepted = torch.cat((accepted, accepted.new_ones(f)))
        extra.target_state_committed = committed
        # Old proposal buffers have now been consumed by verification.
        # Draft materialization reads only the accepted physical prefix.
        extra.target_hidden_states = output['hidden_states']
        extra.target_position_ids = output.get('position_ids')
        extra.target_inputs_embeds = output.get('target_inputs_embeds')
        decision = extra
        extra = await agent.spec_agent.async_model_forward(inputs, extra, sampling)
        extra.stop_pos = stop_pos
        extra.effective_accepted = decision.effective_accepted
        extra.swa_stopped = decision.swa_stopped
        extra.target_state_committed = committed
        av = getattr(agent.spec_agent, 'adaptive_verification', None)
        if av is not None and agent.need_output:
            emit, _ = select_prompt_rows(inputs, decode_rows=k)
            av.record_confidences(extra.draft_confidences, emit.state_offsets,
                                  slots_cpu=agent._av_decode_slots_cpu)
        if extra.output_draft_token_ids is None:
            # A proposer-less TP follower participates in the post broadcast.
            extra.output_draft_token_ids = inputs.input_ids.new_empty((k + f, width - 1))
        with agent.spec_agent.post_broadcast(extra, agent.dist_ctx, broadcast):
            pass
        if swa:
            columns = torch.arange(width, device=logits.device)
            mask = columns >= extra.effective_accepted[:, None]
            extra.output_token_ids = extra.output_token_ids.masked_fill(mask, -1)
            if extra.logprobs is not None:
                extra.logprobs.mask_invalid_(mask.flatten())
        return extra.next_token_ids, extra.output_token_ids, extra.logprobs, extra, stopped, stop_pos, criteria

    async def finish(self, agent, inputs, output, sampling, broadcast, routes):
        from .agent import BatchedOutputs
        k = inputs.num_decode_seqs
        layout = inputs.prefill_layout
        spec = agent.spec_agent.is_enabled()
        logits = output['logits'][0]
        stopped, positions = [], []
        if spec:
            anchors, tokens, logprobs, extra, flags, pos, criteria = await self._verify(
                agent, inputs, output, sampling, broadcast)
            stopped.append(flags)
            positions.append(pos)
        else:
            extra = self.decode_extra
            logprobs = None
            if agent.need_output:
                anchors, logprobs, _, extra = await agent.async_sampling_logits(logits, inputs, extra, sampling)
            else:
                anchors = inputs.input_ids.new_empty(sampling.batch_size)
            with agent._broadcast_next_token(anchors, extra, enable=broadcast):
                pass
            if getattr(agent.cache_config, 'swa_alignment', 0):
                agent._commit_swa_decode(self.decode_exec, extra)
            tokens = anchors
            emit_stop = self.decode_stopping
            if layout.final_rows:
                emit_stop = emit_stop.merge(self.prefill_stopping)
            flags, pos, emit_stop = emit_stop.step(anchors, sampling.stop_words, inputs=inputs, extra_inputs=extra)
            stopped.append(flags)
            positions.append(pos)

        # A packed verifier may return fewer physical rows than the host
        # delta's rectangular layout. Restore just that prefix for routing.
        if routes is not None and self.decode_exec.input_ids.numel() != self.decode_dense.input_ids.numel():
            restore = self.decode_extra.verification_layout.restore.flatten()
            routes = torch.cat((routes.index_select(0, restore), routes[self.decode_exec.input_ids.numel():]))
        metas = output.get('model_metas') or [None] * inputs.seq_length.numel()
        agent._save_chunk_metas(inputs, metas[k:])
        # Speculative stopping uses the native width of each partition.
        for is_decode in (True, False):
            if not is_decode and not layout.final_rows:
                break
            rows = slice(k) if is_decode else slice(k, None)
            part = self.decode_dense if is_decode else select_prompt_rows(self.prefill_inputs)[0]
            part_meta = metas[:k] if is_decode else [metas[k + i] for i in layout.final_rows]
            policy = sampling.select_rows(rows)
            if spec:
                stop = criteria[0 if is_decode else 1]
                part_extra = extra.select_rows(rows)
                if not is_decode:
                    part_extra.output_token_ids = part_extra.output_token_ids[:, :1]
            else:
                stop = emit_stop.select_rows(rows)
                part_extra = extra if is_decode else self.prefill_extra
                if not is_decode and getattr(agent.cache_config, 'swa_alignment', 0):
                    part_extra.swa_stopped = flags[rows]
            commit = agent.step_inputs.step_decode if is_decode else agent.step_inputs.merge_prefill
            commit(part, part_extra, stop, policy.get_delta(), anchors[rows], part_meta,
                   agent.agent_strategy.make_extra_outputs(part_extra))

        if agent.need_output:
            return BatchedOutputs(next_token_ids=tokens, stopped=torch.cat(stopped), stop_pos=torch.cat(positions),
                                  logprobs=logprobs, model_metas=metas, all_routed_experts=routes,
                                  target_state_committed=spec and extra.target_state_committed,
                                  spec_state_committed=spec and extra.target_state_committed,
                                  extra_outputs=agent.agent_strategy.make_extra_outputs(extra))
