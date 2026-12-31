# Copyright (c) OpenMMLab. All rights reserved.
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from torch import Tensor

from lmdeploy.pytorch.disagg.conn.protocol import MigrationRequest
from lmdeploy.pytorch.engine.model_agent import BatchedOutputs
from lmdeploy.pytorch.messages import (
    InputEmbeddings,
    MessageStatus,
    MultiModalInputs,
    SamplingParam,
    SchedulerSession,
    UpdateTokenMode,
    _to_ndarray,
)
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

from ..ar.sequence import ARSequenceStrategy, SchedulerSequenceDefault

SeqList = list['SchedulerSequenceARSpec']


@dataclass
class SchedulerSequenceARSpec(SchedulerSequenceDefault):

    def __post_init__(self):
        """Post init."""
        super().__post_init__()
        self._num_valid_ids: int = len(self.history_cache)
        self._recompute_compact_on_resume = False
        self._strategy: ARSpecSequenceStrategy = self._seq_meta.strategy
        # MTP cache identity includes the next token used to complete the
        # draft checkpoint. Other methods retain the configured rewind policy.
        self.prefix_cache.recompute_overlap.recompute_blocks = (
            0 if self._seq_meta.prefix_cache_token_lookahead else self._strategy.recompute_blocks)

    @property
    def num_valid_ids(self):
        return self._num_valid_ids

    @property
    def routed_experts(self) -> np.ndarray:
        if (not self.return_routed_experts) or self.all_routed_experts is None:
            return None

        end = max(0, self.num_valid_ids - 1)
        if 0 < end <= len(self.all_routed_experts):
            return self.all_routed_experts.get_real()[:end]
        return None

    @property
    def generated_ids(self) -> np.ndarray:
        end = self.num_valid_ids
        start = end - self.num_new_tokens
        return self.history_cache[start:end]

    def _update_token_ids_inputs(self, token_ids: np.ndarray):
        """Append tokens."""
        # Discard tentative drafts, but keep the last uncomputed output as input.
        self.history_cache.resize(self.num_valid_ids)
        self.history_mrope_pos_ids.resize(min(len(self.history_mrope_pos_ids), self.num_valid_ids))
        num_tokens = len(token_ids)
        self.input_start_pos = self.num_valid_ids
        self.input_end_pos = self.input_start_pos + num_tokens
        self.output_start_pos = self.input_end_pos
        self._num_valid_ids = self._num_valid_ids + num_tokens
        self._num_token_ids = self.num_valid_ids - self.num_history_ids
        self.num_new_tokens = 0
        self.history_cache.append(token_ids)

    def _update_token_ids_prefill(self, token_ids: np.ndarray, draft_token_ids: np.ndarray,
                                  stop_pos: int = -1, routed_experts: np.ndarray = None):
        """Update token ids for prefill."""
        # back to last valid position
        self.history_cache.resize(self.num_valid_ids)

        num_valid = len(token_ids)
        self.history_cache.append(token_ids)
        self.append_routed_experts(routed_experts)
        self._num_history_ids += self._num_token_ids
        self.num_new_tokens += num_valid
        self._num_valid_ids = self.num_history_ids + num_valid
        self._num_token_ids = num_valid
        if stop_pos == -1:
            # not stopping, add drafted tokens
            self._num_token_ids += len(draft_token_ids)
            self.history_cache.append(draft_token_ids)

    def _update_token_ids_decode(self, token_ids: np.ndarray, draft_token_ids: np.ndarray,
                                 stop_pos: int = -1, routed_experts: np.ndarray = None,
                                 valid_prefix_length: int | None = None):
        """Update token ids for decode."""
        self.history_cache.resize(self.num_valid_ids)
        if stop_pos >= 0:
            token_ids = token_ids[:stop_pos + 1]
        if valid_prefix_length is not None:
            valid_ids = token_ids[:valid_prefix_length]
        else:
            valid = token_ids >= 0
            valid_ids = token_ids[valid]
            if routed_experts is not None:
                routed_experts = routed_experts[:len(valid)][valid]

        num_valid = len(valid_ids)
        self.num_new_tokens += num_valid
        self._num_valid_ids += num_valid
        self._num_history_ids = self.num_valid_ids - 1
        # append the last accepted tokens
        self.history_cache.append(valid_ids)
        # append valid experts
        if routed_experts is not None:
            routed_experts = routed_experts[:num_valid]
            self.append_routed_experts(routed_experts)

        if stop_pos > -1:
            self._num_token_ids = 1
        else:
            # add new draft tokens if not stopped
            self.history_cache.append(draft_token_ids)
            self._num_token_ids = 1 + len(draft_token_ids)

    def update_token_ids(self,
                         token_ids: Tensor,
                         multimodals: MultiModalInputs = None,
                         embeddings: list[InputEmbeddings] = None,
                         model_meta: dict[str, Any] = None,
                         draft_token_ids: Tensor = None,
                         mode: UpdateTokenMode = UpdateTokenMode.INPUTS,
                         routed_experts: np.ndarray = None,
                         stop_pos: int = -1,
                         valid_prefix_length: int | None = None,
                         **kwargs):
        """Update token ids, old token ids will be added to history."""
        # update history image nums
        self._update_embeddings(embeddings)

        # update multimodals
        self._update_multimodals(multimodals)

        self.arrive_time = time.perf_counter()

        token_ids: np.ndarray = _to_ndarray(token_ids)

        if draft_token_ids is not None:
            draft_token_ids = _to_ndarray(draft_token_ids)
        if mode == UpdateTokenMode.INPUTS:
            self.reset_prefill_trace()
            self.cached_tokens = 0
            self.remote_prefill_cached_tokens = None
            self.prefix_cache.suppress_match_stats = False
            self.prefix_cache.match_start_step = -1
            self.prefix_cache.reset_decode_turn(self)
            self._update_token_ids_inputs(token_ids)
            if self._recompute_compact_on_resume:
                self.state.release_paging_resources()
                self._recompute_compact_on_resume = False
        elif mode == UpdateTokenMode.PREFILL:
            self._update_token_ids_prefill(token_ids, draft_token_ids,
                                           stop_pos=stop_pos, routed_experts=routed_experts)
        else:
            self._update_token_ids_decode(token_ids, draft_token_ids, stop_pos=stop_pos,
                                          routed_experts=routed_experts, valid_prefix_length=valid_prefix_length)
        if model_meta is not None:
            self.model_meta = model_meta

        self._update_mrope_pos_ids()

    def set_step(self, step: int):
        """Set step."""
        num_valid_ids = self.num_valid_ids
        # update step for vlm
        if len(self.history_embeddings) > 0:
            new_step, self._num_history_images, self._num_images = \
                self.history_embeddings.get_step(step)
            assert 0 <= new_step <= step
            step = new_step
        self._num_history_ids = step
        self._num_token_ids = num_valid_ids - step
        self.num_ignored_history = min(step, self.num_ignored_history)

        self.history_cache.resize(num_valid_ids)
        # Recompute can restore the last retained output to the input span.
        self._update_mrope_pos_ids()
        self.model_meta = None

        if self.return_routed_experts:
            # chunk long context might not have all routed experts
            if len(self.all_routed_experts) > step:
                self.all_routed_experts.resize(step)

    def cleanup(self):
        """Setup history meta after sequence stopped or cancelled."""
        # truncate history cache to valid ids
        self.history_cache.resize(self.num_valid_ids)
        self._num_history_ids = self.num_valid_ids - 1
        self._num_token_ids = 1


class ARSpecSequenceStrategy(ARSequenceStrategy):

    def __init__(self, recompute_blocks: int = 1, prefill_input_shift: int = 1):
        self.recompute_blocks = recompute_blocks
        self.prefill_input_shift = prefill_input_shift

    def make_sequence(self,
                      seq_id: int,
                      session: 'SchedulerSession',
                      sampling_param: 'SamplingParam' = None,
                      adapter_name: str = None,
                      migration_request: MigrationRequest | None = None,
                      resp_cache: bool = False,
                      preserve_cache: bool = False) -> 'SchedulerSequenceARSpec':
        """Make sequence."""
        return SchedulerSequenceARSpec(seq_id=seq_id,
                                       session=session,
                                       sampling_param=sampling_param,
                                       adapter_name=adapter_name,
                                       migration_request=migration_request,
                                       resp_cache=resp_cache,
                                       preserve_cache=preserve_cache)

    def update_running(self, running: SeqList, batched_outputs: BatchedOutputs, model_inputs: 'ModelInputs',
                       delta: 'ModelInputsDelta', **kwargs) -> None:
        """Update running sequences."""
        next_token_ids = batched_outputs.next_token_ids
        extra_outputs = batched_outputs.extra_outputs
        stopped = batched_outputs.stopped.numpy()
        model_metas = batched_outputs.model_metas
        stop_pos = batched_outputs.stop_pos.numpy()
        inputs = delta if model_inputs is None else model_inputs
        is_decoding = inputs.is_decoding
        all_routed_experts = batched_outputs.all_routed_experts
        if all_routed_experts is not None:
            if is_decoding and next_token_ids.ndim == 2 and all_routed_experts.size(0) == next_token_ids.numel():
                # AV restored the target rows before export. The input lengths
                # still describe the packed verifier, not this result.
                all_routed_experts = all_routed_experts.split(next_token_ids.size(1), dim=0)
            else:
                all_routed_experts = all_routed_experts.split(inputs.seq_length.tolist(), dim=0)

        compact = batched_outputs.ssm_state_access_id is not None
        spec_state_committed = bool(getattr(batched_outputs, 'spec_state_committed', False))
        batch_size = len(running)
        next_token_ids = next_token_ids.view(batch_size, -1).numpy()
        prefix_lengths = None
        if is_decoding:
            # Verify the suffix-padding contract once per batch. A non-prefix
            # row falls back to the original filter for all rows.
            valid = next_token_ids >= 0
            counts = np.count_nonzero(valid, axis=1)
            if not (valid[:, 1:] & ~valid[:, :-1]).any():
                prefix_lengths = counts
        if extra_outputs is None or extra_outputs.draft_token_ids is None:
            draft_token_ids = None
        else:
            draft_token_ids = extra_outputs.draft_token_ids.numpy()
        update_mode = UpdateTokenMode.DECODE if is_decoding else UpdateTokenMode.PREFILL

        for idx, token in enumerate(next_token_ids):
            msg = running[idx]
            stop = stopped[idx]
            if msg.status != MessageStatus.RUNNING:
                continue
            routed_experts = all_routed_experts[idx].numpy() if all_routed_experts is not None else None
            model_meta = model_metas[idx] if model_metas is not None else None
            if (not is_decoding and getattr(model_inputs, 'prefill_layout', None) is not None
                    and msg.sampling_param.max_new_tokens == 0):
                msg.update_token_ids(np.empty(0, dtype=np.int64), model_meta=model_meta,
                                     mode=UpdateTokenMode.PREFILL, stop_pos=0, routed_experts=routed_experts)
                msg.finish()
                continue
            cur_draft_tokens = draft_token_ids[idx] if draft_token_ids is not None else None
            pos = int(stop_pos[idx])
            if (
                (compact or (spec_state_committed and getattr(msg, 'logical_state', -1) >= 0))
                and is_decoding
                and 0 <= pos < counts[idx] - 1
            ):
                # The worker cursor advanced beyond the history retained by the host.
                # Defer eviction until resume so this response and in-flight owners stay intact.
                msg._recompute_compact_on_resume = True
            # fill token
            msg.update_token_ids(token,
                                 draft_token_ids=cur_draft_tokens,
                                 model_meta=model_meta,
                                 mode=update_mode,
                                 routed_experts=routed_experts,
                                 valid_prefix_length=None if prefix_lengths is None else int(prefix_lengths[idx]),
                                 stop_pos=pos)
            if stop:
                msg.finish()
