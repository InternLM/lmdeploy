# Copyright (c) OpenMMLab. All rights reserved.
import time
from array import array
from dataclasses import dataclass, field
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
    SchedulerSequence,
    SchedulerSession,
    UpdateTokenMode,
    _to_ndarray,
)
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

from ..base.sequence import SequenceStrategy

SeqList = list[SchedulerSequence]


class _RepetitionHistory:
    """Incremental membership set for the repetition penalty."""

    # For short outputs, a dense copy is cheaper than building a set.
    MIN_LENGTH = 1024

    def __init__(self, *, includes_prompt: bool = False):
        self.includes_prompt = includes_prompt
        self.seen: set[int] = set()
        self.ids = array('q')

    def append(self, ids: np.ndarray):
        for token in ids.tolist():
            if token not in self.seen:
                self.seen.add(token)
                self.ids.append(token)

    def view(self) -> np.ndarray:
        return np.frombuffer(self.ids, dtype=np.int64)


@dataclass
class SchedulerSequenceDefault(SchedulerSequence):
    repetition_history: _RepetitionHistory | None = field(default=None, init=False, repr=False, compare=False)

    def prompt_and_output_ids(self) -> np.ndarray:
        """Return token membership including previous turns."""
        if self.num_valid_ids < _RepetitionHistory.MIN_LENGTH:
            return self.valid_ids
        if self.repetition_history is None or not self.repetition_history.includes_prompt:
            self.repetition_history = _RepetitionHistory(includes_prompt=True)
            self.repetition_history.append(self.valid_ids)
        return self.repetition_history.view()

    def update_token_ids(self,
                         token_ids: Tensor,
                         multimodals: MultiModalInputs = None,
                         embeddings: list[InputEmbeddings] = None,
                         model_meta: dict[str, Any] = None,
                         mode: UpdateTokenMode = UpdateTokenMode.INPUTS,
                         routed_experts: np.ndarray = None,
                         **kwargs):
        """Update token ids, old token ids will be added to history."""
        # update history image nums
        self._update_embeddings(embeddings)

        # update multimodals
        self._update_multimodals(multimodals)

        token_ids = _to_ndarray(token_ids)

        num_valid = len(token_ids)
        # record cached expert ids
        self.append_routed_experts(routed_experts)

        if mode == UpdateTokenMode.INPUTS:
            self.cached_tokens = 0
            self.prefix_cache.suppress_match_stats = False
            self.prefix_cache.match_start_step = -1
            self.prefix_cache.last_decode_save_step = -1
            self.prefix_cache.decode_store_save_pending = False
            self.input_start_pos = self.num_all_ids
            self.input_end_pos = self.input_start_pos + num_valid
            self.arrive_time = time.perf_counter()
            self.output_start_pos = self.input_end_pos
            self._num_token_ids += num_valid
            self.num_new_tokens = 0
            self.repetition_history = None
        else:
            self._num_history_ids += self._num_token_ids
            num_token_ids = num_valid
            self._num_token_ids = num_token_ids
            self.num_new_tokens += num_token_ids

        self.history_cache.append(token_ids)
        if self.repetition_history is not None:
            self.repetition_history.append(token_ids)
        elif (self.num_new_tokens >= _RepetitionHistory.MIN_LENGTH
              and self.sampling_param.repetition_penalty != 1.0 and not self.sampling_param.repetition_ngram_size):
            self.repetition_history = _RepetitionHistory()
            self.repetition_history.append(self.generated_ids)

        if model_meta is not None:
            self.model_meta = model_meta

        self._update_mrope_pos_ids()

    def set_step(self, step: int):
        """Set step."""
        num_all_ids = self.num_all_ids
        # update step for vlm
        if len(self.history_embeddings) > 0:
            new_step, self._num_history_images, self._num_images = \
                self.history_embeddings.get_step(step)
            assert 0 <= new_step <= step
            step = new_step
        self._num_history_ids = step
        self._num_token_ids = num_all_ids - step
        self.num_ignored_history = min(step, self.num_ignored_history)

        self.model_meta = None

        if self.return_routed_experts:
            # chunk long context might not have all routed experts
            if len(self.all_routed_experts) > step:
                self.all_routed_experts.resize(step)

    def cleanup(self):
        """Setup history meta after sequence stopped or cancelled."""
        self.repetition_history = None


class ARSequenceStrategy(SequenceStrategy):

    def make_sequence(self,
                      seq_id: int,
                      session: 'SchedulerSession',
                      sampling_param: 'SamplingParam' = None,
                      adapter_name: str = None,
                      migration_request: MigrationRequest | None = None,
                      resp_cache: bool = False,
                      preserve_cache: bool = False) -> 'SchedulerSequence':
        """Make sequence."""
        return SchedulerSequenceDefault(
            seq_id=seq_id,
            session=session,
            sampling_param=sampling_param,
            adapter_name=adapter_name,
            migration_request=migration_request,
            resp_cache=resp_cache,
            preserve_cache=preserve_cache,
        )

    def update_running(self, running: SeqList, batched_outputs: BatchedOutputs, model_inputs: 'ModelInputs',
                       delta: 'ModelInputsDelta') -> None:
        """Update running sequences."""
        next_token_ids = batched_outputs.next_token_ids
        stopped = batched_outputs.stopped
        stopped = stopped.tolist()
        model_metas = batched_outputs.model_metas
        if model_metas is None:
            model_metas = [None] * len(running)

        next_token_ids = next_token_ids.numpy()
        if model_inputs is None:
            num_tokens = delta.seq_length.tolist()
            is_decoding = delta.is_decoding
        else:
            num_tokens = [1] * getattr(model_inputs, 'num_decode_requests', 0) + model_inputs.seq_length.tolist()
            is_decoding = model_inputs.is_decoding
        all_routed_experts = [None] * len(num_tokens)
        if batched_outputs.all_routed_experts is not None:
            all_routed_experts = batched_outputs.all_routed_experts.split(num_tokens, dim=0)
            all_routed_experts = [experts.numpy() for experts in all_routed_experts]
        decode_count = (len(running) if is_decoding else getattr(model_inputs, 'num_decode_requests', 0))
        for index, (token, msg, stop, model_meta, routed_experts) in enumerate(zip(
                next_token_ids, running, stopped, model_metas, all_routed_experts)):
            update_mode = UpdateTokenMode.DECODE if index < decode_count else UpdateTokenMode.PREFILL
            if msg.status != MessageStatus.RUNNING:
                continue
            if update_mode == UpdateTokenMode.PREFILL and msg.sampling_param.max_new_tokens == 0:
                msg.update_token_ids(np.empty((0,), dtype=np.int64),
                                     model_meta=model_meta,
                                     mode=UpdateTokenMode.PREFILL,
                                     routed_experts=routed_experts)
                msg.finish()
                continue

            # fill token
            msg.update_token_ids(token, model_meta=model_meta, mode=update_mode, routed_experts=routed_experts)
            if stop:
                msg.finish()
