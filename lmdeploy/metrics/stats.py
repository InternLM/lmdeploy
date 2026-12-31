# Copyright (c) OpenMMLab. All rights reserved.
# adapted from https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/stats.py

import math
import time
from copy import copy
from dataclasses import dataclass

import numpy as np

from lmdeploy.messages import (
    EngineEvent,
    EngineOutput,
    RequestMetrics,
    ResponseType,
    ScheduleMetrics,
    SchedulerPressure,
)


@dataclass
class SchedulerStats:
    """Stats associated with the scheduler.
    Desc:
        Dataflow: client --> API server --> Engine core

        API server request states (axis view):
        |<──────────────────────────────── total ────────────────────────────────>|
        |<──────────── completed ─────────────>|<────── uncompleted ─────────────>|
        |<─ success ─>|<──────── fail ────────>|<─ routed ─>|<───── waiting ─────>|
                      |<cancel>|<abort>|<error>|

        Engine snapshots count running and waiting sequences, including PD
        receivers. API routed requests also include dispatch and completion
        transitions, so routed need not equal running + waiting at a poll.

    Attributes:
        # API server
        num_total_reqs: the number of all requests received since server start.
        num_succeeded_reqs: the number of successfully completed requests since server start.
        num_cancelled_reqs: the number of cancelled requests since server start.
        num_aborted_reqs: the number of aborted requests since server start.
        num_errored_reqs: the number of requests that end with errors since server start.
        num_api_routed_reqs: checked-out ordinary and PD receive handles.
        num_api_waiting_reqs: requests waiting for an ordinary handle.

        # Engine core
        num_running_reqs: Engine core, currently executing requests.
        num_waiting_reqs: Engine core, requests queued waiting for execution.
        num_pd_queued_reqs: PD receivers waiting for admission; included in waiting.
        num_pd_receiving_reqs: Admitted PD receivers preparing or transferring KV; included in waiting.
        num_pd_ready_reqs: PD receivers with KV ready to resume; included in waiting.
        gpu_cache_usage: Fraction of GPU KV cache utilized (0.0 to 1.0).
        prefix_cache_hit_rate: Prefix caching hit rate.
        external_prefix_cache_hit_rate: Cumulative external reuse rate; None when disabled.
        external_prefix_cache_queries: Cumulative queried tokens after excluding local prefixes.
        external_prefix_cache_hits: Store matches at admission plus successfully received PD tokens.
        external_prefix_cache_loaded_tokens: Cumulative external tokens published after a successful load.
        external_prefix_cache_load_failures: Cumulative failed loads that triggered local fallback.
        external_prefix_cache_save_failures: Cumulative completed saves with at least one failed worker.
    """

    # api server
    num_total_reqs: int = 0
    num_succeeded_reqs: int = 0
    num_cancelled_reqs: int = 0
    num_aborted_reqs: int = 0
    num_errored_reqs: int = 0
    num_api_routed_reqs: int = 0
    num_api_waiting_reqs: int = 0

    # engine core
    num_running_reqs: int = 0
    num_waiting_reqs: int = 0
    num_pd_queued_reqs: int = 0
    num_pd_receiving_reqs: int = 0
    num_pd_ready_reqs: int = 0
    gpu_cache_usage: float = 0.0
    prefix_cache_hit_rate: float = 0.0
    external_prefix_cache_hit_rate: float | None = None
    external_prefix_cache_queries: int = 0
    external_prefix_cache_hits: int = 0
    # Cumulative number of prefix-cache blocks evicted so far (monotonic total;
    # the Prometheus logger exposes its per-poll delta as evicted_blocks_total).
    num_evicted_blocks: int = 0
    external_prefix_cache_loaded_tokens: int = 0
    external_prefix_cache_load_failures: int = 0
    external_prefix_cache_save_failures: int = 0
    scheduler_tick: int = 0
    pressure: SchedulerPressure | None = None

    @property
    def num_failed_reqs(self) -> int:
        return self.num_cancelled_reqs + self.num_aborted_reqs + self.num_errored_reqs

    @property
    def num_completed_reqs(self) -> int:
        return self.num_succeeded_reqs + self.num_failed_reqs

    @property
    def num_uncompleted_reqs(self) -> int:
        return self.num_total_reqs - self.num_completed_reqs

    def __repr__(self):
        return ('SchedulerStats(\n'
                f'  num_total_reqs={self.num_total_reqs},\n'
                f'  num_succeeded_reqs={self.num_succeeded_reqs},\n'
                f'  num_cancelled_reqs={self.num_cancelled_reqs},\n'
                f'  num_aborted_reqs={self.num_aborted_reqs},\n'
                f'  num_errored_reqs={self.num_errored_reqs},\n'
                f'  num_api_routed_reqs={self.num_api_routed_reqs},\n'
                f'  num_api_waiting_reqs={self.num_api_waiting_reqs},\n'
                f'  num_running_reqs={self.num_running_reqs},\n'
                f'  num_waiting_reqs={self.num_waiting_reqs},\n'
                f'  num_pd_queued_reqs={self.num_pd_queued_reqs},\n'
                f'  num_pd_receiving_reqs={self.num_pd_receiving_reqs},\n'
                f'  num_pd_ready_reqs={self.num_pd_ready_reqs},\n'
                f'  gpu_cache_usage={self.gpu_cache_usage:.6f},\n'
                f'  prefix_cache_hit_rate={self.prefix_cache_hit_rate:.6f},\n'
                f'  external_prefix_cache_hit_rate={self.external_prefix_cache_hit_rate},\n'
                f'  external_prefix_cache_queries={self.external_prefix_cache_queries},\n'
                f'  external_prefix_cache_hits={self.external_prefix_cache_hits},\n'
                f'  num_evicted_blocks={self.num_evicted_blocks},\n'
                f'  external_prefix_cache_loaded_tokens={self.external_prefix_cache_loaded_tokens},\n'
                f'  external_prefix_cache_load_failures={self.external_prefix_cache_load_failures},\n'
                f'  external_prefix_cache_save_failures={self.external_prefix_cache_save_failures},\n'
                ')')

    def update_from_schedule_metrics(self, scheduled_metrics: ScheduleMetrics):
        self.scheduler_tick = scheduled_metrics.scheduler_tick
        self.pressure = scheduled_metrics.pressure
        self.num_running_reqs = scheduled_metrics.active_seqs
        self.num_waiting_reqs = scheduled_metrics.waiting_seqs
        self.num_pd_queued_reqs = scheduled_metrics.pd_queued_seqs
        self.num_pd_receiving_reqs = scheduled_metrics.pd_receiving_seqs
        self.num_pd_ready_reqs = scheduled_metrics.pd_ready_seqs
        self.gpu_cache_usage = scheduled_metrics.cache_usage
        self.prefix_cache_hit_rate = scheduled_metrics.prefix_cache_hit_rate
        self.external_prefix_cache_hit_rate = scheduled_metrics.external_prefix_cache_hit_rate
        self.external_prefix_cache_queries = scheduled_metrics.external_prefix_cache_queries
        self.external_prefix_cache_hits = scheduled_metrics.external_prefix_cache_hits
        self.num_evicted_blocks = scheduled_metrics.num_evicted_blocks
        self.external_prefix_cache_loaded_tokens = scheduled_metrics.external_prefix_cache_loaded_tokens
        self.external_prefix_cache_load_failures = scheduled_metrics.external_prefix_cache_load_failures
        self.external_prefix_cache_save_failures = scheduled_metrics.external_prefix_cache_save_failures


class RequestStats:
    """Stats associated with a request."""

    def __init__(self, arrival_time: float = None, prompt_tokens: int = 0):
        """Initialize the stats of a request.

        Args:
            arrival_time (float, optional): The timestamp when the request arrives.
                If not provided, the current time will be used. Defaults to None.
            prompt_tokens (int, optional): The number of tokens in the prompt. Defaults to 0.

        Attributes:
            generation_tokens (int): The number of tokens generated during the request inference.
                It will be updated by IterationStats.update_from_output.
            queued_time (float): Time when the request is put to the inference engine's queue.
                It will be updated according the EngineEvent.
            scheduled_time (float): Time when the request is scheduled to run.
                It will be updated according the EngineEvent.
            first_token_time (float): Time when the first token is generated.
                It will be updated by IterationStats.update_from_output.
            lastest_token_time (float): Time when the latest token is generated.
                It will be updated by IterationStats.update_from_output.
            finish_time (float): Time when the API receives the final response.
                It will be updated by IterationStats.update_from_output.
            finish_reason (ResponseType): The reason why the request finished.
        """
        self.arrival_time = time.time() if arrival_time is None else arrival_time
        self.prompt_tokens = prompt_tokens

        self.generation_tokens: int = 0
        self.cached_tokens: int = 0
        self.pd_import = False
        self.invalid_token_time = False
        self.queued_time: float = 0.0
        self.scheduled_time: float = 0.0
        # A coalesced first output may lack the original first-token boundary.
        self.first_token_time: float = 0.0
        self.lastest_token_time: float = 0.0
        self.finish_time: float = 0.0
        self.finish_reason: ResponseType = None
        self.prefill = None

    def __repr__(self):
        return ('RequestStats(\n'
                f'  arrival_time={self.arrival_time:.6f},\n'
                f'  prompt_tokens={self.prompt_tokens},\n'
                f'  generation_tokens={self.generation_tokens},\n'
                f'  queued_time={self.queued_time:.6f},\n'
                f'  scheduled_time={self.scheduled_time:.6f},\n'
                f'  first_token_time={self.first_token_time:.6f},\n'
                f'  latest_token_time={self.lastest_token_time:.6f},\n'
                ')')

    def update_from_events(self, engine_events: list[EngineEvent]):
        # avoid circular dependency
        from lmdeploy.messages import EventType

        for event in engine_events:
            if event.type == EventType.QUEUED and not self.queued_time:
                self.queued_time = event.timestamp
            elif event.type == EventType.SCHEDULED:
                if self.scheduled_time == 0.0:  # ignore preemptions
                    self.scheduled_time = event.timestamp
            # FIXME: deal with preempted case
            # elif event.type == EventType.PREEMPTED:
            #     self.num_preempted_reqs += 1

    @property
    def e2e_latency(self) -> float:
        """End-to-end latency."""
        return self.finish_time - self.arrival_time

    @property
    def queued_time_interval(self) -> float:
        """Queued interval is from first QUEUED event to first SCHEDULED."""
        return self.scheduled_time - self.queued_time

    @property
    def prefill_time_interval(self) -> float:
        """Prefill interval is from first SCHEDULED to first NEW_TOKEN.

        Any preemptions during prefill is included in the interval.
        """
        return self.first_token_time - self.scheduled_time

    @property
    def decode_time_interval(self) -> float:
        """Decode phase from the first token to the last token.

        Any preemptions during decode are included.
        """
        return self.lastest_token_time - self.first_token_time

    @property
    def token_generation_interval(self) -> float | None:
        """Native first-to-last output interval for a completed request's
        TPOT."""
        if (not self.invalid_token_time and self.generation_tokens > 1
                and 0 < self.first_token_time <= self.lastest_token_time):
            return self.decode_time_interval
        return None

    @property
    def inference_time_interval(self) -> float:
        """Inference interval is from first SCHEDULED to last NEW_TOKEN.

        Any preemptions during prefill or decode are included.
        """
        return self.lastest_token_time - self.scheduled_time


class IterationStats:
    """Stats associated with one token generation iteration of a request."""

    def __init__(self):
        """Initialize the stats of one iteration.

        Attributes:
            iteration_timestamp (float): The timestamp when this iteration finishes.
            new_generation_tokens (int): The number of newly generated tokens in this iteration.
            prompt_tokens (int): The number of prompt tokens processed in this iteration.
            ttft (float | None): Time to First Token (TTFT).
            tpot (float | None): Time per Output Token (TPOT).
            itl (float | None): Iter-Token Latency (ITL).
        """
        self.iteration_timestamp = time.time()
        self.new_generation_tokens = 0
        self.prompt_tokens = 0
        self.ttft: float | None = None
        self.tpot: float | None = None
        self.itl: float | None = None

    def __repr__(self):
        return ('IterationStats(\n'
                f'  iteration_timestamp={self.iteration_timestamp:.6f},\n'
                f'  new_generation_tokens={self.new_generation_tokens},\n'
                f'  prompt_tokens={self.prompt_tokens},\n'
                f'  ttft={self.ttft},\n'
                f'  tpot={self.tpot},\n'
                f'  itl={self.itl},\n'
                ')')

    def _time_since(self, start: float) -> float:
        """Calculate an interval relative to this iteration's timestamp."""
        return self.iteration_timestamp - start

    def update_from_output(self, outputs: EngineOutput, req_stats: RequestStats):
        """Update the iteration statistics.

        Args:
            outputs (EngineOutput): The output from the engine containing information about the current iteration.
            req_stats (RequestStats): The stats of the request, including timestamps and token counts.
        """
        metrics = outputs.req_metrics
        if metrics is None and outputs.status not in (ResponseType.SUCCESS, ResponseType.FINISH):
            # when users visit "/abort_request" endpoint, `req_metrics` might be None
            return

        # The first API read carries the accepted summary once. Keep it
        # through subsequent outputs, including empty terminal responses.
        prefill = getattr(outputs.req_metrics, 'prefill', None)
        if prefill is not None:
            req_stats.prefill = prefill
        new_generation_tokens = len(outputs.token_ids)
        if outputs.status != ResponseType.SUCCESS:
            req_stats.finish_reason = outputs.status
            req_stats.finish_time = self.iteration_timestamp
        timestamp = metrics.token_timestamp if metrics is not None else 0.0
        valid_time = math.isfinite(timestamp) and timestamp > 0
        if new_generation_tokens == 0:
            if outputs.status != ResponseType.SUCCESS and req_stats.generation_tokens == 0:
                # Scoring has no decode phase. Prefer native completion when available.
                completion = timestamp if valid_time else req_stats.finish_time
                req_stats.first_token_time = req_stats.lastest_token_time = completion
                self.prompt_tokens = req_stats.prompt_tokens
            return

        self.new_generation_tokens = new_generation_tokens

        # Compare engine timestamps at both ends. The API receives each
        # output later, so mixing the two stages charges delivery on every step.
        if req_stats.generation_tokens == 0:
            req_stats.invalid_token_time = not valid_time
            first = metrics.first_token_timestamp if metrics is not None else 0.0
            if not first and new_generation_tokens == 1:
                first = timestamp
            # A known first boundary still measures prefill if the last batch lost its timing.
            if math.isfinite(first) and first > 0 and (not valid_time or first <= timestamp):
                req_stats.first_token_time = first
                if new_generation_tokens == 1:
                    timestamp = first
            elif first:
                req_stats.invalid_token_time = True
            self.prompt_tokens = req_stats.prompt_tokens
            self.ttft = self._time_since(req_stats.arrival_time)
        elif valid_time and 0 < req_stats.lastest_token_time <= timestamp:
            self.itl = timestamp - req_stats.lastest_token_time
            self.tpot = self.itl / self.new_generation_tokens
        else:
            req_stats.invalid_token_time = True

        req_stats.lastest_token_time = timestamp
        req_stats.generation_tokens += new_generation_tokens

def format_spec_acceptance_rates(accepted: np.ndarray, verified: np.ndarray) -> str:
    """Leave unverified positions undefined instead of counting rejections."""
    rates = np.divide(accepted, verified, out=np.full(verified.shape, np.nan), where=verified > 0)
    return ', '.join(f'{p:.3f}' for p in rates)


# modify from vllm
@dataclass
class SpeculativeDecodingStats:
    """Speculative decoding stats."""

    num_spec_tokens: int
    num_drafts: int = 0
    num_draft_tokens: int = 0
    num_accepted_tokens: int = 0
    num_accepted_tokens_per_pos: np.ndarray = None
    num_draft_tokens_per_pos: np.ndarray = None

    def __post_init__(self):
        assert self.num_spec_tokens > 0
        self.num_accepted_tokens_per_pos = np.zeros(self.num_spec_tokens)
        self.num_draft_tokens_per_pos = np.zeros(self.num_spec_tokens)

    def update_from_output(self, outputs: EngineOutput):
        """Update from engine output."""
        metrics = outputs.req_metrics
        self._add_history(getattr(metrics, 'spec_history', None))
        self._add_round(getattr(metrics, 'spec_info', None))

    def _add_history(self, history):
        if history is None:
            return
        self.num_drafts += history.num_drafts
        self.num_draft_tokens += history.num_draft_tokens
        self.num_accepted_tokens += history.num_accepted_tokens
        width = history.num_spec_tokens
        self.num_draft_tokens_per_pos[:width] += history.num_draft_tokens_per_pos
        self.num_accepted_tokens_per_pos[:width] += history.num_accepted_tokens_per_pos

    def _add_round(self, info):
        if info:
            self.update_per_draft(info['num_draft_tokens'], info['num_accepted_tokens'],
                                  info.get('num_verified_tokens'))

    @classmethod
    def coalesce(cls, previous: RequestMetrics | None, latest: RequestMetrics | None):
        """Carry earlier drafts forward without changing the latest batch's
        timing or mutating either input."""
        if previous is None or (not previous.spec_info and previous.spec_history is None):
            return latest
        merged = copy(latest) if latest is not None else RequestMetrics()
        # A slow reader can merge arbitrarily many rounds. Bound storage by the widest proposal.
        width = max((previous.spec_info or {}).get('num_draft_tokens', 0),
                    getattr(previous.spec_history, 'num_spec_tokens', 0),
                    getattr(merged.spec_history, 'num_spec_tokens', 0), 1)
        history = cls(width)
        history._add_history(previous.spec_history)
        history._add_round(previous.spec_info)
        history._add_history(merged.spec_history)
        merged.spec_history = history
        return merged

    def update_per_draft(self, num_draft_tokens: int, num_accepted_tokens: int, num_verified_tokens: int | None = None):
        """Count proposals globally and verified prefixes per position."""
        if num_verified_tokens is None:
            num_verified_tokens = num_draft_tokens
        self.num_drafts += 1
        if num_draft_tokens > 0:
            self.num_draft_tokens += num_draft_tokens
            self.num_accepted_tokens += num_accepted_tokens
            self.num_draft_tokens_per_pos[:num_verified_tokens] += 1
            self.num_accepted_tokens_per_pos[:num_accepted_tokens] += 1

    def __repr__(self):
        draft_acceptance_rate = (self.num_accepted_tokens / self.num_draft_tokens *
                                 100 if self.num_draft_tokens > 0 else float('nan'))

        # conventionally, mean acceptance length includes the bonus token
        mean_acceptance_length = 1 + (self.num_accepted_tokens /
                                      self.num_drafts) if self.num_drafts > 0 else float('nan')

        rates_str = format_spec_acceptance_rates(self.num_accepted_tokens_per_pos, self.num_draft_tokens_per_pos)

        return ('SpeculativeDecodingStats('
                f'num_spec_tokens={self.num_spec_tokens}, '
                f'num_drafts={self.num_drafts}, '
                f'num_draft_tokens={self.num_draft_tokens}, '
                f'num_accepted_tokens={self.num_accepted_tokens}, '
                f'draft_acceptance_rate={draft_acceptance_rate:.2f}%, '
                f'mean_acceptance_length={mean_acceptance_length:.2f}, '
                f'per_position_acceptance_rate={rates_str})')
