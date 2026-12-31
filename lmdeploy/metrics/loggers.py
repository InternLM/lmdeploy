# Copyright (c) OpenMMLab. All rights reserved.
# adapted from: https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/loggers.py

import math
import time
from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np

from lmdeploy.metrics.stats import (
    IterationStats,
    RequestStats,
    SchedulerStats,
    SpeculativeDecodingStats,
    format_spec_acceptance_rates,
)
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')


class StatLoggerBase(ABC):

    @abstractmethod
    def record_schedule(self, stats: SchedulerStats) -> None:
        ...

    @abstractmethod
    def record_iteration(self, stats: IterationStats) -> None:
        ...

    @abstractmethod
    def record_specdecode(self, stats: SpeculativeDecodingStats) -> None:
        ...

    def log(self):  # noqa
        pass


class LoggingStatLogger(StatLoggerBase):

    def __init__(self, dp_rank: int = 0):
        self.dp_rank = dp_rank
        self._reset(time.perf_counter())
        self.last_scheduler_stats = SchedulerStats()
        self._was_active = False

    def _reset(self, now):
        self.last_log_time = now
        self.total_prompt_tokens = 0
        self.total_generation_tokens = 0
        # spec decode
        self.num_drafts: int = 0
        self.num_draft_tokens: int = 0
        self.num_accepted_tokens: int = 0
        self.num_accepted_tokens_per_pos: np.ndarray = None
        self.num_draft_tokens_per_pos: np.ndarray = None

    def record_schedule(self, stats: SchedulerStats):
        self.last_scheduler_stats = stats

    def record_iteration(self, stats: IterationStats):
        # In the first iteration of a sequence, stats.prompt_tokens is the
        # prompt token number of a sequence. In subsequent iterations,
        # the value is 0. This enables cumulative counting in `total_prompt_tokens`
        self.total_prompt_tokens += stats.prompt_tokens
        self.total_generation_tokens += stats.new_generation_tokens

    def record_specdecode(self, stats: SpeculativeDecodingStats):
        """Record spec decoding stats."""
        if stats.num_drafts <= 0:
            return
        if self.num_accepted_tokens_per_pos is None:
            self.num_accepted_tokens_per_pos = np.zeros(stats.num_spec_tokens)
            self.num_draft_tokens_per_pos = np.zeros(stats.num_spec_tokens)
        self.num_drafts += stats.num_drafts
        self.num_draft_tokens += stats.num_draft_tokens
        self.num_accepted_tokens += stats.num_accepted_tokens
        self.num_accepted_tokens_per_pos += stats.num_accepted_tokens_per_pos
        self.num_draft_tokens_per_pos += stats.num_draft_tokens_per_pos

    def record_finish(self, stats: RequestStats):
        pass

    def get_spec_msg(self):
        """Get spec decoding logging msg."""
        if self.num_drafts == 0:
            return None

        draft_acceptance_rate = (self.num_accepted_tokens / self.num_draft_tokens *
                                 100 if self.num_draft_tokens > 0 else float('nan'))

        # conventionally, mean acceptance length includes the bonus token
        mean_acceptance_length = 1 + (self.num_accepted_tokens / self.num_drafts)

        rates_str = format_spec_acceptance_rates(self.num_accepted_tokens_per_pos, self.num_draft_tokens_per_pos)

        log_msg = ('SpecDecoding metrics: '
                   f'Draft acceptance rate: {draft_acceptance_rate:.2f}%, '
                   f'Mean acceptance length: {mean_acceptance_length:.2f}, '
                   f'Accepted: {self.num_accepted_tokens} tokens, '
                   f'Drafted: {self.num_draft_tokens} tokens, '
                   f'Per-position acceptance rate: {rates_str}')
        return log_msg

    def log(self):
        now = time.perf_counter()

        scheduler_stats = self.last_scheduler_stats
        # Keep stalled requests visible and print one final snapshot on drain.
        is_active = any((self.total_prompt_tokens, self.total_generation_tokens,
                         scheduler_stats.num_uncompleted_reqs, scheduler_stats.num_api_routed_reqs,
                         scheduler_stats.num_running_reqs, scheduler_stats.num_waiting_reqs))
        should_log = is_active or self._was_active
        self._was_active = is_active
        if not should_log:
            self._reset(now)
            return

        # derive log information
        prompt_throughput = self.total_prompt_tokens / (now - self.last_log_time)
        generation_throughput = self.total_generation_tokens / (now - self.last_log_time)
        spec_msg = self.get_spec_msg()

        # format and print
        log_msg = (f"[{datetime.fromtimestamp(time.time()).strftime('%Y-%m-%d %H:%M:%S')} DP{self.dp_rank}] "
                   f'Avg thr (in/out): {prompt_throughput:.1f} / {generation_throughput:.1f} tokens/s, '
                   f'Server (succeeded/failed/routed/waiting): '
                   f'{scheduler_stats.num_succeeded_reqs} / {scheduler_stats.num_failed_reqs} / '
                   f'{scheduler_stats.num_api_routed_reqs} / {scheduler_stats.num_api_waiting_reqs}, '
                   f'Engine (running/waiting): '
                   f'{scheduler_stats.num_running_reqs} / {scheduler_stats.num_waiting_reqs}, '
                   f'KV cache: {scheduler_stats.gpu_cache_usage * 100 :.1f}%, ')

        if (scheduler_stats.num_pd_queued_reqs or scheduler_stats.num_pd_receiving_reqs
                or scheduler_stats.num_pd_ready_reqs):
            log_msg += (f'PD (queued/receiving/ready): {scheduler_stats.num_pd_queued_reqs} / '
                        f'{scheduler_stats.num_pd_receiving_reqs} / {scheduler_stats.num_pd_ready_reqs}, ')

        if scheduler_stats.prefix_cache_hit_rate != 0:
            log_msg += f'Prefix cache hit rate: {scheduler_stats.prefix_cache_hit_rate * 100 :.1f}%, '

        if scheduler_stats.external_prefix_cache_hit_rate is not None:
            log_msg += f'External prefix cache hit rate: {scheduler_stats.external_prefix_cache_hit_rate * 100:.1f}%, '
            log_msg += ('External KV (loaded tokens/load failures/save failures): '
                        f'{scheduler_stats.external_prefix_cache_loaded_tokens} / '
                        f'{scheduler_stats.external_prefix_cache_load_failures} / '
                        f'{scheduler_stats.external_prefix_cache_save_failures}, ')

        if spec_msg is not None:
            log_msg += spec_msg

        logger.info(log_msg)
        self._reset(now)


class PrometheusStatLogger(StatLoggerBase):

    def __init__(self, model_name: str, max_model_len: int, dp_rank: int = 0):
        try:
            import prometheus_client
            prometheus_client.disable_created_metrics()  # disable noisy creation timestamp gauge in prometheus
        except ImportError:
            raise ImportError(
                'To use metrics system , please install prometheus_client by `pip install prometheus_client`')

        self.dp_rank = dp_rank

        # unregister any existing lmdeploy collectors
        for collector in list(prometheus_client.REGISTRY._collector_to_names):
            if hasattr(collector, '_name') and 'lmdeploy' in collector._name:
                prometheus_client.REGISTRY.unregister(collector)

        # config information
        self.info_backend_config = prometheus_client.Info(name='lmdeploy:backend_config',
                                                          documentation='information of backend_config')

        labelnames = ['model_name', 'engine']
        labelvalues = [model_name, str(dp_rank)]

        #
        # Scheduler stats
        #
        self.requests_started = prometheus_client.Counter(
            'lmdeploy:requests_started_total', 'Generation attempts including preprocessing failures.',
            labelnames).labels(*labelvalues)
        finished = prometheus_client.Counter(
            'lmdeploy:requests_finished_total', 'Generation attempts by terminal outcome.',
            labelnames + ['outcome'])
        self.requests_finished = {key: finished.labels(*labelvalues, key)
                                  for key in ('success', 'cancel', 'abort', 'error')}
        self.handle_waiters = prometheus_client.Gauge(
            'lmdeploy:api_handle_waiters', 'Pending ordinary API handle acquisitions.',
            labelnames).labels(*labelvalues)
        self.oldest_handle = prometheus_client.Gauge(
            'lmdeploy:api_handle_oldest_wait_seconds', 'Age of the oldest pending API handle acquisition.',
            labelnames).labels(*labelvalues)
        self.handle_time = prometheus_client.Histogram(
            'lmdeploy:api_handle_wait_seconds', 'Successful ordinary API handle acquisition time.',
            labelnames, buckets=(.0001, .0005, .001, .002, .005, .01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 30,
                                 60, 120, 300, 600, 1800)).labels(*labelvalues)
        self.pd_handle_rejections = prometheus_client.Counter(
            'lmdeploy:pd_handle_rejections_total', 'PD requests rejected before admission due to handle limit.',
            labelnames).labels(*labelvalues)
        self.metrics_queue_depth = prometheus_client.Gauge(
            'lmdeploy:metrics_queue_depth', 'Pending output batches for telemetry.',
            labelnames).labels(*labelvalues)
        failures = prometheus_client.Counter(
            'lmdeploy:metrics_update_failures_total', 'Failed metrics updates.', labelnames + ['stage'])
        self.metrics_failures = {stage: failures.labels(*labelvalues, stage) for stage in ('schedule', 'output')}
        self.serving = prometheus_client.Gauge(
            'lmdeploy:serving', 'Worker is neither sleeping nor draining.', labelnames).labels(*labelvalues)
        self.gauge_scheduler_last_update = prometheus_client.Gauge(
            name='lmdeploy:scheduler_last_update_timestamp_seconds',
            documentation='Unix timestamp of the last scheduler metrics update; zero until the first update.',
            labelnames=labelnames).labels(*labelvalues)
        self.gauge_scheduler_succeeded = prometheus_client.Gauge(name='lmdeploy:num_requests_succeeded',
                                                                 documentation='Number of current succeeded requests.',
                                                                 labelnames=labelnames).labels(*labelvalues)

        self.gauge_scheduler_failed = prometheus_client.Gauge(name='lmdeploy:num_requests_failed',
                                                              documentation='Number of current failed requests.',
                                                              labelnames=labelnames).labels(*labelvalues)

        self.gauge_scheduler_api_routed = prometheus_client.Gauge(
            name='lmdeploy:num_api_requests_routed',
            documentation='Number of checked-out ordinary and PD receive handles.',
            labelnames=labelnames).labels(*labelvalues)

        self.gauge_scheduler_api_waiting = prometheus_client.Gauge(
            name='lmdeploy:num_api_requests_waiting',
            documentation='Number of requests waiting for free request handles.',
            labelnames=labelnames).labels(*labelvalues)

        self.gauge_scheduler_running = prometheus_client.Gauge(
            name='lmdeploy:num_requests_running',
            documentation='Number of requests in model execution batches.',
            labelnames=labelnames).labels(*labelvalues)

        self.gauge_scheduler_waiting = prometheus_client.Gauge(
            name='lmdeploy:num_requests_waiting',
            documentation='Number of requests waiting to be processed.',
            labelnames=labelnames).labels(*labelvalues)

        self.gauge_pd_queued = prometheus_client.Gauge(
            name='lmdeploy:num_pd_requests_queued',
            documentation='PD receivers waiting for admission; included in num_requests_waiting.',
            labelnames=labelnames).labels(*labelvalues)
        self.gauge_pd_receiving = prometheus_client.Gauge(
            name='lmdeploy:num_pd_requests_receiving',
            documentation='Admitted PD receivers preparing or transferring KV; included in num_requests_waiting.',
            labelnames=labelnames).labels(*labelvalues)
        self.gauge_pd_ready = prometheus_client.Gauge(
            name='lmdeploy:num_pd_requests_ready',
            documentation='PD receivers with KV ready to resume; included in num_requests_waiting.',
            labelnames=labelnames).labels(*labelvalues)

        #
        # GPU cache
        #
        self.gauge_gpu_cache_usage = prometheus_client.Gauge(
            name='lmdeploy:gpu_cache_usage_perc',
            documentation='GPU KV-cache usage. 1 means 100 percent usage.',
            labelnames=labelnames).labels(*labelvalues)

        self.gauge_kv_blocks = prometheus_client.Gauge(
            'lmdeploy:kv_cache_blocks', 'GPU KV blocks by accounting method, excluding reserved blocks.',
            labelnames + ['kind'])
        self.gauge_oldest_wait = prometheus_client.Gauge(
            'lmdeploy:oldest_waiting_seconds', 'Age of the oldest ordinary scheduler queue entry.', labelnames)
        self.gauge_pd_oldest = prometheus_client.Gauge(
            'lmdeploy:pd_oldest_request_seconds', 'Longest current stay in each Decode KV receive stage.',
            labelnames + ['stage'])
        self.gauge_last_progress = prometheus_client.Gauge(
            'lmdeploy:scheduler_last_progress_timestamp_seconds',
            'First scheduler snapshot or last observed dispatch tick change.', labelnames).labels(*labelvalues)
        self.counter_preemptions = prometheus_client.Counter(
            'lmdeploy:preemptions_total', 'Sequences returned to the queue by scheduler preemption.', labelnames)
        self._pressure_labels = labelvalues
        self._scheduler_id = None
        self._last_tick = None
        self._last_preemptions = 0

        self.gauge_prefix_cache_hit_rate = prometheus_client.Gauge(
            name='lmdeploy:prefix_cache_hit_rate',
            documentation='Prefix-cache hit rate. 1 means 100 percent of queried prefix tokens hit.',
            labelnames=labelnames).labels(*labelvalues)

        self.gauge_external_prefix_cache_hit_rate = prometheus_client.Gauge(
            name='lmdeploy:external_prefix_cache_hit_rate',
            documentation='Cumulative external prefix-cache hit rate. Queries exclude locally reused tokens.',
            labelnames=labelnames).labels(*labelvalues)
        self.counter_external_prefix_cache_queries = prometheus_client.Counter(
            name='lmdeploy:external_prefix_cache_queries',
            documentation='External prefix-cache queries, in tokens, excluding locally reused prefixes.',
            labelnames=labelnames).labels(*labelvalues)
        self.counter_external_prefix_cache_hits = prometheus_client.Counter(
            name='lmdeploy:external_prefix_cache_hits',
            documentation='External prefix-cache hits, in tokens: admitted Store matches and completed PD receives.',
            labelnames=labelnames).labels(*labelvalues)
        self.counter_external_prefix_cache_loaded_tokens = prometheus_client.Counter(
            name='lmdeploy:external_prefix_cache_loaded_tokens',
            documentation='External KV tokens published after a successful load on all workers.',
            labelnames=labelnames).labels(*labelvalues)
        self.counter_external_prefix_cache_load_failures = prometheus_client.Counter(
            name='lmdeploy:external_prefix_cache_load_failures',
            documentation='External KV load operations that failed and triggered local fallback.',
            labelnames=labelnames).labels(*labelvalues)
        self.counter_external_prefix_cache_save_failures = prometheus_client.Counter(
            name='lmdeploy:external_prefix_cache_save_failures',
            documentation='Completed external KV save operations that failed on at least one worker.',
            labelnames=labelnames).labels(*labelvalues)
        self._external_prefix_cache_counters = (
            self.counter_external_prefix_cache_queries,
            self.counter_external_prefix_cache_hits,
            self.counter_external_prefix_cache_loaded_tokens,
            self.counter_external_prefix_cache_load_failures,
            self.counter_external_prefix_cache_save_failures,
        )
        self._last_external_prefix_cache_counts = (0,) * len(self._external_prefix_cache_counters)

        #
        # Counters
        #
        self.counter_prompt_tokens = prometheus_client.Counter(name='lmdeploy:prompt_tokens_total',
                                                               documentation='Number of prefill tokens processed.',
                                                               labelnames=labelnames).labels(*labelvalues)

        self.counter_generation_tokens = prometheus_client.Counter(
            name='lmdeploy:generation_tokens_total',
            documentation='Number of generation tokens processed.',
            labelnames=labelnames).labels(*labelvalues)

        # Speculative decoding counters. Acceptance rate and mean acceptance
        # length are derived in PromQL from these raw counters.
        #   rate(accepted_tokens) / rate(draft_tokens)
        #   1 + rate(accepted_tokens) / rate(drafts)
        self.counter_spec_decode_num_drafts = prometheus_client.Counter(
            name='lmdeploy:spec_decode_num_drafts_total',
            documentation='Number of speculative decoding request steps, including steps with zero verified drafts.',
            labelnames=labelnames).labels(*labelvalues)

        self.counter_spec_decode_num_draft_tokens = prometheus_client.Counter(
            name='lmdeploy:spec_decode_num_draft_tokens_total',
            documentation='Number of proposed draft tokens, including positions skipped by verification.',
            labelnames=labelnames).labels(*labelvalues)

        self.counter_spec_decode_num_accepted_tokens = prometheus_client.Counter(
            name='lmdeploy:spec_decode_num_accepted_tokens_total',
            documentation='Number of speculative decoding accepted tokens.',
            labelnames=labelnames).labels(*labelvalues)

        self.counter_spec_decode_num_accepted_tokens_per_pos_base = prometheus_client.Counter(
            name='lmdeploy:spec_decode_num_accepted_tokens_per_pos_total',
            documentation='Number of accepted speculative decoding tokens per draft position.',
            labelnames=labelnames + ['position'])
        self.counter_spec_decode_num_accepted_tokens_per_pos: dict[int, prometheus_client.Counter] = {}
        self.counter_spec_decode_num_draft_tokens_per_pos_base = prometheus_client.Counter(
            name='lmdeploy:spec_decode_num_draft_tokens_per_pos_total',
            documentation='Number of verified draft tokens per position.',
            labelnames=labelnames + ['position'])
        self.counter_spec_decode_num_draft_tokens_per_pos: dict[int, prometheus_client.Counter] = {}
        self.labelvalues = labelvalues

        self.gauge_spec_decode_mean_accept_rate = prometheus_client.Gauge(
            name='lmdeploy:spec_decode_mean_accept_rate',
            documentation='Mean speculative decoding acceptance rate. 1 means 100 percent accepted.',
            labelnames=labelnames).labels(*labelvalues)

        self.gauge_spec_decode_mean_accept_length = prometheus_client.Gauge(
            name='lmdeploy:spec_decode_mean_accept_length',
            documentation='Mean speculative decoding acceptance length, including the bonus token.',
            labelnames=labelnames).labels(*labelvalues)

        self.gauge_spec_decode_per_position_accept_rate_base = prometheus_client.Gauge(
            name='lmdeploy:spec_decode_per_position_accept_rate',
            documentation='Speculative decoding acceptance rate per draft position. 1 means 100 percent accepted.',
            labelnames=labelnames + ['position'])
        self.gauge_spec_decode_per_position_accept_rate: dict[int, prometheus_client.Gauge] = {}

        from lmdeploy.messages import ResponseType
        self.counter_request_success: dict[ResponseType, prometheus_client.Counter] = {}
        counter_request_success_base = prometheus_client.Counter(
            name='lmdeploy:request_success_total',
            documentation='Count of successfully processed requests.',
            labelnames=labelnames + ['finished_reason'])
        for reason in ResponseType:
            self.counter_request_success[reason] = counter_request_success_base.labels(*(labelvalues + [str(reason)]))

        #
        # Histograms of counts
        #
        self.histogram_num_prompt_tokens_request = \
            prometheus_client.Histogram(
                name='lmdeploy:request_prompt_tokens',
                documentation='Number of prefill tokens processed.',
                buckets=build_1_2_5_buckets(max_model_len),
                labelnames=labelnames).labels(*labelvalues)

        self.histogram_num_generation_tokens_request = \
            prometheus_client.Histogram(
                name='lmdeploy:request_generation_tokens',
                documentation='Number of generation tokens processed.',
                buckets=build_1_2_5_buckets(max_model_len),
                labelnames=labelnames).labels(*labelvalues)

        self.histogram_num_cached_tokens_request = \
            prometheus_client.Histogram(
                name='lmdeploy:request_cached_tokens',
                documentation='Number of prefix-cached input tokens per request.',
                buckets=build_1_2_5_buckets(max_model_len),
                labelnames=labelnames).labels(*labelvalues)

        self.histogram_cache_hit_ratio_request = \
            prometheus_client.Histogram(
                name='lmdeploy:request_cache_hit_ratio',
                documentation='Prefix cache hit ratio (cached_tokens / prompt_tokens) per request.',
                buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                labelnames=labelnames).labels(*labelvalues)

        self.counter_cached_tokens_total = \
            prometheus_client.Counter(
                name='lmdeploy:cached_tokens_total',
                documentation='Total prefix-cached input tokens served.',
                labelnames=labelnames).labels(*labelvalues)

        self.counter_evicted_blocks_total = \
            prometheus_client.Counter(
                name='lmdeploy:evicted_blocks_total',
                documentation='Total prefix-cache blocks evicted.',
                labelnames=labelnames).labels(*labelvalues)
        # schedule_metrics polls the cumulative eviction total, so track the
        # last seen value and inc the counter only by the delta to avoid
        # double-counting across polls.
        self._last_num_evicted_blocks = 0
        sources = prometheus_client.Counter(
            'lmdeploy:prompt_tokens_by_source_total', 'Completed prompt tokens by source at initial dispatch.',
            labelnames + ['source'])
        self.prompt_sources = {source: sources.labels(*labelvalues, source)
                               for source in ('local', 'external', 'uncached')}
        self.prefill_computed = prometheus_client.Counter(
            'lmdeploy:prefill_computed_tokens_total', 'Positions executed through initial prefill acceptance.',
            labelnames).labels(*labelvalues)
        self.prefill_recomputed = prometheus_client.Counter(
            'lmdeploy:prefill_recomputed_tokens_total', 'Positions repeated before initial prefill acceptance.',
            labelnames).labels(*labelvalues)

        self.histogram_iteration_tokens = \
            prometheus_client.Histogram(
                name='lmdeploy:iteration_tokens_total',
                documentation='Histogram of number of tokens per engine_step.',
                buckets=[
                    1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
                    16384
                ],
                labelnames=labelnames).labels(*labelvalues)

        #
        # Histogram of timing intervals
        #
        self.histogram_time_to_first_token = \
            prometheus_client.Histogram(
                name='lmdeploy:time_to_first_token_seconds',
                documentation='Histogram of time to first token in seconds.',
                buckets=[
                    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5,
                    0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0,
                    640.0, 2560.0
                ],
                labelnames=labelnames).labels(*labelvalues)

        self.histogram_time_per_output_token = \
            prometheus_client.Histogram(
                name='lmdeploy:time_per_output_token_seconds',
                documentation='Seconds per new token per non-first output, weighted equally per output.',
                buckets=[
                    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                    0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0
                ],
                labelnames=labelnames).labels(*labelvalues)

        self.histogram_iter_token_latency = \
            prometheus_client.Histogram(
                name='lmdeploy:iter_token_latency',
                documentation='Seconds between consecutive nonempty engine outputs of a request.',
                buckets=[
                    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                    0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0
                ],
                labelnames=labelnames).labels(*labelvalues)

        self.histogram_request_tpot = prometheus_client.Histogram(
            name='lmdeploy:request_tpot_seconds',
            documentation='First-to-last engine output seconds per token after the first, once per completed request.',
            buckets=[0.001, 0.002, 0.004, 0.006, 0.008, 0.009, 0.010, 0.011, 0.012, 0.013, 0.014, 0.015,
                     0.016, 0.018, 0.020, 0.025, 0.030, 0.040, 0.050, 0.075, 0.1, 0.2, 0.5, 1., 2., 5., 10., 30., 80.],
            labelnames=labelnames).labels(*labelvalues)
        # Count both sides on exactly the same eligible requests. In particular,
        # scoring-only requests must not subtract a token from the denominator.
        self.counter_tpot_seconds = prometheus_client.Counter(
            name='lmdeploy:request_tpot_decode_seconds_total',
            documentation='Total native first-to-last seconds for requests with measurable TPOT.',
            labelnames=labelnames).labels(*labelvalues)
        self.counter_tpot_tokens = prometheus_client.Counter(
            name='lmdeploy:request_tpot_tokens_total',
            documentation='Generated tokens after the first for requests with measurable TPOT.',
            labelnames=labelnames).labels(*labelvalues)

        request_latency_buckets = [
            0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0,
            960.0, 1920.0, 7680.0
        ]
        self.histogram_e2e_time_request = \
            prometheus_client.Histogram(
                name='lmdeploy:e2e_request_latency_seconds',
                documentation='Histogram of e2e request latency in seconds.',
                buckets=request_latency_buckets,
                labelnames=labelnames).labels(*labelvalues)
        self.invalid_timing = prometheus_client.Counter(
            'lmdeploy:request_timing_invalid_total', 'Omitted timing samples by phase and reason.',
            labelnames + ['phase', 'reason'])
        self.skipped_tpot = prometheus_client.Counter(
            'lmdeploy:request_tpot_skipped_total', 'Completed requests without a measurable native TPOT.',
            labelnames + ['reason'])
        # Publish zeros before the first event so a single skipped sample is visible to increase().
        for phase in ('e2e', 'queue', 'prefill', 'inference', 'decode'):
            for reason in ('missing', 'reversed', 'nonfinite'):
                self.invalid_timing.labels(*labelvalues, phase, reason)
        self.invalid_timing.labels(*labelvalues, 'ttft', 'invalid')
        for reason in ('too_short', 'invalid_time', 'missing_boundary'):
            self.skipped_tpot.labels(*labelvalues, reason)

        self.histogram_queue_time_request = \
            prometheus_client.Histogram(
                name='lmdeploy:request_queue_time_seconds',
                documentation='Histogram of time spent in WAITING phase for request.',
                buckets=[.001, .002, .005, .01, .02, .05, .1, .2, *request_latency_buckets],
                labelnames=labelnames).labels(*labelvalues)
        self.histogram_inference_time_request = \
            prometheus_client.Histogram(
                name='lmdeploy:request_inference_time_seconds',
                documentation='Request inference time from first scheduling to the last generated token.',
                buckets=request_latency_buckets,
                labelnames=labelnames).labels(*labelvalues)
        self.histogram_prefill_time_request = \
            prometheus_client.Histogram(
                name='lmdeploy:request_prefill_time_seconds',
                documentation='Histogram of time spent in PREFILL phase for request.',
                buckets=request_latency_buckets,
                labelnames=labelnames).labels(*labelvalues)
        self.histogram_decode_time_request = \
            prometheus_client.Histogram(
                name='lmdeploy:request_decode_time_seconds',
                documentation='Request decode time from the first to the last generated token.',
                buckets=request_latency_buckets,
                labelnames=labelnames).labels(*labelvalues)

    def record_schedule(self, stats: SchedulerStats) -> None:
        """Report schedule metrics to prometheus."""
        pressure = stats.pressure
        if pressure is not None:
            # A replacement scheduler may already have higher totals on the first poll.
            # Keep its identity internal so restarts never create new Prometheus series.
            restarted = pressure.scheduler_id != self._scheduler_id
            if pressure.scheduler_id is None and self._last_tick is not None:
                restarted = stats.scheduler_tick < self._last_tick
            if restarted:
                self._last_tick = None
                self._last_preemptions = self._last_num_evicted_blocks = 0
                self._last_external_prefix_cache_counts = (0,) * len(self._external_prefix_cache_counters)
            self._scheduler_id = pressure.scheduler_id
        self.gauge_scheduler_succeeded.set(stats.num_succeeded_reqs)
        self.gauge_scheduler_failed.set(stats.num_failed_reqs)
        self.gauge_scheduler_running.set(stats.num_running_reqs)
        self.gauge_scheduler_waiting.set(stats.num_waiting_reqs)
        self.gauge_pd_queued.set(stats.num_pd_queued_reqs)
        self.gauge_pd_receiving.set(stats.num_pd_receiving_reqs)
        self.gauge_pd_ready.set(stats.num_pd_ready_reqs)
        self.gauge_gpu_cache_usage.set(stats.gpu_cache_usage)
        self.gauge_prefix_cache_hit_rate.set(stats.prefix_cache_hit_rate)
        if stats.external_prefix_cache_hit_rate is not None:
            self.gauge_external_prefix_cache_hit_rate.set(stats.external_prefix_cache_hit_rate)
            counts = (
                stats.external_prefix_cache_queries,
                stats.external_prefix_cache_hits,
                stats.external_prefix_cache_loaded_tokens,
                stats.external_prefix_cache_load_failures,
                stats.external_prefix_cache_save_failures,
            )
            last_counts = self._last_external_prefix_cache_counts
            # Schedule metrics are cumulative snapshots, also read by health
            # probes. Repeated polls must not increment these counters again.
            # If the engine restarts, its new totals begin another counter epoch.
            if any(count < last for count, last in zip(counts, last_counts, strict=True)):
                last_counts = (0,) * len(counts)
            for counter, count, last in zip(self._external_prefix_cache_counters, counts, last_counts, strict=True):
                counter.inc(count - last)
            self._last_external_prefix_cache_counts = counts
        now = time.time()
        if pressure is not None:
            labels = self._pressure_labels
            for kind in ('capacity', 'allocated', 'used'):
                self.gauge_kv_blocks.labels(*labels, kind).set(getattr(pressure, kind))
            self.gauge_oldest_wait.labels(*labels).set(pressure.oldest_waiting_seconds)
            if pressure.pd_stage_ages is not None:
                for stage, age in pressure.pd_stage_ages.items():
                    self.gauge_pd_oldest.labels(*labels, stage).set(age)
            delta = pressure.preemptions - self._last_preemptions
            self.counter_preemptions.labels(*labels).inc(delta if delta >= 0 else pressure.preemptions)
            self._last_preemptions = pressure.preemptions
        # A restarted engine can expose a smaller total while the API stays up.
        delta = stats.num_evicted_blocks - self._last_num_evicted_blocks
        self.counter_evicted_blocks_total.inc(delta if delta >= 0 else stats.num_evicted_blocks)
        self._last_num_evicted_blocks = stats.num_evicted_blocks
        if self._last_tick != stats.scheduler_tick:
            self.gauge_last_progress.set(now)
            self._last_tick = stats.scheduler_tick
        self.gauge_scheduler_last_update.set(now)

    def record_iteration(self, stats: IterationStats) -> None:
        """Report token-related metrics to prometheus."""

        self.counter_prompt_tokens.inc(stats.prompt_tokens)
        self.counter_generation_tokens.inc(stats.new_generation_tokens)
        self.histogram_iteration_tokens.observe(stats.prompt_tokens + stats.new_generation_tokens)

        if stats.ttft is not None:
            if math.isfinite(stats.ttft) and stats.ttft >= 0:
                self.histogram_time_to_first_token.observe(stats.ttft)
            else:
                self.invalid_timing.labels(*self.labelvalues, 'ttft', 'invalid').inc()

        if stats.tpot is not None:
            self.histogram_time_per_output_token.observe(stats.tpot)

        if stats.itl is not None:
            self.histogram_iter_token_latency.observe(stats.itl)

    def _observe_interval(self, histogram, phase, start, end):
        if not math.isfinite(start) or not math.isfinite(end):
            reason = 'nonfinite'
        elif start <= 0 or end <= 0:
            reason = 'missing'
        elif end < start:
            reason = 'reversed'
        else:
            histogram.observe(end - start)
            return
        self.invalid_timing.labels(*self.labelvalues, phase, reason).inc()

    def record_finish(self, stats: RequestStats) -> None:
        """Report completed requests and independently validate each phase."""
        self.counter_request_success[stats.finish_reason].inc()
        self._observe_interval(self.histogram_e2e_time_request, 'e2e', stats.arrival_time, stats.finish_time)
        # An imported prompt bypasses local prefill admission, even if replay later emits SCHEDULED.
        if not stats.pd_import:
            self._observe_interval(self.histogram_queue_time_request, 'queue', stats.queued_time, stats.scheduled_time)
            self._observe_interval(self.histogram_prefill_time_request, 'prefill', stats.scheduled_time,
                                   stats.first_token_time)
            self._observe_interval(self.histogram_inference_time_request, 'inference', stats.scheduled_time,
                                   stats.lastest_token_time)
        self._observe_interval(self.histogram_decode_time_request, 'decode', stats.first_token_time,
                               stats.lastest_token_time)
        interval = stats.token_generation_interval
        if interval is not None:
            tokens = stats.generation_tokens - 1
            self.histogram_request_tpot.observe(interval / tokens)
            self.counter_tpot_seconds.inc(interval)
            self.counter_tpot_tokens.inc(tokens)
        else:
            reason = ('too_short' if stats.generation_tokens < 2 else
                      'invalid_time' if stats.invalid_token_time else 'missing_boundary')
            self.skipped_tpot.labels(*self.labelvalues, reason).inc()
        self.histogram_num_prompt_tokens_request.observe(stats.prompt_tokens)
        self.histogram_num_generation_tokens_request.observe(stats.generation_tokens)
        self.histogram_num_cached_tokens_request.observe(stats.cached_tokens)
        if stats.prompt_tokens > 0:
            self.histogram_cache_hit_ratio_request.observe(stats.cached_tokens / stats.prompt_tokens)
        self.counter_cached_tokens_total.inc(stats.cached_tokens)
        prefill = stats.prefill
        if prefill is None or prefill.pd_import:
            return
        self.prefill_computed.inc(prefill.computed_tokens)
        self.prefill_recomputed.inc(prefill.recomputed_tokens)
        local = prefill.local_cached_tokens
        external = prefill.external_cached_tokens
        uncached = stats.prompt_tokens - local - external
        if min(local, external, uncached) >= 0:
            self.prompt_sources['local'].inc(local)
            self.prompt_sources['external'].inc(external)
            self.prompt_sources['uncached'].inc(uncached)

    @staticmethod
    def _get_counter_value(counter) -> float:
        """Get the current value from a prometheus counter child."""
        return counter._value.get()

    def record_specdecode(self, stats: SpeculativeDecodingStats) -> None:
        """Report speculative decoding metrics to prometheus."""
        if stats.num_drafts <= 0:
            return

        self.counter_spec_decode_num_drafts.inc(stats.num_drafts)
        self.counter_spec_decode_num_draft_tokens.inc(stats.num_draft_tokens)
        self.counter_spec_decode_num_accepted_tokens.inc(stats.num_accepted_tokens)

        num_drafts = self._get_counter_value(self.counter_spec_decode_num_drafts)
        num_draft_tokens = self._get_counter_value(self.counter_spec_decode_num_draft_tokens)
        num_accepted_tokens = self._get_counter_value(self.counter_spec_decode_num_accepted_tokens)
        mean_accept_rate = num_accepted_tokens / num_draft_tokens if num_draft_tokens > 0 else 0.0
        mean_accept_length = 1 + num_accepted_tokens / num_drafts
        self.gauge_spec_decode_mean_accept_rate.set(mean_accept_rate)
        self.gauge_spec_decode_mean_accept_length.set(mean_accept_length)

        for pos, num_accepted_tokens in enumerate(stats.num_accepted_tokens_per_pos):
            num_accepted_tokens = float(num_accepted_tokens)
            if pos not in self.counter_spec_decode_num_accepted_tokens_per_pos:
                labelvalues = self.labelvalues + [str(pos)]
                counter = self.counter_spec_decode_num_accepted_tokens_per_pos_base.labels(*labelvalues)
                self.counter_spec_decode_num_accepted_tokens_per_pos[pos] = counter
                verified = self.counter_spec_decode_num_draft_tokens_per_pos_base.labels(*labelvalues)
                self.counter_spec_decode_num_draft_tokens_per_pos[pos] = verified
                gauge = self.gauge_spec_decode_per_position_accept_rate_base.labels(*labelvalues)
                self.gauge_spec_decode_per_position_accept_rate[pos] = gauge
            self.counter_spec_decode_num_accepted_tokens_per_pos[pos].inc(num_accepted_tokens)
            per_pos_accepted_tokens = self._get_counter_value(
                self.counter_spec_decode_num_accepted_tokens_per_pos[pos])
            verified = self.counter_spec_decode_num_draft_tokens_per_pos[pos]
            verified.inc(float(stats.num_draft_tokens_per_pos[pos]))
            count = self._get_counter_value(verified)
            self.gauge_spec_decode_per_position_accept_rate[pos].set(
                per_pos_accepted_tokens / count if count else float('nan'))


def build_buckets(mantissa_lst: list[int], max_value: int) -> list[int]:
    """Builds a list of buckets with increasing powers of 10 multiplied by
    mantissa values until the value exceeds the specified maximum."""
    exponent = 0
    buckets: list[int] = []
    while True:
        for m in mantissa_lst:
            value = m * 10**exponent
            if value <= max_value:
                buckets.append(value)
            else:
                return buckets
        exponent += 1


def build_1_2_5_buckets(max_value: int) -> list[int]:
    """
    Example:
    >>> build_1_2_5_buckets(100)
    [1, 2, 5, 10, 20, 50, 100]
    """
    return build_buckets([1, 2, 5], max_value)
