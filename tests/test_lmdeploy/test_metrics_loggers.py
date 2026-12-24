# Copyright (c) OpenMMLab. All rights reserved.

from unittest.mock import patch

import pytest

from lmdeploy.messages import EngineOutput, RequestMetrics, ResponseType, ScheduleMetrics
from lmdeploy.metrics.loggers import LoggingStatLogger, PrometheusStatLogger
from lmdeploy.metrics.stats import IterationStats, RequestStats, SchedulerStats, SpeculativeDecodingStats

prometheus_client = pytest.importorskip('prometheus_client')


def _get_sample_value(name: str, labels: dict[str, str]) -> float:
    for metric in prometheus_client.REGISTRY.collect():
        for sample in metric.samples:
            if sample.name != name:
                continue
            if all(sample.labels.get(key) == value for key, value in labels.items()):
                return sample.value
    raise AssertionError(f'Missing prometheus sample: {name}{labels}')


def test_prometheus_stat_logger_records_specdecode_metrics():
    logger = PrometheusStatLogger('test-model', max_model_len=16, dp_rank=2)
    stats = SpeculativeDecodingStats(num_spec_tokens=3)
    stats.update_per_draft(num_draft_tokens=3, num_accepted_tokens=2)
    stats.update_per_draft(num_draft_tokens=3, num_accepted_tokens=1)

    logger.record_specdecode(stats)

    labels = {'model_name': 'test-model', 'engine': '2'}
    assert _get_sample_value('lmdeploy:spec_decode_num_drafts_total', labels) == 2
    assert _get_sample_value('lmdeploy:spec_decode_num_draft_tokens_total', labels) == 6
    assert _get_sample_value('lmdeploy:spec_decode_num_accepted_tokens_total', labels) == 3
    assert _get_sample_value('lmdeploy:spec_decode_mean_accept_rate', labels) == 0.5
    assert _get_sample_value('lmdeploy:spec_decode_mean_accept_length', labels) == 2.5

    position_labels = labels | {'position': '0'}
    assert _get_sample_value('lmdeploy:spec_decode_num_accepted_tokens_per_pos_total', position_labels) == 2
    assert _get_sample_value('lmdeploy:spec_decode_per_position_accept_rate', position_labels) == 1
    position_labels = labels | {'position': '1'}
    assert _get_sample_value('lmdeploy:spec_decode_num_accepted_tokens_per_pos_total', position_labels) == 1
    assert _get_sample_value('lmdeploy:spec_decode_per_position_accept_rate', position_labels) == 0.5
    position_labels = labels | {'position': '2'}
    assert _get_sample_value('lmdeploy:spec_decode_num_accepted_tokens_per_pos_total', position_labels) == 0
    assert _get_sample_value('lmdeploy:spec_decode_per_position_accept_rate', position_labels) == 0


def test_scheduler_timestamp_advances_only_on_updates(monkeypatch):
    import importlib
    from types import SimpleNamespace

    module = importlib.import_module('lmdeploy.metrics.loggers')
    now = 100.0
    monkeypatch.setattr(module, 'time', SimpleNamespace(time=lambda: now))
    logger = PrometheusStatLogger('test-model', max_model_len=16, dp_rank=2)
    name = 'lmdeploy:scheduler_last_update_timestamp_seconds'
    labels = {'model_name': 'test-model', 'engine': '2'}
    assert _get_sample_value(name, labels) == 0
    logger.record_schedule(SchedulerStats())
    assert _get_sample_value(name, labels) == 100
    now = 120
    assert _get_sample_value(name, labels) == 100
    logger.record_schedule(SchedulerStats())
    assert _get_sample_value(name, labels) == 120


@patch('lmdeploy.metrics.loggers.logger.info')
def test_pd_waiting_is_visible_without_tokens_and_logs_once_on_drain(info):
    logger = LoggingStatLogger(dp_rank=1)
    prometheus = PrometheusStatLogger('test-model', max_model_len=16, dp_rank=1)
    stats = SchedulerStats(num_total_reqs=46, num_api_routed_reqs=46)
    stats.update_from_schedule_metrics(ScheduleMetrics(
        active_seqs=16, waiting_seqs=30, pd_queued_seqs=27, pd_receiving_seqs=2, pd_ready_seqs=1))
    logger.record_schedule(stats)
    prometheus.record_schedule(stats)
    for _ in range(2):
        info.reset_mock()
        logger.log()
        info.assert_called_once()
        output = info.call_args.args[0]
        assert 'Engine (running/waiting): 16 / 30' in output
        assert 'PD (queued/receiving/ready): 27 / 2 / 1' in output
    labels = {'model_name': 'test-model', 'engine': '1'}
    assert _get_sample_value('lmdeploy:num_requests_waiting', labels) == 30
    for phase, count in [('queued', 27), ('receiving', 2), ('ready', 1)]:
        assert _get_sample_value(f'lmdeploy:num_pd_requests_{phase}', labels) == count

    # The shared stats object is updated in place by MetricsProcessor.
    stats.num_succeeded_reqs = 46
    stats.num_api_routed_reqs = 0
    stats.update_from_schedule_metrics(ScheduleMetrics())
    prometheus.record_schedule(stats)
    info.reset_mock()
    logger.log()
    info.assert_called_once()
    assert 'Engine (running/waiting): 0 / 0' in info.call_args.args[0]
    info.reset_mock()
    logger.log()
    info.assert_not_called()
    assert _get_sample_value('lmdeploy:num_pd_requests_queued', labels) == 0


@pytest.mark.parametrize('external_hit_rate', [None, 0.0, 12 / 17])
def test_logging_stat_logger_separates_local_and_enabled_external_cache(external_hit_rate):
    logger = LoggingStatLogger(dp_rank=2)
    stats = SchedulerStats()
    stats.update_from_schedule_metrics(ScheduleMetrics(
        prefix_cache_hit_rate=4 / 21, external_prefix_cache_hit_rate=external_hit_rate,
        external_prefix_cache_loaded_tokens=8, external_prefix_cache_load_failures=1,
        external_prefix_cache_save_failures=2))
    logger.record_schedule(stats)
    logger.total_generation_tokens = 1
    with patch('lmdeploy.metrics.loggers.logger.info') as info:
        logger.log()
    output = info.call_args.args[0]
    assert 'DP2' in output
    assert 'Prefix cache hit rate: 19.0%' in output
    if external_hit_rate is None:
        assert 'External prefix cache hit rate' not in output
        assert 'External KV' not in output
    else:
        assert f'External prefix cache hit rate: {external_hit_rate * 100:.1f}%' in output
        assert 'External KV (loaded tokens/load failures/save failures): 8 / 1 / 2' in output


def test_prometheus_external_cache_counters_use_snapshot_deltas():
    logger = PrometheusStatLogger('test-model', max_model_len=64, dp_rank=2)
    stats = SchedulerStats()
    labels = {'model_name': 'test-model', 'engine': '2'}

    # Reading the same cumulative scheduler snapshot twice must not add tokens.
    for queries, hits, loaded, load_failures, save_failures in [
        (17, 0, 0, 0, 0), (17, 12, 8, 0, 1), (17, 12, 8, 0, 1), (38, 12, 12, 2, 3),
    ]:
        stats.update_from_schedule_metrics(ScheduleMetrics(
            prefix_cache_hit_rate=4 / 42, external_prefix_cache_queries=queries,
            external_prefix_cache_hits=hits, external_prefix_cache_hit_rate=hits / queries,
            external_prefix_cache_loaded_tokens=loaded, external_prefix_cache_load_failures=load_failures,
            external_prefix_cache_save_failures=save_failures))
        logger.record_schedule(stats)
        assert _get_sample_value('lmdeploy:external_prefix_cache_queries_total', labels) == queries
        assert _get_sample_value('lmdeploy:external_prefix_cache_hits_total', labels) == hits
        assert _get_sample_value('lmdeploy:external_prefix_cache_loaded_tokens_total', labels) == loaded
        assert _get_sample_value('lmdeploy:external_prefix_cache_load_failures_total', labels) == load_failures
        assert _get_sample_value('lmdeploy:external_prefix_cache_save_failures_total', labels) == save_failures
        assert _get_sample_value('lmdeploy:external_prefix_cache_hit_rate', labels) == pytest.approx(hits / queries)
    assert _get_sample_value('lmdeploy:prefix_cache_hit_rate', labels) == pytest.approx(4 / 42)
    exposition = prometheus_client.generate_latest().decode()
    assert '# TYPE lmdeploy:external_prefix_cache_queries_total counter' in exposition
    assert '# TYPE lmdeploy:external_prefix_cache_hits_total counter' in exposition

    # A fresh engine starts its own cumulative totals without decreasing the
    # API process's Prometheus counters.
    stats.update_from_schedule_metrics(ScheduleMetrics(
        external_prefix_cache_queries=21, external_prefix_cache_hits=16,
        external_prefix_cache_loaded_tokens=16, external_prefix_cache_save_failures=1,
        external_prefix_cache_hit_rate=16 / 21))
    logger.record_schedule(stats)
    assert _get_sample_value('lmdeploy:external_prefix_cache_queries_total', labels) == 59
    assert _get_sample_value('lmdeploy:external_prefix_cache_hits_total', labels) == 28
    assert _get_sample_value('lmdeploy:external_prefix_cache_loaded_tokens_total', labels) == 28
    assert _get_sample_value('lmdeploy:external_prefix_cache_load_failures_total', labels) == 2
    assert _get_sample_value('lmdeploy:external_prefix_cache_save_failures_total', labels) == 4


def test_zero_token_finish_records_request_reason():
    req_stats = RequestStats(prompt_tokens=4)
    iteration_stats = IterationStats()
    req_stats.scheduled_time = iteration_stats.iteration_timestamp - 2
    output = EngineOutput(ResponseType.FINISH, [], req_metrics=RequestMetrics())

    iteration_stats.update_from_output(output, req_stats)

    assert iteration_stats.new_generation_tokens == 0
    assert req_stats.generation_tokens == 0
    assert req_stats.finish_reason == ResponseType.FINISH
    assert req_stats.finish_time == iteration_stats.iteration_timestamp
    assert req_stats.first_token_time == req_stats.finish_time
    assert req_stats.prefill_time_interval == pytest.approx(2)
    assert req_stats.decode_time_interval == 0
    assert iteration_stats.prompt_tokens == 4
    assert iteration_stats.ttft is None


def test_evicted_blocks_counter_increments_by_delta():
    """The eviction counter must track the cumulative eviction total by its
    delta, not by re-adding the cumulative value on every poll."""
    logger = PrometheusStatLogger('test-model', max_model_len=16, dp_rank=0)
    labels = {'model_name': 'test-model', 'engine': '0'}

    # schedule_metrics is polled with the cumulative eviction total; the
    # counter must equal that total, not the sum of every polled value.
    for cumulative in (0, 5, 12, 12):
        stats = SchedulerStats(num_evicted_blocks=cumulative)
        logger.record_schedule(stats)
        assert _get_sample_value('lmdeploy:evicted_blocks_total', labels) == cumulative


def _record_output(logger, request, timestamp, tokens, received, *, finish=False, first=0.0):
    status = ResponseType.FINISH if finish else ResponseType.SUCCESS
    metrics = RequestMetrics(token_timestamp=timestamp, first_token_timestamp=first)
    output = EngineOutput(status, list(range(tokens)), req_metrics=metrics)
    iteration = IterationStats()
    iteration.iteration_timestamp = received
    iteration.update_from_output(output, request)
    logger.record_iteration(iteration)
    if finish:
        logger.record_finish(request)
    return iteration


def test_mtp_latency_weighting_and_delivery_delay():
    logger = PrometheusStatLogger('test-model', max_model_len=64, dp_rank=0)
    labels = {'model_name': 'test-model', 'engine': '0'}

    def sample(name):
        return _get_sample_value('lmdeploy:' + name, labels)

    # Two 40 ms iterations emit one and six tokens. Delivery delays vary.
    req = RequestStats(arrival_time=9)
    first = _record_output(logger, req, 10, 1, 10.005)
    assert first.ttft == pytest.approx(1.005)
    assert first.itl is None and first.tpot is None
    _record_output(logger, req, 10.040, 1, 10.052)
    _record_output(logger, req, 10.080, 6, 10.085)
    assert sample('request_tpot_seconds_count') == 0
    # Empty terminal notifications must not move the last token boundary.
    _record_output(logger, req, 10.090, 0, 10.150, finish=True)
    assert sample('iter_token_latency_count') == 2
    assert sample('iter_token_latency_sum') == pytest.approx(.080)
    assert sample('time_per_output_token_seconds_count') == 2
    assert sample('time_per_output_token_seconds_sum') == pytest.approx(.040 + .040 / 6)
    assert sample('request_tpot_seconds_count') == 1
    assert sample('request_tpot_seconds_sum') == pytest.approx(.080 / 7)
    assert req.e2e_latency == pytest.approx(1.150)

    # A short second request makes the request and token means differ.
    req = RequestStats(arrival_time=19)
    _record_output(logger, req, 20, 1, 20.005)
    _record_output(logger, req, 20.020, 1, 20.060, finish=True)
    assert sample('request_tpot_seconds_count') == 2
    assert sample('request_tpot_seconds_sum') == pytest.approx(.080 / 7 + .020)
    assert sample('request_tpot_decode_seconds_total') == pytest.approx(.100)
    assert sample('request_tpot_tokens_total') == 8


def test_request_tpot_coalesced_output_and_unmeasurable_requests():
    logger = PrometheusStatLogger('test-model', max_model_len=64, dp_rank=0)
    labels = {'model_name': 'test-model', 'engine': '0'}
    for tokens in (0, 1, 4):
        _record_output(logger, RequestStats(arrival_time=1), 2, tokens, 3, finish=True)
    for timestamp in (0., float('nan'), float('inf'), 1.5):
        req = RequestStats(arrival_time=1)
        _record_output(logger, req, 2, 1, 2.1)
        last = _record_output(logger, req, timestamp, 2, 3, finish=True)
        assert last.itl is None and last.tpot is None
    assert _get_sample_value('lmdeploy:request_tpot_seconds_count', labels) == 0
    _record_output(logger, RequestStats(arrival_time=1), 2.030, 4, 3, finish=True, first=2)
    assert _get_sample_value('lmdeploy:request_tpot_seconds_count', labels) == 1
    assert _get_sample_value('lmdeploy:request_tpot_seconds_sum', labels) == pytest.approx(.010)
    assert _get_sample_value('lmdeploy:request_tpot_decode_seconds_total', labels) == pytest.approx(.030)
    assert _get_sample_value('lmdeploy:request_tpot_tokens_total', labels) == 3


@pytest.mark.parametrize('pd_import', [False, True])
def test_missing_schedule_does_not_poison_latency(pd_import):
    logger = PrometheusStatLogger('test-model', max_model_len=64)
    req = RequestStats(arrival_time=100, prompt_tokens=8)
    req.pd_import = pd_import
    req.queued_time = 100.1
    _record_output(logger, req, 101.1, 3, 102, finish=True, first=101)
    for phase in ('queue', 'prefill', 'inference'):
        assert _get_sample_value(f'lmdeploy:request_{phase}_time_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_sum', {}) == 2
    assert _get_sample_value('lmdeploy:request_decode_time_seconds_sum', {}) == 1
    assert _get_sample_value('lmdeploy:request_tpot_seconds_sum', {}) == pytest.approx(.05)
    assert _get_sample_value('lmdeploy:request_prompt_tokens_sum', {}) == 8
    invalid = prometheus_client.REGISTRY.get_sample_value('lmdeploy:request_timing_invalid_total', dict(
        model_name='test-model', engine='0', phase='queue', reason='missing'))
    assert invalid == (0 if pd_import else 1)


def test_phase_validation_and_short_queue_buckets():
    logger = PrometheusStatLogger('test-model', max_model_len=64)
    for scheduled in (1.002, .1, float('nan')):
        req = RequestStats(arrival_time=.5)
        req.queued_time, req.scheduled_time = 1, scheduled
        _record_output(logger, req, 2, 1, 2.1, finish=True)
    assert _get_sample_value('lmdeploy:request_queue_time_seconds_count', {}) == 1
    assert _get_sample_value('lmdeploy:request_queue_time_seconds_bucket', {'le': '0.005'}) == 1
    assert _get_sample_value('lmdeploy:request_tpot_skipped_total', {'reason': 'too_short'}) == 3
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_count', {}) == 3


def test_handle_wait_and_generation_outcomes(monkeypatch):
    import asyncio

    from lmdeploy.metrics.metrics_processor import metrics_processor as processor

    logger = PrometheusStatLogger('test-model', max_model_len=64)
    monkeypatch.setattr(processor, 'stat_loggers', [logger])
    monkeypatch.setattr(processor, 'enable_metrics', True)
    monkeypatch.setattr(processor, 'scheduler_stats', SchedulerStats())
    for serving in (True, False):
        processor.set_serving(serving)
        assert _get_sample_value('lmdeploy:serving', {}) == int(serving)
    assert _get_sample_value('lmdeploy:metrics_update_failures_total', {'stage': 'schedule'}) == 0
    processor.record_failure('schedule')
    assert _get_sample_value('lmdeploy:metrics_update_failures_total', {'stage': 'schedule'}) == 1
    with processor.handle_wait():
        assert _get_sample_value('lmdeploy:api_handle_waiters', {}) == 1
    with pytest.raises(asyncio.CancelledError), processor.handle_wait():
        raise asyncio.CancelledError
    assert _get_sample_value('lmdeploy:api_handle_waiters', {}) == 0
    assert _get_sample_value('lmdeploy:api_handle_wait_seconds_count', {}) == 1
    processor.reject_pd_handle()
    assert _get_sample_value('lmdeploy:pd_handle_rejections_total', {}) == 1
    for outcome in ('success', 'error', 'cancel', 'abort'):
        processor.increase_total_requests()
        if outcome == 'success':
            processor.increase_succeeded_requests()
        else:
            processor.increase_failed_requests(outcome)
        assert _get_sample_value('lmdeploy:requests_finished_total', {'outcome': outcome}) == 1
    assert _get_sample_value('lmdeploy:requests_started_total', {}) == 4


def test_snapshot_counter_resets_are_independent():
    logger = PrometheusStatLogger('test-model', max_model_len=64)
    for evicted, queries, saves in ((10, 22, 3), (2, 23, 1), (2, 23, 1)):
        logger.record_schedule(SchedulerStats(num_evicted_blocks=evicted, external_prefix_cache_hit_rate=0.,
                                              external_prefix_cache_queries=queries,
                                              external_prefix_cache_save_failures=saves))
    assert _get_sample_value('lmdeploy:evicted_blocks_total', {}) == 12
    assert _get_sample_value('lmdeploy:external_prefix_cache_queries_total', {}) == 23
    assert _get_sample_value('lmdeploy:external_prefix_cache_save_failures_total', {}) == 4


def test_cache_token_partition_is_frozen_and_excludes_pd():
    from types import SimpleNamespace

    logger = PrometheusStatLogger('test-model', max_model_len=64)
    for imported, length in [(False, 100), (True, 100), (False, 10)]:
        req = RequestStats(arrival_time=1, prompt_tokens=length)
        req.pd_import = imported
        metrics = RequestMetrics(token_timestamp=2)
        metrics.prefill = SimpleNamespace(local_cached_tokens=60, external_cached_tokens=20)
        IterationStats().update_from_output(EngineOutput(ResponseType.SUCCESS, [1], req_metrics=metrics), req)
        _record_output(logger, req, 3, 1, 4, finish=True)
    for source, expected in [('local', 60), ('store', 20), ('uncached', 20)]:
        assert _get_sample_value('lmdeploy:prompt_tokens_by_source_total', {'source': source}) == expected


def test_engine_histogram_baseline_does_not_create_samples():
    from lmdeploy.metrics.engine import EngineMetrics

    logger = PrometheusStatLogger('test-model', max_model_len=64)
    counters = EngineMetrics()
    for count in (0, 1):
        counters.init_histogram('test_op_seconds', operation='get')
        logger.engine_collector.update({0: counters.snapshot()})
        assert _get_sample_value('lmdeploy:test_op_seconds_count', {'operation': 'get'}) == count
        assert _get_sample_value('lmdeploy:test_op_seconds_bucket', {'operation': 'get', 'le': '+Inf'}) == count
        counters.observe('test_op_seconds', .01, operation='get')


def test_engine_histograms_merge_rank_deltas_and_restart():
    import pickle

    from lmdeploy.metrics.engine import EngineMetrics

    logger = PrometheusStatLogger('test-model', max_model_len=64)
    first, second = EngineMetrics(), EngineMetrics()

    def poll():
        data = SchedulerStats(engine_metrics={0: first.snapshot(), 1: second.snapshot()})
        logger.record_schedule(pickle.loads(pickle.dumps(data)))

    first.observe('test_seconds', .001)
    first.inc('test_keys_total', 3)
    first.set('test_depth', 2)
    second.observe('test_seconds', .003)
    second.inc('test_keys_total', 5)
    second.set('test_depth', 4)
    poll()
    poll()
    assert _get_sample_value('lmdeploy:test_depth', {}) == 6
    assert _get_sample_value('lmdeploy:test_seconds_bucket', {'le': '0.002'}) == 1
    assert _get_sample_value('lmdeploy:test_seconds_bucket', {'le': '+Inf'}) == 2
    first = EngineMetrics()
    first.inc('test_keys_total', 4)
    first.observe('test_seconds', .004)
    poll()
    assert _get_sample_value('lmdeploy:test_depth', {}) == 4
    assert _get_sample_value('lmdeploy:test_seconds_count', {}) == 3
    assert _get_sample_value('lmdeploy:test_seconds_sum', {}) == pytest.approx(.008)
    assert _get_sample_value('lmdeploy:test_keys_total', {}) == 12
    assert '# TYPE lmdeploy:test_seconds histogram' in prometheus_client.generate_latest().decode()
