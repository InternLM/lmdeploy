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


def test_generation_outcomes(monkeypatch):

    from lmdeploy.metrics.metrics_processor import metrics_processor as processor

    logger = PrometheusStatLogger('test-model', max_model_len=64)
    monkeypatch.setattr(processor, 'stat_loggers', [logger])
    monkeypatch.setattr(processor, 'enable_metrics', True)
    monkeypatch.setattr(processor, 'scheduler_stats', SchedulerStats())
    assert _get_sample_value('lmdeploy:metrics_update_failures_total', {'stage': 'schedule'}) == 0
    processor.record_failure('schedule')
    assert _get_sample_value('lmdeploy:metrics_update_failures_total', {'stage': 'schedule'}) == 1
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


def test_handle_pool_counts_without_generation(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from lmdeploy.metrics.metrics_processor import metrics_processor as processor
    from lmdeploy.serve.managers.session_manager import RequestHandlePool

    logger = PrometheusStatLogger('test-model', max_model_len=64)
    stats = SchedulerStats()
    monkeypatch.setattr(processor, 'stat_loggers', [logger])
    monkeypatch.setattr(processor, 'enable_metrics', True)
    monkeypatch.setattr(processor, 'scheduler_stats', stats)
    pool = RequestHandlePool(SimpleNamespace(create_instance=object), 1)

    def check(routed, waiting):
        assert stats.num_api_routed_reqs == pool.num_dispatched == routed
        assert stats.num_api_waiting_reqs == waiting
        assert _get_sample_value('lmdeploy:num_api_requests_routed', {}) == routed
        assert _get_sample_value('lmdeploy:num_api_requests_waiting', {}) == waiting
        assert _get_sample_value('lmdeploy:api_handle_waiters', {}) == waiting

    async def run():
        handle = await pool.get()
        check(1, 0)
        pending = asyncio.create_task(pool.get())
        await asyncio.sleep(0)
        check(1, 1)
        receiver = await pool.get(pd_receive=True)
        check(2, 1)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        check(2, 0)
        pool.put(handle)
        check(1, 0)
        pool.put(receiver)
        check(0, 0)

    asyncio.run(run())
    assert _get_sample_value('lmdeploy:api_handle_wait_seconds_count', {}) == 1
    assert _get_sample_value('lmdeploy:requests_started_total', {}) == 0


def test_api_gauges_during_stalled_scheduler_poll(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from lmdeploy.metrics.metrics_processor import metrics_processor as processor
    from lmdeploy.serve.openai import api_server as api

    logger = PrometheusStatLogger('test-model', max_model_len=64)
    monkeypatch.setattr(processor, 'stat_loggers', [logger])
    monkeypatch.setattr(processor, 'enable_metrics', False)
    monkeypatch.setattr(processor, 'metrics_queue', None)
    monkeypatch.setattr(api, 'register_to_proxy', Mock())
    monkeypatch.setattr(api, 'EngineHealthMonitor', Mock(return_value=Mock(stop=AsyncMock())))
    monkeypatch.setattr(api, 'asyncio', Mock(wraps=asyncio, sleep=AsyncMock()))
    context = api.ServerContext()

    async def run():
        polling = asyncio.Event()

        async def stalled():
            polling.set()
            await asyncio.Event().wait()

        engine = SimpleNamespace(start_loop=Mock(), close=Mock(), is_sleeping=False,
                                 get_schedule_metrics=stalled)
        lifespan = api.create_lifespan_handler(SimpleNamespace(enable_metrics=True), engine, context)
        async with lifespan(None):
            assert _get_sample_value('lmdeploy:serving', {}) == 1
            await asyncio.wait_for(polling.wait(), timeout=2)
            engine.is_sleeping = True
            assert _get_sample_value('lmdeploy:serving', {}) == 0
            engine.is_sleeping = False
            context.draining.set()
            assert _get_sample_value('lmdeploy:serving', {}) == 0
            context.draining.clear()
            assert _get_sample_value('lmdeploy:serving', {}) == 1

            with patch('lmdeploy.metrics.metrics_processor.time') as clock:
                clock.monotonic.return_value = 10
                with processor.handle_wait(blocked=True):
                    clock.monotonic.return_value = 14
                    assert _get_sample_value('lmdeploy:api_handle_oldest_wait_seconds', {}) == 4
                    processor.queue_update(())
                    assert _get_sample_value('lmdeploy:metrics_queue_depth', {}) == 1
                    processor.metrics_queue.get_nowait()
                    processor.metrics_queue.task_done()
            assert _get_sample_value('lmdeploy:metrics_queue_depth', {}) == 0
            assert _get_sample_value('lmdeploy:api_handle_oldest_wait_seconds', {}) == 0
            assert _get_sample_value('lmdeploy:scheduler_last_update_timestamp_seconds', {}) == 0
        assert _get_sample_value('lmdeploy:serving', {}) == 0

    asyncio.run(run())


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


@pytest.mark.parametrize('with_pressure', [True, False])
def test_progress_starts_at_first_snapshot_even_at_tick_zero(with_pressure):
    from lmdeploy.messages import SchedulerPressure

    logger = PrometheusStatLogger('test-model', max_model_len=16)
    progress = 'lmdeploy:scheduler_last_progress_timestamp_seconds'
    updated = 'lmdeploy:scheduler_last_update_timestamp_seconds'
    assert _get_sample_value(progress, {}) == _get_sample_value(updated, {}) == 0
    pressure = SchedulerPressure(10, 0, 0, 0, 0) if with_pressure else None
    for now, tick, expected in [(10, 0, 10), (15, 0, 10), (20, 3, 20), (25, 3, 20)]:
        with patch('lmdeploy.metrics.loggers.time.time', return_value=now):
            logger.record_schedule(SchedulerStats(scheduler_tick=tick, pressure=pressure))
        assert _get_sample_value(progress, {}) == expected
        assert _get_sample_value(updated, {}) == now


def test_pd_receive_ages_are_snapshot_gauges():
    import pickle

    from lmdeploy.messages import SchedulerPressure

    logger = PrometheusStatLogger('test-model', max_model_len=16)
    stats = SchedulerStats()
    pressure = SchedulerPressure(16, 0, 0, 0, 0)
    labels = {'model_name': 'test-model', 'engine': '0'}
    name = 'lmdeploy:pd_oldest_request_seconds'

    def record(ages):
        pressure.pd_stage_ages = ages
        snapshot = pickle.loads(pickle.dumps(ScheduleMetrics(pressure=pressure)))
        stats.update_from_schedule_metrics(snapshot)
        logger.record_schedule(stats)

    record(None)
    assert prometheus_client.REGISTRY.get_sample_value(name, labels | {'stage': 'queued'}) is None
    for sample in [(1., 2., 3.), (1., 2., 3.), (0., 0., 0.)]:
        ages = dict(zip(('queued', 'receiving', 'ready'), sample))
        record(ages)
        for stage, value in ages.items():
            assert _get_sample_value(name, labels | {'stage': stage}) == value


def test_scheduler_pressure_tracks_progress_and_engine_restarts():
    from lmdeploy.messages import SchedulerPressure

    logger = PrometheusStatLogger('test-model', max_model_len=16, dp_rank=0)
    labels = {'model_name': 'test-model', 'engine': '0'}
    stats = SchedulerStats()
    logger.record_schedule(stats)
    assert prometheus_client.REGISTRY.get_sample_value('lmdeploy:preemptions_total', labels) is None

    def record(now, tick, preemptions, evictions):
        metrics = ScheduleMetrics(scheduler_tick=tick, num_evicted_blocks=evictions,
                                  pressure=SchedulerPressure(100, 90, 25, preemptions, 1.5))
        stats.update_from_schedule_metrics(metrics)
        with patch('lmdeploy.metrics.loggers.time.time', return_value=now):
            logger.record_schedule(stats)

    record(10, 5, 2, 8)
    record(11, 5, 2, 8)
    assert _get_sample_value('lmdeploy:scheduler_last_progress_timestamp_seconds', labels) == 10
    assert _get_sample_value('lmdeploy:scheduler_last_update_timestamp_seconds', labels) == 11
    for kind, value in [('capacity', 100), ('allocated', 90), ('used', 25)]:
        assert _get_sample_value('lmdeploy:kv_cache_blocks', labels | {'kind': kind}) == value
    assert _get_sample_value('lmdeploy:oldest_waiting_seconds', labels) == 1.5
    record(12, 1, 1, 3)
    assert _get_sample_value('lmdeploy:scheduler_last_progress_timestamp_seconds', labels) == 12
    assert _get_sample_value('lmdeploy:preemptions_total', labels) == 3
    assert _get_sample_value('lmdeploy:evicted_blocks_total', labels) == 11


@pytest.mark.parametrize('new_tick, preemptions, evictions', [(11, 3, 1), (500, 2, 8), (501, 4, 12)])
def test_scheduler_replacement_resets_all_counter_baselines(new_tick, preemptions, evictions):
    from lmdeploy.messages import SchedulerPressure

    logger = PrometheusStatLogger('test-model', max_model_len=16)

    def record(now, scheduler_id, tick, preempted, evicted, queried):
        stats = SchedulerStats(scheduler_tick=tick, num_evicted_blocks=evicted,
                               external_prefix_cache_hit_rate=0.5, external_prefix_cache_queries=queried,
                               external_prefix_cache_hits=queried // 2,
                               pressure=SchedulerPressure(5, 2, 1, preempted, 0, scheduler_id))
        with patch('lmdeploy.metrics.loggers.time.time', return_value=now):
            logger.record_schedule(stats)

    record(10, 'a', 500, 2, 8, 10)
    record(20, 'b', new_tick, preemptions, evictions, 14)
    record(30, 'b', new_tick, preemptions, evictions, 14)
    assert _get_sample_value('lmdeploy:preemptions_total', {}) == 2 + preemptions
    assert _get_sample_value('lmdeploy:evicted_blocks_total', {}) == 8 + evictions
    assert _get_sample_value('lmdeploy:external_prefix_cache_queries_total', {}) == 24
    assert _get_sample_value('lmdeploy:external_prefix_cache_hits_total', {}) == 12
    assert _get_sample_value('lmdeploy:scheduler_last_progress_timestamp_seconds', {}) == 20
    assert _get_sample_value('lmdeploy:scheduler_last_update_timestamp_seconds', {}) == 30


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


def test_variable_draft_lengths_only_count_verified_positions():
    import math
    from types import SimpleNamespace

    logger = LoggingStatLogger()
    prometheus = PrometheusStatLogger('dynamic-width', max_model_len=16, dp_rank=0)
    labels = {'model_name': 'dynamic-width', 'engine': '0'}

    def rate(pos):
        return _get_sample_value('lmdeploy:spec_decode_per_position_accept_rate',
                                 labels | {'position': str(pos)})

    for k in (1, 3):
        stats = SpeculativeDecodingStats(num_spec_tokens=4)
        info = dict(num_draft_tokens=k, num_accepted_tokens=k)
        stats.update_from_output(SimpleNamespace(req_metrics=SimpleNamespace(spec_info=info)))
        logger.record_specdecode(stats)
        prometheus.record_specdecode(stats)
    assert 'Per-position acceptance rate: 1.000, 1.000, 1.000, nan' in logger.get_spec_msg()
    assert [rate(i) for i in range(3)] == [1., 1., 1.]
    assert math.isnan(rate(3))
    for pos, verified in enumerate([2, 1, 1, 0]):
        assert _get_sample_value('lmdeploy:spec_decode_num_draft_tokens_per_pos_total',
                                 labels | {'position': str(pos)}) == verified
    stats = SpeculativeDecodingStats(num_spec_tokens=4)
    stats.update_per_draft(2, 1)
    stats.update_per_draft(0, 0)
    assert 'per_position_acceptance_rate=1.000, 0.000, nan, nan' in repr(stats)
    assert 'mean_acceptance_length=1.50' in repr(stats)
    logger.record_specdecode(stats)
    prometheus.record_specdecode(stats)
    assert 'Per-position acceptance rate: 1.000, 0.500, 1.000, nan' in logger.get_spec_msg()
    assert [rate(i) for i in range(3)] == [1., .5, 1.]
    assert math.isnan(rate(3))
    assert _get_sample_value('lmdeploy:spec_decode_mean_accept_rate', labels) == pytest.approx(5 / 6)
    assert _get_sample_value('lmdeploy:spec_decode_mean_accept_length', labels) == pytest.approx(1 + 5 / 4)
    logger._reset(0)
    logger.record_specdecode(stats)
    assert 'Per-position acceptance rate: 1.000, 0.000, nan, nan' in logger.get_spec_msg()
    assert 'Mean acceptance length: 1.50' in logger.get_spec_msg()


def test_av_keeps_proposal_denominator_on_trimmed_and_anchor_only_steps():
    from types import SimpleNamespace

    stats = SpeculativeDecodingStats(num_spec_tokens=7)
    logger = LoggingStatLogger()
    prometheus = PrometheusStatLogger('av-prefix', max_model_len=16, dp_rank=0)
    labels = {'model_name': 'av-prefix', 'engine': '0'}
    for verified in (2, 0):
        info = dict(num_draft_tokens=7, num_verified_tokens=verified, num_accepted_tokens=verified)
        stats.update_from_output(SimpleNamespace(req_metrics=SimpleNamespace(spec_info=info)))
    assert stats.num_drafts == 2 and stats.num_draft_tokens == 14
    assert stats.num_draft_tokens_per_pos.tolist() == [1, 1, 0, 0, 0, 0, 0]
    logger.record_specdecode(stats)
    prometheus.record_specdecode(stats)
    assert 'Draft acceptance rate: 14.29%' in logger.get_spec_msg()
    assert 'Mean acceptance length: 2.00' in logger.get_spec_msg()
    assert _get_sample_value('lmdeploy:spec_decode_num_draft_tokens_total', labels) == 14
    assert _get_sample_value('lmdeploy:spec_decode_mean_accept_rate', labels) == pytest.approx(2 / 14)
    for pos, count in enumerate([1, 1, 0, 0, 0, 0, 0]):
        assert _get_sample_value('lmdeploy:spec_decode_num_draft_tokens_per_pos_total',
                                 labels | {'position': str(pos)}) == count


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
    req.queued_time, req.scheduled_time = 9.3, 9.5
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
    assert sample('request_decode_time_seconds_sum') == pytest.approx(.080)
    assert sample('request_inference_time_seconds_sum') == pytest.approx(.580)
    assert req.decode_time_interval == pytest.approx(.080)
    assert req.inference_time_interval == pytest.approx(.580)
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
    if pd_import:
        req.scheduled_time = 100.5  # Local replay after KV import.
    _record_output(logger, req, 101.1, 3, 102, finish=True, first=101)
    for phase in ('queue', 'prefill', 'inference'):
        assert _get_sample_value(f'lmdeploy:request_{phase}_time_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_sum', {}) == 2
    assert _get_sample_value('lmdeploy:request_decode_time_seconds_sum', {}) == pytest.approx(.1)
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
    assert _get_sample_value('lmdeploy:request_decode_time_seconds_sum', {}) == 0
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_count', {}) == 3


def test_first_queue_interval_survives_preemption():
    from lmdeploy.messages import EngineEvent, EventType

    req = RequestStats(arrival_time=1)
    for start in (2, 5):
        req.update_from_events([EngineEvent(EventType.QUEUED, start), EngineEvent(EventType.SCHEDULED, start + .5)])
    assert (req.queued_time, req.scheduled_time) == (2, 2.5)


def test_bad_first_timestamp_does_not_substitute_delivery_time():
    logger = PrometheusStatLogger('test-model', max_model_len=64)
    req = RequestStats(arrival_time=1)
    req.queued_time, req.scheduled_time = 1.1, 1.2
    _record_output(logger, req, float('nan'), 1, 2)
    _record_output(logger, req, 2.1, 2, 2.2)
    _record_output(logger, req, 2.2, 0, 2.3, finish=True)
    assert _get_sample_value('lmdeploy:request_tpot_skipped_total', {'reason': 'invalid_time'}) == 1
    assert _get_sample_value('lmdeploy:request_prefill_time_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:request_decode_time_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:request_prompt_tokens_count', {}) == 1
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_count', {}) == 1


@pytest.mark.parametrize('first, reason', [
    (0, 'missing_boundary'), (3, 'invalid_time'), (float('nan'), 'invalid_time'), (float('inf'), 'invalid_time'),
])
def test_coalesced_output_needs_valid_first_token_for_phase_split(first, reason):
    logger = PrometheusStatLogger('test-model', max_model_len=64)
    req = RequestStats(arrival_time=1)
    req.queued_time, req.scheduled_time = 1.1, 1.2
    _record_output(logger, req, 2, 4, 2.3, first=first, finish=True)
    assert _get_sample_value('lmdeploy:request_tpot_skipped_total', {'reason': reason}) == 1
    assert _get_sample_value('lmdeploy:request_prefill_time_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:request_decode_time_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:request_inference_time_seconds_sum', {}) == pytest.approx(.8)
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_sum', {}) == pytest.approx(1.3)


@pytest.mark.parametrize('timestamp, expected', [
    (2, .8), (0, 1.1), (-1, 1.1), (float('nan'), 1.1), (float('inf'), 1.1),
])
def test_scoring_uses_engine_completion_for_prefill_only(timestamp, expected):
    logger = PrometheusStatLogger('test-model', max_model_len=64)
    req = RequestStats(arrival_time=1)
    req.queued_time, req.scheduled_time = 1.1, 1.2
    _record_output(logger, req, timestamp, 0, 2.3, finish=True)
    assert _get_sample_value('lmdeploy:request_prefill_time_seconds_sum', {}) == pytest.approx(expected)
    assert _get_sample_value('lmdeploy:request_inference_time_seconds_sum', {}) == pytest.approx(expected)
    assert _get_sample_value('lmdeploy:request_decode_time_seconds_sum', {}) == 0
    assert _get_sample_value('lmdeploy:request_tpot_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_sum', {}) == pytest.approx(1.3)


def test_empty_finish_without_metrics_does_not_lose_the_request():
    logger = PrometheusStatLogger('test-model', max_model_len=64)
    req = RequestStats(arrival_time=1)
    _record_output(logger, req, 2, 1, 2.01)
    _record_output(logger, req, 2.04, 2, 2.05)
    terminal = IterationStats()
    terminal.iteration_timestamp = 2.3
    terminal.update_from_output(EngineOutput(ResponseType.FINISH, []), req)
    logger.record_finish(req)
    assert _get_sample_value('lmdeploy:request_decode_time_seconds_sum', {}) == pytest.approx(.04)
    assert _get_sample_value('lmdeploy:request_tpot_seconds_sum', {}) == pytest.approx(.02)
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_sum', {}) == pytest.approx(1.3)


def test_missing_last_boundary_keeps_prefill_and_token_counts():
    logger = PrometheusStatLogger('test-model', max_model_len=64)
    req = RequestStats(arrival_time=1, prompt_tokens=8)
    req.queued_time, req.scheduled_time = 1.1, 1.2
    _record_output(logger, req, 0, 3, 2.3, first=2, finish=True)
    assert _get_sample_value('lmdeploy:request_prefill_time_seconds_sum', {}) == pytest.approx(.8)
    assert _get_sample_value('lmdeploy:request_queue_time_seconds_sum', {}) == pytest.approx(.1)
    for phase in ('decode', 'inference'):
        assert _get_sample_value(f'lmdeploy:request_{phase}_time_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:request_tpot_seconds_count', {}) == 0
    assert _get_sample_value('lmdeploy:request_generation_tokens_sum', {}) == 3
    assert _get_sample_value('lmdeploy:e2e_request_latency_seconds_sum', {}) == pytest.approx(1.3)
