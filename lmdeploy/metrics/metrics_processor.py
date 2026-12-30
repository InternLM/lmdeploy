# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import time
from collections.abc import Callable
from contextlib import contextmanager

from lmdeploy.messages import ResponseType, ScheduleMetrics
from lmdeploy.pytorch.utils import singleton
from lmdeploy.utils import get_logger

from .stats import SchedulerStats

logger = get_logger('lmdeploy')


@singleton
class MetricsProcessor:
    """Metrics processor."""

    def __init__(self):
        """Init metrics processor."""
        self.enable_metrics: bool = False
        self.scheduler_stats = SchedulerStats()
        self.stat_loggers = []
        self.metrics_queue: asyncio.Queue = None
        self.metrics_handler: asyncio.Task = None
        self._handle_waiters = {}
        self._oldest_wait_start = None

    def _prometheus(self):
        if self.enable_metrics:
            from .loggers import PrometheusStatLogger
            return next((log for log in self.stat_loggers if isinstance(log, PrometheusStatLogger)), None)

    def _oldest_wait_seconds(self):
        # Scrapes can run on another thread. Only the API loop reads the waiter map.
        started = self._oldest_wait_start
        return time.monotonic() - started if started is not None else 0

    def record_failure(self, stage):
        """Count metrics collection failures by processing stage."""
        log = self._prometheus()
        if log:
            log.metrics_failures[stage].inc()

    def set_dispatched_handles(self, count: int):
        """Track pool occupancy independently of generation outcomes."""
        self.scheduler_stats.num_api_routed_reqs = count
        if log := self._prometheus():
            log.gauge_scheduler_api_routed.set(count)

    @contextmanager
    def handle_wait(self, *, blocked: bool):
        """Track successful acquisition latency and remove cancelled
        waiters."""
        log = self._prometheus()
        if not log:
            yield
            return
        ticket = object()
        started = time.monotonic()
        if blocked:
            self._handle_waiters[ticket] = started
            self._update_waiters(log)
        try:
            yield
            log.handle_time.observe(time.monotonic() - started)
        finally:
            if blocked:
                self._handle_waiters.pop(ticket)
                self._update_waiters(log)

    def _update_waiters(self, log):
        count = len(self._handle_waiters)
        self._oldest_wait_start = next(iter(self._handle_waiters.values()), None)
        self.scheduler_stats.num_api_waiting_reqs = count
        log.handle_waiters.set(count)
        log.gauge_scheduler_api_waiting.set(count)

    def reject_pd_handle(self):
        """Count requests rejected at the pending PD receive limit."""
        log = self._prometheus()
        if log:
            log.pd_handle_rejections.inc()

    def start_metrics_handler(self, enable_metrics: bool, *, is_serving: Callable[[], bool] | None = None):
        """Start metrics handler."""
        self.enable_metrics = enable_metrics
        if enable_metrics and self.metrics_handler is None:
            self.metrics_queue = asyncio.Queue()
            # API-local gauges must stay current even if the scheduler RPC never returns.
            if log := self._prometheus():
                log.oldest_handle.set_function(self._oldest_wait_seconds)
                log.metrics_queue_depth.set_function(self.metrics_queue.qsize)
                if is_serving is not None:
                    log.serving.set_function(is_serving)
            self.metrics_handler = asyncio.create_task(self._run_metrics_handler())
            logger.info('Metrics handler task started.')

    async def stop_metrics_handler(self):
        """Stop metrics handler."""
        if self.metrics_handler is not None:
            self.metrics_handler.cancel()
            try:
                await self.metrics_handler
            except asyncio.CancelledError:
                pass  # Expected cancellation
            finally:
                if log := self._prometheus():
                    log.serving.set_function(lambda: 0)
                self.metrics_handler = None
                logger.info('Metrics handler task stopped.')

    async def _run_metrics_handler(self):
        """A background task that consumes and processes metrics data."""
        while True:
            try:
                update_data = await self.metrics_queue.get()
            except asyncio.CancelledError:
                break
            try:
                outputs, req_stats, iteration_stats, specdecode_stats = update_data

                # update request stats
                if outputs and outputs.req_metrics:
                    req_stats.cached_tokens = outputs.req_metrics.cached_tokens
                    # when users visit "/abort_request" endpoint, `req_metrics` might be None
                    req_stats.update_from_events(outputs.req_metrics.engine_events)

                # update iteration stats
                # some attributes of req_stats will also be updated, e.g., lastest_token_time
                iteration_stats.update_from_output(outputs, req_stats)

                # update spec decode stats
                if specdecode_stats is not None:
                    specdecode_stats.update_from_output(outputs)

                # record iteration stats
                for stat_logger in self.stat_loggers:
                    stat_logger.record_iteration(iteration_stats)
                    if specdecode_stats is not None:
                        stat_logger.record_specdecode(specdecode_stats)

                # record finished request stats
                if outputs.status == ResponseType.FINISH:
                    for stat_logger in self.stat_loggers:
                        stat_logger.record_finish(req_stats)

            except Exception as e:
                self.record_failure('output')
                logger.exception(f'Metrics handler background task failed: {e}')
            finally:
                self.metrics_queue.task_done()

    async def update_schedule_stats(self, schedule_metrics: ScheduleMetrics):
        """Update schedule stats."""
        self.scheduler_stats.update_from_schedule_metrics(schedule_metrics)
        # record schedule stats
        for stat_logger in self.stat_loggers:
            stat_logger.record_schedule(self.scheduler_stats)

    def queue_update(self, update_data: tuple):
        """Queue update."""
        if not self.enable_metrics or self.metrics_queue is None:
            return
        self.metrics_queue.put_nowait(update_data)

    def increase_total_requests(self):
        """Increase total requests."""
        self.scheduler_stats.num_total_reqs += 1
        if log := self._prometheus():
            log.requests_started.inc()

    def increase_succeeded_requests(self):
        """Increase succeeded requests."""
        self.scheduler_stats.num_succeeded_reqs += 1
        if log := self._prometheus():
            log.requests_finished['success'].inc()

    def increase_failed_requests(self, failure_type: str = 'error'):
        """Increase failed requests."""
        if failure_type == 'cancel':
            self.scheduler_stats.num_cancelled_reqs += 1
        elif failure_type == 'abort':
            self.scheduler_stats.num_aborted_reqs += 1
        elif failure_type == 'error':
            self.scheduler_stats.num_errored_reqs += 1
        else:
            return
        if log := self._prometheus():
            log.requests_finished[failure_type].inc()


metrics_processor = MetricsProcessor()
