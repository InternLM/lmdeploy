# Copyright (c) OpenMMLab. All rights reserved.
"""CPU-only Mooncake Store instrumentation. No SDK or device imports."""
import time

from lmdeploy.metrics.engine import EngineMetrics


class StoreMetrics(EngineMetrics):
    """Logical scheduler operations, independent of the number of TP ranks."""

    def __init__(self, config):
        super().__init__()
        self.pending = {}
        if config.is_kv_consumer:
            self.pending.update(query=0, load=0)
        if config.is_kv_producer:
            self.pending['save'] = 0
        for action in self.pending:
            self.inc('mooncake_store_submitted_total', 0, action=action)
            self.set('mooncake_store_inflight', 0, action=action)
            for outcome in ('success', 'error', 'timeout', 'cancel'):
                self._result(action, outcome, 0)

    def _result(self, action, outcome, count):
        if action == 'query':
            self.inc('mooncake_store_queries_total', count, outcome=outcome)
        else:
            self.inc('mooncake_store_transfers_total', count, direction=action, outcome=outcome)

    def begin(self, action):
        with self._lock:
            self.pending[action] += 1
            self.set('mooncake_store_inflight', self.pending[action], action=action)
            self.inc('mooncake_store_submitted_total', action=action)
        return StoreOperation(self, action)


class StoreOperation:
    """A terminal latch shared with future callbacks, rollback and worker drain."""

    def __init__(self, metrics, action):
        self.metrics = metrics
        self.action = action
        self.started = time.monotonic()
        self.done = False

    def finish(self, outcome, *, fallback=None):
        m, action = self.metrics, self.action
        with m._lock:
            if self.done:
                return
            self.done = True
            m.pending[action] -= 1
            m.set('mooncake_store_inflight', m.pending[action], action=action)
            m._result(action, outcome, 1)
            elapsed = time.monotonic() - self.started
            if action == 'query':
                m.observe('mooncake_store_query_seconds', elapsed)
            else:
                m.observe('mooncake_store_transfer_seconds', elapsed, direction=action)
            if fallback:
                m.inc('mooncake_store_fallback_total', reason=fallback)
