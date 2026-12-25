# Copyright (c) OpenMMLab. All rights reserved.
"""CPU-only Mooncake Store instrumentation.

No SDK or device imports.
"""
import time
from collections import Counter

from lmdeploy.metrics.engine import EngineMetrics


class StoreMetrics(EngineMetrics):
    """Logical scheduler operations, independent of the number of TP ranks."""

    def __init__(self, config):
        super().__init__()
        self.pending = {}
        if config.is_kv_consumer:
            self.pending.update(query=0, load=0)
            for reason in ('io_or_validation', 'invalid_routes'):
                self.inc('mooncake_store_fallback_total', 0, reason=reason)
        if config.is_kv_producer:
            self.pending['save'] = 0
            for reason in ('snapshot_slot', 'interval_credit', 'interval_unit', 'credit'):
                self.inc('mooncake_store_save_skipped_total', 0, reason=reason)
        for action in self.pending:
            if action == 'query':
                self.init_histogram('mooncake_store_query_seconds')
            else:
                self.init_histogram('mooncake_store_transfer_seconds', direction=action)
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
        """Count a logical submission and start its completion timer."""
        with self._lock:
            self.pending[action] += 1
            self.set('mooncake_store_inflight', self.pending[action], action=action)
            self.inc('mooncake_store_submitted_total', action=action)
        return StoreOperation(self, action)


class StoreOperation:
    """A terminal latch shared with future callbacks, rollback and worker
    drain."""

    def __init__(self, metrics, action):
        self.metrics = metrics
        self.action = action
        self.started = time.monotonic()
        self.done = False

    def finish(self, outcome, *, fallback=None):
        """Record the first terminal outcome and ignore duplicate callbacks."""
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


# Only documented numeric SDK codes go into labels. No exception, key or rank labels.
_CODES = frozenset({-1, -10, -11, -12, -100, -101, -102, -103, -200, -300, -400, -500, -600, -601,
                    *range(-715, -699), -800, -801, -900, -901})


class StoreWorkerMetrics(EngineMetrics):
    """Physical batches, before connector fallback or result coercion."""

    def __init__(self, config, *, selective_lease=False):
        super().__init__()
        operations = []
        if config.is_kv_consumer:
            operations.extend(('lookup_exists', 'load_get'))
            if selective_lease:
                operations.append('lookup_probe')
        if config.is_kv_producer:
            operations.extend(('save_exists', 'save_put'))
        for operation in operations:
            self.init_histogram('mooncake_store_operation_time_seconds', operation=operation)
            if operation in ('load_get', 'save_put'):
                direction = operation.split('_')[0]
                for stage in ('queue', 'ready'):
                    self.init_histogram('mooncake_store_wait_seconds', stage=direction + '_' + stage)
            for status in ('ok', 'partial_failure', 'error', 'timeout'):
                self.inc('mooncake_store_operation_total', 0, operation=operation, status=status)
            for kind in ('keys', 'failed_keys', 'successful_keys'):
                self.inc(f'mooncake_store_operation_{kind}_total', 0, operation=operation)
            for reason in ('timeout', 'exception', 'invalid_reply', 'mixed', 'key_error'):
                self.inc('mooncake_store_call_errors_total', 0, operation=operation, reason=reason)
            if operation.endswith(('_exists', '_probe')):
                self.inc('mooncake_store_existing_keys_total', 0, operation=operation)
            else:
                self.inc('mooncake_store_operation_bytes_total', 0, operation=operation)
            for code in (*_CODES, 'short_read', 'size_mismatch', 'other_negative', 'invalid_reply'):
                self.inc('mooncake_store_key_errors_total', 0, operation=operation, code=str(code))

    def record(self, op, count, elapsed, results=None, sizes=None, error=None):
        """Count only attributable key errors and complete payloads."""
        errors = Counter()
        reason = None
        payload = exists = 0
        if error is not None:
            reason = 'timeout' if isinstance(error, TimeoutError) else 'exception'
        elif results is None or len(results) != count:
            reason = 'invalid_reply'
        else:
            for i, result in enumerate(results):
                if isinstance(result, bool) or not isinstance(result, int):
                    errors['invalid_reply'] += 1
                elif result < 0:
                    errors[str(result) if result in _CODES else 'other_negative'] += 1
                elif op.endswith(('_exists', '_probe')):
                    if result > 1:
                        errors['invalid_reply'] += 1
                    else:
                        exists += result
                else:
                    expected = sum(sizes[i])
                    if op == 'load_get' and result != expected:
                        errors['short_read' if result < expected else 'size_mismatch'] += 1
                    else:
                        payload += expected
            if errors:
                reason = 'mixed' if len(errors) > 1 else 'key_error'
        failed = sum(errors.values())
        if reason == 'timeout':
            status = 'timeout'
        elif 0 < failed < count:
            status = 'partial_failure'
        else:
            status = 'error' if reason else 'ok'
        with self._lock:
            self.observe('mooncake_store_operation_time_seconds', elapsed, operation=op)
            self.inc('mooncake_store_operation_total', operation=op, status=status)
            self.inc('mooncake_store_operation_keys_total', count, operation=op)
            self.inc('mooncake_store_operation_failed_keys_total', failed, operation=op)
            if error is None and results is not None and len(results) == count:
                self.inc('mooncake_store_operation_successful_keys_total', count - failed, operation=op)
            if op.endswith(('_exists', '_probe')):
                self.inc('mooncake_store_existing_keys_total', exists, operation=op)
            else:
                self.inc('mooncake_store_operation_bytes_total', payload, operation=op)
            if reason:
                self.inc('mooncake_store_call_errors_total', operation=op, reason=reason)
            for code, n in errors.items():
                self.inc('mooncake_store_key_errors_total', n, operation=op, code=code)


def call_store(metrics, operation, method, keys, *args, **kwargs):
    """Observe SDK output before existing connector validation and fallback."""
    if not metrics:
        return method(keys, *args, **kwargs)
    started = time.perf_counter()
    try:
        results = method(keys, *args, **kwargs)
        if not isinstance(results, (list, tuple)):
            results = list(results)
    except Exception as exc:
        metrics.record(operation, len(keys), time.perf_counter() - started, error=exc)
        raise
    metrics.record(operation, len(keys), time.perf_counter() - started, results, args[1] if args else None)
    return results
