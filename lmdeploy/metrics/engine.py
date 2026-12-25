# Copyright (c) OpenMMLab. All rights reserved.
"""Bounded CPU-only aggregates shared by paging and executor processes.

A poll copies cumulative data. Scrapes never contact a worker, and health polls never consume events. Only the API
process needs prometheus_client.
"""
import math
from bisect import bisect_left
from collections import defaultdict
from itertools import accumulate
from threading import RLock
from uuid import uuid4

_SECONDS = (.0001, .00025, .0005, .001, .002, .005, .01, .02, .05, .1, .2, .5, 1., 2., 5., 10., 30., 60.,
            120., 300., 600., 1800., math.inf)


def _bounds(name):
    if name.endswith('_bytes'):
        return tuple(2.**i for i in range(10, 37, 2)) + (math.inf,)
    if name.endswith('_segments'):
        return tuple(2.**i for i in range(0, 19, 2)) + (math.inf,)
    return _SECONDS


class EngineMetrics:
    """One writer group per scheduler or worker.

    Labels must be bounded enums.
    """

    def __init__(self):
        self._lock = RLock()
        self._epoch = uuid4().hex
        self._counters = defaultdict(int)
        self._gauges = {}
        self._histograms = {}

    def inc(self, name, value=1, **labels):
        """Add a delta to the counter for this label set."""
        with self._lock:
            self._counters[name, tuple(labels.items())] += value

    def counter(self, name, value, **labels):
        """Copy an existing cumulative total without consuming its state."""
        with self._lock:
            self._counters[name, tuple(labels.items())] = value

    def set(self, name, value, **labels):
        """Replace the current gauge reading for this label set."""
        with self._lock:
            self._gauges[name, tuple(labels.items())] = value

    def init_histogram(self, name, **labels):
        """Expose a zero baseline before the first observation of a supported
        operation."""
        with self._lock:
            self._histograms.setdefault((name, tuple(labels.items())), [0] * (len(_bounds(name)) + 1))

    def observe(self, name, value, **labels):
        """Add a finite, nonnegative sample to one bin and the running sum."""
        if value < 0 or not math.isfinite(value):
            return
        bounds = _bounds(name)
        key = name, tuple(labels.items())
        with self._lock:
            # Store disjoint bins and the exact sum. No per-request samples.
            values = self._histograms.get(key)
            if values is None:
                values = self._histograms[key] = [0] * (len(bounds) + 1)
            values[bisect_left(bounds, value)] += 1
            values[-1] += value

    def snapshot(self):
        """Copy the source epoch, cumulative measurements and current
        gauges."""
        with self._lock:
            return (self._epoch, [(name, labels, (value,)) for (name, labels), value in self._counters.items()]
                    + [(name, labels, tuple(values)) for (name, labels), values in self._histograms.items()],
                    [(name, labels, value) for (name, labels), value in self._gauges.items()])


class EngineCollector:
    """Merge snapshots by source before aggregating ranks, including
    restarts."""

    _name = 'lmdeploy:engine_metrics'

    def __init__(self, labels):
        self.labels = labels
        self._previous = {}
        self._totals = {}
        self._samples = {}

    def update(self, snapshots):
        """Accumulate per-source deltas and rebuild gauges for this poll.

        A new source epoch or a counter reset starts a fresh baseline without discarding previously exported totals.
        """
        # API event loop is the sole writer. Publish an immutable view to the scrape thread.
        gauges = defaultdict(int)
        for source, (epoch, rows, current) in snapshots.items():
            last_epoch, previous = self._previous.get(source, (None, {}))
            if epoch != last_epoch:
                previous = {}
            for name, labels, values in rows:
                key = name, labels
                baseline = previous.get(key)
                if baseline is None or any(v < old for v, old in zip(values, baseline, strict=True)):
                    baseline = (0,) * len(values)
                totals = self._totals.get(key, (0,) * len(values))
                self._totals[key] = tuple(t + (v - old) for t, v, old in zip(totals, values, baseline, strict=True))
                previous[key] = values
            self._previous[source] = epoch, previous
            for name, labels, value in current:
                gauges[name, labels] += value
        self._samples = {**self._totals, **gauges}

    def collect(self):
        """Export the latest snapshot with cumulative Prometheus buckets."""
        from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, HistogramMetricFamily

        families = {}
        for (name, labels), values in self._samples.items():
            histogram = isinstance(values, tuple) and len(values) > 1
            if name not in families:
                kind = (HistogramMetricFamily if histogram else
                        CounterMetricFamily if isinstance(values, tuple) else GaugeMetricFamily)
                families[name] = kind('lmdeploy:' + name, name.replace('_', ' '),
                                      labels=['model_name', 'engine', *(k for k, _ in labels)])
            family = families[name]
            tag_values = [*self.labels, *(v for _, v in labels)]
            if histogram:
                buckets = [('+Inf' if math.isinf(bound) else str(bound), count)
                           for bound, count in zip(_bounds(name), accumulate(values[:-1]), strict=True)]
                family.add_metric(tag_values, buckets, values[-1])
            else:
                family.add_metric(tag_values, values[0] if isinstance(values, tuple) else values)
        yield from families.values()
