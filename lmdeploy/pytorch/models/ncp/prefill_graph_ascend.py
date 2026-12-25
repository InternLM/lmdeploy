# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend NCP stage-local piecewise prefill plans (Phase-1 minimal form).

Mirrors ``.prefill_graph`` (CUDA) minus ``ColdGatedDeltaGraphs``: on ascend
the Hopper-gated cold GDN graphs are unavailable, so every GDN attention core
keeps its whole-``_forward`` eager boundary as well (Attempt+ form). Phase-1
validates the NPU runtime lifecycle (capture -> replay -> bit identity), not
host-cost benefits; Phase-2 splits the MLA projection and brings GDN in-graph
with a static metadata binder.

Fail-soft contract: no plan / bucket mismatch / capture failure -> the plain
eager stack path. A capture failure poisons only its bucket (plans reset);
poisoning can only happen while ``is_preparing_prefill()`` is true, so
serving never re-captures and never double-advances state.
"""
from dataclasses import replace

from lmdeploy.pytorch.backends.ascend.graph_runner.piecewise import (
    PiecewiseGraphBuild,
    PiecewiseGraphManager,
    graph_buckets,
    piecewise_graph_execution,
    trace_piecewise_npu_graph,
)
from lmdeploy.pytorch.backends.graph_runner import is_preparing_prefill
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

# Phase-1 default: one bucket at 1024 text rows (the b1 engine prefill).
DEFAULT_GRAPH_BUCKETS = (1024, )


class AscendNCPStageGraph:
    """Capture and replay the graphable parts of one NCP prefill stage."""

    def __init__(self, stack, routes, max_tokens):
        for layer in stack.layers:
            layer.attention.enable_piecewise_cuda_graph()
        self.stack = stack
        self.routes = routes
        self.max_tokens = max_tokens
        buckets = graph_buckets() or list(DEFAULT_GRAPH_BUCKETS)
        self.buckets = sorted({size for size in buckets if size <= max_tokens} or {max_tokens})
        self.manager = PiecewiseGraphManager(self)
        self._dead_buckets: set[int] = set()

    def reset(self):
        """Discard this stage's prepared graph plans."""
        self.manager.reset()
        self._dead_buckets.clear()

    def __call__(self, rows, routes, layout, gdn, mla, states, blocks, workspace, banks=(), aligned=None,
                 concept_rows=None):
        stack = self.stack

        def eager():
            return stack(rows, routes, layout, gdn, mla, states, blocks, workspace, banks, aligned, concept_rows)

        n = len(rows)
        if not 0 < n <= self.max_tokens:
            return eager()
        bucket = self._bucket(n)
        if bucket is None or bucket in self._dead_buckets:
            return eager()
        if not self.manager.has_plan(bucket) and not is_preparing_prefill():
            return eager()
        frame = dict(gdn=gdn, mla=mla, states=states, blocks=blocks, workspace=workspace)
        inputs = (rows, *(s for bank in banks for s in bank))
        if aligned is not None:
            inputs += (aligned,)
        capacities = [bucket] * len(inputs)
        if concept_rows is not None:
            # A request of q text rows touches at most (q + 6) // 4 source rows,
            # including its incoming latest. The capacity also covers mixed phases.
            capacity = min(bucket, (bucket + 6 * workspace.max_requests) // 4)
            if len(aligned) > capacity:
                return eager()
            capacities[-(1 + len(banks[-1])):] = [capacity] * (1 + len(banks[-1]))
            inputs += (concept_rows,)
            capacities.append(bucket)
        args = dict(inputs=inputs, capacities=capacities, indexed=concept_rows is not None,
                    layout=replace(layout, num_rows=bucket), frame=frame)
        with piecewise_graph_execution(n, bucket):
            try:
                if self.manager.has_plan(bucket):
                    result = self.manager.replay(bucket, args)
                else:
                    result = self.manager.prepare(bucket, args)
            except Exception as e:
                # Fail-soft: this bucket never captures again. Only reachable
                # during engine preparation (see module docstring).
                self._dead_buckets.add(bucket)
                self.manager.reset()
                logger.warning(f'NCP ascend piecewise capture failed for bucket={bucket} '
                               f'stage={stack.stage}, falling back to eager: {e!r}')
                return eager()
        hidden, sources = result
        return hidden[:n], tuple(s[:n] for s in sources)

    def execution_rows(self, rows, resumed):
        """Count the rows the current graph or eager fallback would execute."""
        bucket = self._bucket(rows)
        return bucket if bucket is not None and self.manager.has_plan(bucket) else rows

    def _bucket(self, rows):
        sizes = self.buckets
        return next((size for size in sizes if rows <= size), None)

    def get_capture_token_sizes(self):
        """Return this stage's capture sizes in its own row kind."""
        return list(self.buckets)

    def get_piecewise_graph_descriptor(self, context, kwargs):
        """Select the smallest capture bucket that fits this stage's rows."""
        return self._bucket(len(kwargs['rows']))

    def _forward(self, args, inputs, frame):
        banks = []
        start = 1
        for group in self.stack.cross_route_groups:
            stop = start + group[0].num_sources
            banks.append(inputs[start:stop])
            start = stop
        aligned = inputs[start] if self.stack.concept_routes is not None else None
        concept_rows = inputs[-1] if args['indexed'] else None
        return self.stack(inputs[0], self.routes, args['layout'], frame['gdn'], frame['mla'],
                          frame['states'], frame['blocks'], frame['workspace'], banks, aligned, concept_rows)

    @staticmethod
    def _inputs(bucket, args):
        padded = []
        for x, capacity in zip(args['inputs'], args['capacities']):
            y = x.new_zeros((capacity, *x.shape[1:]))
            y[:len(x)].copy_(x)
            padded.append(y)
        return padded

    def warmup(self, bucket, args):
        """Warm stateless kernels before capture without advancing request
        caches."""
        # Only warm stateless kernels. Live eager boundaries advance state
        # exactly once, when the graph builder materializes the first result.
        self._forward(args, self._inputs(bucket, args), dict.fromkeys(args['frame']))

    def build(self, bucket, args, bridges, stream):
        """Trace the padded stage with live cache operations at graph
        boundaries."""
        inputs = self._inputs(bucket, args)
        graph = trace_piecewise_npu_graph(lambda *xs: self._forward(args, xs, args['frame']), inputs,
                                          warmup_iterations=0, bridge_pool=bridges,
                                          frame_inputs=args['frame'], stream=stream)
        return PiecewiseGraphBuild(plan=graph, output=graph.output)

    def replay(self, graph, args):
        """Refresh the live input rows and replay with the current cache
        bindings."""

        def bind(static):
            for dst, src in zip(static, args['inputs']):
                dst[:len(src)].copy_(src)

        return graph.replay_with_input_binder(bind, frame_inputs=args['frame'])
