# Copyright (c) OpenMMLab. All rights reserved.
"""Stage-local NCP prefill plans with live attention and cache boundaries."""
from dataclasses import replace

from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
    PiecewiseGraphBuild,
    PiecewiseGraphManager,
    piecewise_graph_execution,
    trace_piecewise_cuda_graph,
)
from lmdeploy.pytorch.backends.graph_runner import is_preparing_prefill


class NCPStageGraph:
    """Capture and replay the graphable parts of one NCP prefill stage."""
    def __init__(self, stack, routes, max_tokens):
        self.stack = stack
        self.routes = routes
        self.max_tokens = max_tokens
        self.manager = PiecewiseGraphManager(self)

    def reset(self):
        """Discard this stage's prepared graph plans."""
        self.manager.reset()

    def __call__(self, rows, routes, layout, gdn, mla, states, blocks, workspace, banks=(), aligned=None):
        n = len(rows)
        if not 0 < n <= self.max_tokens:
            return self.stack(rows, routes, layout, gdn, mla, states, blocks, workspace, banks, aligned)
        # First bins preserve small phase tails. Large prefill plans have separate
        # text and predictor capacities, including the full engine token budget.
        bucket = self.get_piecewise_graph_descriptor(None, {'rows': rows})
        if not self.manager.has_plan(bucket) and not is_preparing_prefill():
            return self.stack(rows, routes, layout, gdn, mla, states, blocks, workspace, banks, aligned)
        frame = dict(gdn=gdn, mla=mla, states=states, blocks=blocks, workspace=workspace)
        inputs = (rows, *(s for bank in banks for s in bank))
        if aligned is not None:
            inputs += (aligned,)
        args = dict(inputs=inputs, layout=replace(layout, num_rows=bucket), frame=frame)
        with piecewise_graph_execution(n, bucket):
            if self.manager.has_plan(bucket):
                result = self.manager.replay(bucket, args)
            else:
                result = self.manager.prepare(bucket, args)
        hidden, sources = result
        return hidden[:n], tuple(s[:n] for s in sources)

    def get_capture_token_sizes(self):
        """Return capture sizes in text rows or, for the Predictor, concept
        rows."""
        divisor = 4 if self.stack.stage == 'predictor' else 1
        sizes = (1, 4, 16, 64, 256 // divisor, 512 // divisor, 768 // divisor, 1024 // divisor, self.max_tokens)
        return sorted({n for n in sizes if n <= self.max_tokens})

    def get_piecewise_graph_descriptor(self, context, kwargs):
        """Select the smallest capture bucket that fits this stage's packed
        rows."""
        rows = len(kwargs['rows'])
        return next((n for n in self.get_capture_token_sizes() if rows <= n), None)

    def _forward(self, args, inputs, frame):
        banks = []
        start = 1
        for group in self.stack.cross_route_groups:
            stop = start + group[0].num_sources
            banks.append(inputs[start:stop])
            start = stop
        aligned = inputs[start] if self.stack.concept_routes is not None else None
        return self.stack(inputs[0], self.routes, args['layout'], frame['gdn'], frame['mla'],
                          frame['states'], frame['blocks'], frame['workspace'], banks, aligned)

    @staticmethod
    def _inputs(bucket, args):
        padded = []
        for x in args['inputs']:
            y = x.new_zeros((bucket, x.shape[1]))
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
        graph = trace_piecewise_cuda_graph(lambda *xs: self._forward(args, xs, args['frame']), inputs,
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
