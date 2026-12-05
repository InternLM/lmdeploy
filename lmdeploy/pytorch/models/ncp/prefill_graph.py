# Copyright (c) OpenMMLab. All rights reserved.
"""Stage-local NCP prefill plans with live attention and cache boundaries."""
from dataclasses import replace

from lmdeploy.pytorch.backends.cuda.graph_runner.gated_delta import ColdGatedDeltaGraphs
from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
    PiecewiseGraphBuild,
    PiecewiseGraphManager,
    piecewise_graph_execution,
    trace_piecewise_cuda_graph,
)
from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaChunkMetadata
from lmdeploy.pytorch.backends.graph_runner import is_preparing_prefill
from lmdeploy.pytorch.kernels.cuda.utils import is_hopper

from .cache import NCPPrefillChunkPolicy
from .layers import NCPGatedDeltaNet

_MAX_PACKED_PREFILL_ROWS = 4096


def prefill_capture_sizes(max_tokens):
    """Text capacities used by both engine warmup and stage selection."""
    powers = (1 << i for i in range(5, max_tokens.bit_length()))
    return sorted({max_tokens, *(n for n in (1, 4, 16, *powers, 768) if n <= max_tokens)})


def packed_prefill_limit(max_batch, max_tokens):
    """Include the stage bucket containing the largest short packed batch."""
    target = min(_MAX_PACKED_PREFILL_ROWS, 128 * max_batch, max_tokens)
    return next(rows for rows in prefill_capture_sizes(max_tokens) if rows >= target)


def packed_prefill_samples(max_batch, max_tokens):
    """Bound startup by request capacity and two representative row
    densities."""
    for batch in (2, 4):
        if batch <= max_batch and batch * 128 <= max_tokens:
            yield (128,) * batch
            yield (127, 129) * (batch // 2)

    # The layer graph budget is bounded independently of the engine's chunk limit.
    # Warm a sparse and a dense batch at each existing row bucket. Intermediate
    # batch sizes reuse their metadata capacity at replay.
    if max_batch <= 4 or not is_hopper():
        return
    limit = packed_prefill_limit(max_batch, max_tokens)
    for rows in prefill_capture_sizes(max_tokens):
        if rows > limit:
            break
        if rows >= 32 * min(8, max_batch):
            sparse = max(8, 1 << ((rows - 1) // 128).bit_length())
            dense = 1 << ((rows // 32).bit_length() - 1)
            for batch in sorted({min(max_batch, sparse), min(max_batch, dense)}):
                width, remainder = divmod(rows, batch)
                lengths = (width + 1,) * remainder + (width,) * (batch - remainder)
                yield lengths
                if width >= 64 and width % 64 == 0 and not remainder:
                    # Cross a chunk boundary in half the requests, keeping total rows fixed.
                    yield (width - 1, width + 1) * (batch // 2) + (width,) * (batch % 2)


class NCPStageGraph:
    """Capture and replay the graphable parts of one NCP prefill stage."""
    def __init__(self, stack, routes, max_tokens, gdn_pool, *, max_packed_tokens=0):
        divisor = 4 if stack.stage == 'predictor' else 1
        self.cold_gdn = ColdGatedDeltaGraphs(min(max_tokens, 2048 // divisor), gdn_pool,
                                              max_packed_rows=max_packed_tokens // divisor)
        for layer in stack.layers:
            layer.attention.enable_piecewise_cuda_graph()
            if isinstance(layer.attention, NCPGatedDeltaNet):
                layer.attention.cold_prefill_graphs = self.cold_gdn
        self.stack = stack
        self.routes = routes
        self.max_tokens = max_tokens
        chunk_sizes = (rows // divisor for rows in NCPPrefillChunkPolicy.chunk_sizes)
        resume_sizes = (1, 4, 16, 64, 256 // divisor, 512 // divisor, 768 // divisor, 1024 // divisor,
                        *chunk_sizes, max_tokens)
        self.resume_sizes = sorted({size for size in resume_sizes if size <= max_tokens})
        self.manager = PiecewiseGraphManager(self)

    def reset(self):
        """Discard this stage's prepared graph plans."""
        self.manager.reset()
        self.cold_gdn.reset()

    def __call__(self, rows, routes, layout, gdn, mla, states, blocks, workspace, banks=(), aligned=None,
                 concept_rows=None):
        n = len(rows)
        if not 0 < n <= self.max_tokens:
            return self.stack(rows, routes, layout, gdn, mla, states, blocks, workspace, banks, aligned, concept_rows)
        # First bins preserve small phase tails. Large prefill plans have separate
        # text and predictor capacities, including the full engine token budget.
        bucket = self._bucket(n, isinstance(gdn, GatedDeltaChunkMetadata) and any(gdn.starts))
        if not self.manager.has_plan(bucket) and not is_preparing_prefill():
            return self.stack(rows, routes, layout, gdn, mla, states, blocks, workspace, banks, aligned, concept_rows)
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
                raise ValueError('Compact concept rows exceed the prefill graph capacity.')
            capacities[-(1 + len(banks[-1])):] = [capacity] * (1 + len(banks[-1]))
            inputs += (concept_rows,)
            capacities.append(bucket)
        args = dict(inputs=inputs, capacities=capacities, indexed=concept_rows is not None,
                    layout=replace(layout, num_rows=bucket), frame=frame)
        self.cold_gdn.bind(gdn, rows, bucket)
        with piecewise_graph_execution(n, bucket):
            if self.manager.has_plan(bucket):
                result = self.manager.replay(bucket, args)
            else:
                result = self.manager.prepare(bucket, args)
        hidden, sources = result
        return hidden[:n], tuple(s[:n] for s in sources)

    def _bucket(self, rows, resumed):
        sizes = self.resume_sizes if resumed else self.get_capture_token_sizes()
        return next((size for size in sizes if rows <= size), None)

    def execution_rows(self, rows, resumed):
        """Count the rows the current graph or eager fallback would execute."""
        bucket = self._bucket(rows, resumed)
        return bucket if bucket is not None and self.manager.has_plan(bucket) else rows

    def get_capture_token_sizes(self):
        """Return capture sizes in text rows or, for the Predictor, concept
        rows."""
        divisor = 4 if self.stack.stage == 'predictor' else 1
        return sorted({max(1, n // divisor) for n in prefill_capture_sizes(self.max_tokens * divisor)})

    def get_piecewise_graph_descriptor(self, context, kwargs):
        """Select the smallest capture bucket that fits this stage's packed
        rows."""
        rows = len(kwargs['rows'])
        return self._bucket(rows, False)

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
