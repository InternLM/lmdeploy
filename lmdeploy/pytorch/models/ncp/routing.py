# Copyright (c) OpenMMLab. All rights reserved.
"""Explicit Self-MUDD, Cross-MUDD and concept injection modules."""
from torch import nn

from lmdeploy.pytorch.backends.mudd import CrossMuddBuildSpec, CrossMuddWeights, SelfMuddBuildSpec, SelfMuddWeights
from lmdeploy.pytorch.nn.concept_injection import ConceptInjection
from lmdeploy.pytorch.nn.mudd import CrossMudd, SelfMudd

from .layers import NCPNorm, make_linear, make_parameter, refresh_buffer


class NCPSelfRoute(nn.Module):

    def __init__(self, config, index, depth, dtype, device, stage='encoder'):
        super().__init__()
        self.num_sources = 2 + index // config.self_mudd_block_size
        self.compute_streams = 1 if index == depth - 1 else 4
        self.eps = config.mudd_epsilon
        width = self.compute_streams * self.num_sources
        self.source_norm = NCPNorm(config.hidden_size, self.eps, 'mudd', dtype, device)
        self.router_norm = NCPNorm(config.hidden_size, self.eps, 'mudd', dtype, device)
        self.post_norm = make_parameter((self.compute_streams, config.hidden_size), dtype, device)
        self.router_w1 = make_linear(config.hidden_size, width, dtype, device)
        self.router_w2 = make_linear(width, width, dtype, device)
        self.static_weight = make_parameter((self.compute_streams, self.num_sources), dtype, device)
        for name in ('router_gain', 'source_gain', 'post_gain'):
            self.register_buffer(name, None, persistent=False)
        self.operator = SelfMudd(SelfMuddBuildSpec(self.num_sources, self.compute_streams, self.eps,
                                                   clock='concept' if stage == 'predictor' else 'text'))

    def prepare_router_weights(self):
        refresh_buffer(self, 'router_gain', self.router_norm.weight + 1.0)
        refresh_buffer(self, 'source_gain', self.source_norm.weight + 1.0)
        refresh_buffer(self, 'post_gain', self.post_norm + 1.0)
        self.operator.prepare_route_weights(self._weights())

    def _weights(self):
        return SelfMuddWeights(self.router_norm.weight, self.source_norm.weight, self.router_w1.weight,
                               self.router_w2.weight, self.static_weight, self.post_norm,
                               self.router_gain, self.source_gain, self.post_gain)

    def forward(self, current, history, decoding=False, input_norm=None):
        if len(history) + 1 != self.num_sources or any(x.shape != current.shape for x in history):
            raise ValueError('Self-MUDD history must contain the configured depth sources at the same positions.')
        if current.ndim != 2:
            raise ValueError('Self-MUDD expects rank-2 packed hidden rows.')
        if not len(current):
            return (current,) * 4
        return self.operator(current, history, self._weights(), decoding=decoding, input_norm=input_norm)


class NCPCrossRoute(nn.Module):

    def __init__(self, config, num_sources, dtype, device, stage='predictor'):
        super().__init__()
        self.num_sources = num_sources
        self.materialize_projection = stage == 'decoder'
        self.eps = config.cross_mudd_epsilon
        width = 4 * num_sources
        self.router_norm_weight = make_parameter((config.hidden_size,), dtype, device)
        self.source_norm_weight = make_parameter((config.hidden_size,), dtype, device)
        self.post_norm_weight = make_parameter((4, config.hidden_size), dtype, device)
        self.gate_param = make_parameter((4,), dtype, device)
        self.static_logits = make_parameter((4, num_sources), dtype, device)
        self.router_w1 = make_linear(config.hidden_size, width, dtype, device)
        self.router_w2 = make_linear(width, width, dtype, device)
        for name in ('router_gain', 'source_gain', 'post_gain'):
            self.register_buffer(name, None, persistent=False)
        self.operator = CrossMudd(CrossMuddBuildSpec(self.eps, self.materialize_projection))

    def prepare_router_weights(self):
        refresh_buffer(self, 'router_gain', self.router_norm_weight + 1.0)
        refresh_buffer(self, 'source_gain', self.source_norm_weight + 1.0)
        refresh_buffer(self, 'post_gain', self.post_norm_weight + 1.0)
        self.operator.prepare_route_weights(self._weights())

    def _weights(self):
        return CrossMuddWeights(self.router_norm_weight, self.source_norm_weight, self.router_w1.weight,
                                self.router_w2.weight, self.static_logits, self.post_norm_weight, self.gate_param,
                                self.router_gain, self.source_gain, self.post_gain)

    def forward(self, current, sources, streams, reciprocal, decoding=False, source_rows=None):
        if len(sources) != self.num_sources:
            raise ValueError('Cross-MUDD source count differs from its configured bank.')
        if not len(current):
            return streams
        return self.operator(current, sources, streams, reciprocal, self._weights(), decoding=decoding,
                             source_rows=source_rows)


class NCPConceptInjection(nn.Module):

    def __init__(self, config, dtype, device):
        super().__init__()
        self.norm = NCPNorm(config.hidden_size, config.concept_route_epsilon, 'mudd', dtype, device)
        self.operator = ConceptInjection()
        self.final_diag = make_parameter((config.hidden_size,), dtype, device)


    def prepare_norm_gain(self):
        refresh_buffer(self.norm, 'gain', self.norm.weight + 1.0)
        if self.norm.gain is not None:
            self.operator.prepare_weights(self.norm.gain, self.final_diag, prepared_scale=True)
        else:
            self.operator.prepare_weights(self.norm.weight, self.final_diag, prepared_scale=False)

    def forward(self, concept):
        gain = self.norm.gain
        if gain is not None:
            return self.operator(concept, gain, self.final_diag, prepared_scale=True)
        return self.operator(concept, self.norm.weight, self.final_diag)

    def inject_into(self, streams, concept):
        gain = self.norm.gain
        if gain is not None:
            return self.operator.add_into(streams, concept, gain, self.final_diag, prepared_scale=True)
        return self.operator.add_into(streams, concept, self.norm.weight, self.final_diag)


class NCPRoutes(nn.Module):
    """Each self route is registered once, independently of stage execution."""

    def __init__(self, config, dtype, device):
        super().__init__()
        self.routes = nn.ModuleDict({
            stage: nn.ModuleList(NCPSelfRoute(config, index, getattr(config, f'{stage}_layers'), dtype, device, stage)
                                 for index in range(getattr(config, f'{stage}_layers')))
            for stage in ('encoder', 'predictor', 'decoder')
        })
