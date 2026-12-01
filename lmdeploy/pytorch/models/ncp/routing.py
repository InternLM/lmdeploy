# Copyright (c) OpenMMLab. All rights reserved.
"""Explicit Self-MUDD, Cross-MUDD and concept injection modules."""
import torch
from torch import nn

from lmdeploy.pytorch.backends.mudd import CrossMuddBuildSpec, CrossMuddWeights, SelfMuddBuildSpec, SelfMuddWeights
from lmdeploy.pytorch.configurations.ncp import uses_xtuner
from lmdeploy.pytorch.nn.concept_injection import ConceptInjection
from lmdeploy.pytorch.nn.mudd import CrossMudd, SelfMudd

from .layers import NCPNorm, make_linear, make_parameter, refresh_buffer


class NCPSelfRoute(nn.Module):

    def __init__(self, config, index, depth, dtype, device, stage='encoder'):
        super().__init__()
        self.num_sources = 2 + index // config.self_mudd_block_size
        self.compute_streams = 1 if index == depth - 1 else 4
        self.round_router_projection = self.compute_streams == 1 or (stage != 'predictor' and self.num_sources > 2)
        self.eps = config.mudd_epsilon
        width = self.compute_streams * self.num_sources
        self.source_norm = NCPNorm(config.hidden_size, self.eps, 'mudd', dtype, device)
        self.router_norm = NCPNorm(config.hidden_size, self.eps, 'mudd', dtype, device)
        self.post_norm = make_parameter((self.compute_streams, config.hidden_size), dtype, device)
        self.router_w1 = make_linear(config.hidden_size, width, dtype, device)
        self.router_w2 = make_linear(width, width, dtype, device)
        self.static_weight = make_parameter((self.compute_streams, self.num_sources), dtype, device)
        self.operator = SelfMudd(SelfMuddBuildSpec(self.num_sources, self.compute_streams,
                                                  self.round_router_projection, self.eps, uses_xtuner(config),
                                                   clock='concept' if stage == 'predictor' else 'text'))


    def prepare_router_weights(self):
        refresh_buffer(self, 'router_gain', self.router_norm.weight + 1.0)
        refresh_buffer(self, 'source_gain', self.source_norm.weight + 1.0)
        refresh_buffer(self, 'post_gain', self.post_norm + 1.0)
        self.operator.prepare_prefill_weights(self.router_w1.weight, self.router_w2.weight)
        packed = self.operator.prepare_decode_weights(self.router_w1.weight)
        if packed is not None:
            refresh_buffer(self, 'packed_decode_w1', packed)
        if self.compute_streams == 1 and self.num_sources in (3, 5):
            weight = self.router_w1.weight
            refresh_buffer(self, 'padded_router_w1', torch.nn.functional.pad(weight, (0, 0, 0, 8 - weight.size(0))))

    def forward(self, current, history, decoding=False, input_norm=None):
        if len(history) + 1 != self.num_sources or any(x.shape != current.shape for x in history):
            raise ValueError('Self-MUDD history must contain the configured depth sources at the same positions.')
        if (current.ndim != 2 or current.shape[-1] != 4096 or current.dtype != torch.bfloat16
                or not current.is_cuda or self.eps != 1e-6 or not 2 <= self.num_sources <= 5):
            raise ValueError('Self-MUDD requires CUDA BF16 packed rows with width 4096 and epsilon 1e-6.')
        if not len(current):
            return (current,) * 4
        weights = SelfMuddWeights(self.router_norm.weight, self.source_norm.weight, self.router_w1.weight,
                                  self.router_w2.weight, self.static_weight, self.post_norm,
                                  getattr(self, 'router_gain', None), getattr(self, 'source_gain', None),
                                  getattr(self, 'post_gain', None), getattr(self, 'padded_router_w1', None),
                                  getattr(self, 'packed_decode_w1', None))
        return self.operator(current, history, weights, decoding=decoding, input_norm=input_norm)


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
        self.register_buffer('padded_router_w1', None, persistent=False)
        self.operator = CrossMudd(CrossMuddBuildSpec(self.eps, self.materialize_projection, uses_xtuner(config)))


    def prepare_router_projection(self):
        """Pack static decoder W1 once per complete XTuner weight load."""
        weight = self.router_w1.weight
        refresh_buffer(self, 'padded_router_w1', torch.nn.functional.pad(weight, (0, 0, 0, -weight.size(0) % 8)))

    def prepare_router_weights(self):
        refresh_buffer(self, 'router_gain', self.router_norm_weight + 1.0)
        refresh_buffer(self, 'source_gain', self.source_norm_weight + 1.0)
        refresh_buffer(self, 'post_gain', self.post_norm_weight + 1.0)
        refresh_buffer(self, 'float_w2', self.router_w2.weight.float())
        refresh_buffer(self, 'float_logits', self.static_logits.float())
        refresh_buffer(self, 'gate_gain', self.gate_param.float().tanh())
        if self.num_sources == 5:
            # The indexed decoder mixes five entries in each eight-lane softmax group.
            padded = torch.nn.functional.pad(self.float_w2.reshape(4, 5, 20), (0, 0, 0, 3))
            refresh_buffer(self, 'indexed_w2', padded.reshape(32, 20).T.contiguous())
            refresh_buffer(self, 'indexed_logits', torch.nn.functional.pad(self.float_logits, (0, 3)))
        if self.materialize_projection:
            self.prepare_router_projection()

    def _weights(self):
        return CrossMuddWeights(self.router_norm_weight, self.source_norm_weight, self.router_w1.weight,
                               self.router_w2.weight, self.static_logits, self.post_norm_weight, self.gate_param,
                                self.padded_router_w1, getattr(self, 'router_gain', None),
                                getattr(self, 'source_gain', None), getattr(self, 'post_gain', None),
                               getattr(self, 'float_w2', None), getattr(self, 'float_logits', None),
                               getattr(self, 'gate_gain', None), getattr(self, 'indexed_w2', None),
                               getattr(self, 'indexed_logits', None))

    def route_weights(self, current, reciprocal):
        if (current.ndim != 2 or reciprocal.shape != (*current.shape[:-1], 1)
                or current.dtype != torch.bfloat16 or not current.is_cuda):
            raise ValueError('Cross-MUDD requires CUDA BF16 packed rows and a shared per-row reciprocal.')
        return self.operator.route_weights(current, reciprocal, self._weights())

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
        self.operator = ConceptInjection() if uses_xtuner(config) else None
        self.final_diag = make_parameter((config.hidden_size,), dtype, device)


    def forward(self, concept):
        if self.operator is not None:
            return self.operator(concept, self.norm.weight, self.final_diag)
        return self.norm(concept) * self.final_diag


class NCPRoutes(nn.Module):
    """Each self route is registered once, independently of stage execution."""

    def __init__(self, config, dtype, device):
        super().__init__()
        self.routes = nn.ModuleDict({
            stage: nn.ModuleList(NCPSelfRoute(config, index, getattr(config, f'{stage}_layers'), dtype, device, stage)
                                 for index in range(getattr(config, f'{stage}_layers')))
            for stage in ('encoder', 'predictor', 'decoder')
        })
