# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Destination-specific GPTQ hot-update normalization tests."""

from types import SimpleNamespace

import torch

from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
from lmdeploy.turbomind.gptq_repack import unpack_u4_lsb


class _QuantConfig:

    def __init__(self, checkpoint_format, sym=True, normalize=True):
        self.quant_method = 'gptq'
        self.checkpoint_format = checkpoint_format
        self._sym = sym
        self._normalize = normalize

    def load_normalize(self):
        return self._normalize

    def get(self, key, default=None):
        return self._sym if key == 'sym' else default


class _Target:

    def __init__(self):
        self.loaded = []

    def rename_weight(self, name):
        return name

    def load_weights(self, weights):
        self.loaded.extend(weights)

    def named_modules(self):
        return iter(())


def _raw_gptq(prefix):
    packed_eights = torch.full((16, 8), -2004318072, dtype=torch.int32)
    scales = torch.ones(1, 8)
    qzeros = torch.full((1, 1), -2004318072, dtype=torch.int32)
    return [(f'{prefix}qweight', packed_eights), (f'{prefix}scales', scales),
            (f'{prefix}qzeros', qzeros)]


def _agent(main_format='gptq', draft_format='gptq_v2'):
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.model_config = SimpleNamespace(quant_config=_QuantConfig(main_format))
    agent.spec_agent = SimpleNamespace(model_config=SimpleNamespace(
        quant_config=_QuantConfig(draft_format)))
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent._ct_normalize_state = None
    agent._gptq_normalize_state = None
    return agent


def test_hot_update_uses_each_destinations_checkpoint_format():
    agent = _agent()
    target = _Target()

    main = dict(agent._renamed_update_weights(_raw_gptq('main.'), target, 'main'))
    draft = dict(agent._renamed_update_weights(_raw_gptq('draft.'), target, 'draft'))

    assert torch.equal(unpack_u4_lsb(main['main.qzeros']), torch.full((1, 1, 8), 9))
    assert torch.equal(unpack_u4_lsb(draft['draft.qzeros']), torch.full((1, 1, 8), 8))


def test_hot_update_uses_each_destinations_normalization_setting():
    agent = _agent()
    agent.model_config.quant_config = None
    target = _Target()

    draft = dict(agent._renamed_update_weights(_raw_gptq('draft.'), target, 'draft'))

    assert draft['draft.qweight'].shape == (128, 1)


def test_hot_update_finalizes_each_destinations_checkpoint_format(monkeypatch):
    import lmdeploy.pytorch.engine.model_agent.agent as agent_module
    agent = _agent()
    main_target = _Target()
    draft_target = _Target()
    agent.patched_model = SimpleNamespace(get_model=lambda: main_target,
                                          get_prefill_warmup_token_sizes=lambda: [])
    agent.spec_agent.get_model = lambda: draft_target
    agent.state = SimpleNamespace(is_sleeping=True)
    agent.reset_graph_runner = lambda: None
    # Real agents initialize the flag in __init__; the __new__ double must
    # match before _finalize_updated_weights reads it.
    agent._weight_update_mutated = False

    formats = []
    finalize = agent_module.finalize_gptq_weights

    def record_format(state, checkpoint_format='gptq', sym=True):
        formats.append((checkpoint_format, sym))
        return finalize(state, checkpoint_format=checkpoint_format, sym=sym)

    monkeypatch.setattr(agent_module, 'finalize_gptq_weights', record_format)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)

    for tag, target in [('main', main_target), ('draft', draft_target)]:
        partial = _raw_gptq(f'{tag}.')[:2]
        assert agent._renamed_update_weights(partial, target, tag) == []
    agent._finalize_updated_weights()

    assert formats == [('gptq', True), ('gptq_v2', True)]


def test_hot_update_ct_skips_gptq_normalizer_and_clones():
    from lmdeploy.turbomind import ct_repack

    agent = _agent()
    agent.model_config.quant_config.quant_method = 'compressed-tensors'
    target = _Target()
    packed, scale, _ = ct_repack.quantize_ct(torch.randn(32, 128))
    buf = packed.clone()
    assert agent._renamed_update_weights([('x.weight_packed', buf)], target, 'main') == []
    assert agent._gptq_normalize_state is None
    buf.fill_(0)
    out = dict(agent._renamed_update_weights([('x.weight_scale', scale)], target, 'main'))
    ref_qw, _, _ = ct_repack.ct_to_awq(packed, scale)
    assert torch.equal(out['x.qweight'], ref_qw)
    assert agent._gptq_normalize_state is None
