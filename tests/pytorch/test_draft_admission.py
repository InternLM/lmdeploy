# Copyright (c) OpenMMLab. All rights reserved.
"""Admission rules that keep SWA-dependent capabilities honest."""
from types import SimpleNamespace as NS

import pytest
import torch

from lmdeploy.pytorch.spec_decode.dflash_utils import supports_draft_decode


def _cache(**overrides):
    values = dict(block_size=64, enable_prefix_caching=True, use_mooncake_store=False,
                  compact_state_capacity=object(), prefix_cache_decode_store_last_only=False)
    values.update(overrides)
    return NS(**values)


def _spec(width, **overrides):
    values = dict(method='dflash', num_speculative_tokens=width - 1, enable_adaptive_verification=False)
    values.update(overrides)
    return NS(**values)


def test_draft_decode_width_is_bounded_by_the_page():
    assert supports_draft_decode(_cache(), _spec(4))
    assert supports_draft_decode(_cache(block_size=32), _spec(32))
    # A width that spans more than one page is not a decodable fixed-width draft.
    assert not supports_draft_decode(_cache(block_size=32), _spec(40))
    assert not supports_draft_decode(_cache(), _spec(1))


def test_draft_decode_requires_compact_state():
    assert not supports_draft_decode(_cache(compact_state_capacity=None), _spec(4))


def test_swa_dependent_capabilities_are_not_silently_downgraded():
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    exc = ValueError('Unsupported SWA layer layout')

    def decide(**config):
        return ExecutorBase._disable_draft_swa(NS(cache_config=NS(**config)), exc)

    base = dict(prefix_cache_decode_save_first=False, prefix_cache_decode_state_interval=0,
                prefill_save_alignment=64, needs_prefix_cache_identity=True)
    # The 64-token alignment was admitted for draft SWA; without it keep the error.
    with pytest.raises(ValueError, match='require draft SWA'):
        decide(**base)
    with pytest.raises(ValueError, match='require draft SWA'):
        decide(**dict(base, prefix_cache_decode_save_first=True))
    with pytest.raises(ValueError, match='require draft SWA'):
        decide(**dict(base, prefix_cache_decode_state_interval=1024))
    # A plain DFlash2 config (or disabled prefix cache & store) still degrades to the upstream path.
    assert decide(**dict(base, prefill_save_alignment=1024)) is None
    assert decide(**dict(base, needs_prefix_cache_identity=False)) is None


def test_reset_graph_state_drops_plan_and_aliases():
    from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash

    proposer = DFlash.__new__(DFlash)
    proposer._context_kv = object()
    proposer._draft_aliases = torch.zeros(1)
    proposer.reset_graph_state()
    assert proposer._context_kv is None and proposer._draft_aliases is None


def test_warmup_rebuilds_a_stale_plan(monkeypatch):
    from lmdeploy.pytorch.spec_decode.proposers import context_kv as context_kv_module
    from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash

    calls = {}

    class _Plan:
        fused_kernel = True

        def __init__(self, model, cache):
            calls['new'] = calls.get('new', 0) + 1
            self.generation = calls['new']

        @staticmethod
        def supported(model, cache):
            return True

        def matches(self, model, cache):
            # The first plan was captured against the previous weights.
            return self.generation > 1

        def capture(self, model, inputs, hidden, ring):
            calls['capture'] = calls.get('capture', 0) + 1

    monkeypatch.setattr(context_kv_module, 'ContextKV', _Plan)
    proposer = DFlash.__new__(DFlash)
    proposer._context_kv = _Plan(object(), object())  # captured against old weights
    proposer.num_speculative_tokens = 3
    proposer.specdecode_config = NS(enable_adaptive_verification=False)
    proposer._draft_model = lambda: object()
    proposer._prepare_context_materialization = lambda inputs, extra: (inputs, torch.zeros(1), None, None)
    proposer._build_query_inputs = lambda inputs, lengths, tokens, query_start_positions=None: inputs
    proposer._materialize_context = lambda *args, **kwargs: None
    monkeypatch.setattr('lmdeploy.pytorch.spec_decode.proposers.dflash.prepare_query',
                        lambda proposer, inputs, cache_engine: inputs)
    inputs = NS(block_offsets=torch.zeros(1, 1, dtype=torch.long), seq_length=torch.ones(1, dtype=torch.long),
                max_q_seqlen=1, target_hidden_states=torch.zeros(1), is_decoding=True,
                input_ids=torch.zeros(1, 1, dtype=torch.long))
    cache_engine = NS(gpu_cache=[object()], cache_config=NS(block_size=64))
    proposer.prepare_warmup_forward(inputs, cache_engine)
    assert calls == {'new': 2, 'capture': 1}


def test_registration_slots_never_overlap():
    from lmdeploy.pytorch.kv_connector.mooncake.store.worker import _registration_slots

    slots, total = _registration_slots((10, 4, 2, 1, 3))
    flat = [index for segment in slots for index in segment]
    assert flat == list(range(1, total + 1)) and total == 20
    slots, total = _registration_slots((0, 0, 0, 0, 1))
    assert slots[-1] == range(1, 2) and total == 1


def test_av_admits_mooncake_store_and_swa_while_rejecting_disagg():
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch.config import CacheConfig, DistConfig
    from lmdeploy.pytorch.spec_decode.dflash_utils import validate_adaptive_verification_config

    store_cfg = {'kv_connector': 'MooncakeStoreConnector', 'kv_role': 'kv_both',
                 'kv_connector_extra_config': {'cache_prefix': 'test-av-store'}}
    engine = PytorchEngineConfig(kv_transfer_config=store_cfg)
    cache = CacheConfig(32, 64, 0, 8, kv_transfer_config=engine.kv_transfer_config)
    validate_adaptive_verification_config(engine, cache, DistConfig())

    disagg_cfg = {'kv_connector': 'MooncakeConnector', 'kv_role': 'kv_both'}
    engine_disagg = PytorchEngineConfig(kv_transfer_config=disagg_cfg)
    cache_disagg = CacheConfig(32, 64, 0, 8, kv_transfer_config=engine_disagg.kv_transfer_config)
    with pytest.raises(ValueError, match='KV transfer'):
        validate_adaptive_verification_config(engine_disagg, cache_disagg, DistConfig())
    assert supports_draft_decode(_cache(use_mooncake_store=True), _spec(8, enable_adaptive_verification=True))
