# Copyright (c) OpenMMLab. All rights reserved.
"""Explicit in-place weight refresh hooks (no _version / global cache leaks)."""
from types import SimpleNamespace

import torch

from lmdeploy.pytorch.backends.default import mla_projection as mla_mod
from lmdeploy.pytorch.backends.default.concept_injection import DefaultConceptInjectionImpl
from lmdeploy.pytorch.backends.default.residual_mlp import DefaultResidualMLPImpl


def test_residual_mlp_scale_cache_refresh():
    impl = DefaultResidualMLPImpl()
    a = torch.zeros(4)
    p = torch.ones(4)
    m = torch.full((4, ), 2.0)
    with torch.inference_mode():
        impl.prepare_weights(a, p, m)
        ptrs = [t.data_ptr() for t in impl._scales_f32_cache]
        a.data.copy_(torch.ones(4))
        impl.prepare_weights(a, p, m)
        assert [t.data_ptr() for t in impl._scales_f32_cache] == ptrs
        assert torch.equal(impl._scale_f32(a, 0), torch.ones(4))


def test_concept_injection_cache_refresh():
    impl = DefaultConceptInjectionImpl()
    weight = torch.zeros(4)
    diagonal = torch.ones(4)
    with torch.inference_mode():
        impl.prepare_weights(weight, diagonal, prepared_scale=True)
        ptr = impl._scale_f32.data_ptr()
        weight.data.copy_(torch.full((4, ), 3.0))
        impl.prepare_weights(weight, diagonal, prepared_scale=True)
        assert impl._scale_f32.data_ptr() == ptr
        assert torch.equal(impl._scale_f32, torch.full((4, ), 3.0))


def test_mla_contig_value_weight_per_impl_cache_and_refresh(monkeypatch):
    # No module-global id()-keyed cache (leaked under inference_mode views).
    assert not hasattr(mla_mod, '_CONTIG_WEIGHT_CACHE')
    heads, qk_dim, pos_dim, v_dim, rank = 2, 4, 4, 4, 8
    q_up = torch.zeros((heads * (qk_dim + pos_dim), 8), dtype=torch.bfloat16)
    kv_up = torch.randn((heads * (qk_dim + v_dim), rank), dtype=torch.bfloat16)
    weights = SimpleNamespace(
        q_pos_norm=torch.zeros(pos_dim),
        q_content_norm=torch.zeros(qk_dim),
        q_up=q_up,
        kv_norm=torch.zeros(rank),
        kv_up=kv_up,
    )
    impl = mla_mod.DefaultMLAProjectionImpl()
    from lmdeploy.pytorch import envs as _envs
    monkeypatch.setattr(_envs, 'ncp_mla_contig_weights', True)
    with torch.inference_mode():
        first = impl._value_weight_t(weights)
        ptr = first.data_ptr()
        second = impl._value_weight_t(weights)
        assert second.data_ptr() == ptr
        kv_up.data.copy_(torch.ones_like(kv_up))
        impl.prepare_weights(weights)
        assert impl._value_weight_t(weights).data_ptr() == ptr
        torch.testing.assert_close(impl._value_weight_t(weights).float(),
                                   torch.ones(heads, rank, v_dim))


def test_weight_cache_refresh_stability_20_rounds_under_inference_mode():
    impl = DefaultResidualMLPImpl()
    a = torch.zeros(4)
    p = torch.zeros(4)
    m = torch.zeros(4)
    with torch.inference_mode():
        impl.prepare_weights(a, p, m)
        ptrs = [t.data_ptr() for t in impl._scales_f32_cache]
        for round_index in range(1, 21):
            a.data.copy_(torch.full((4, ), float(round_index)))
            p.data.copy_(torch.full((4, ), float(round_index + 1)))
            m.data.copy_(torch.full((4, ), float(round_index + 2)))
            impl.prepare_weights(a, p, m)
            assert [t.data_ptr() for t in impl._scales_f32_cache] == ptrs
            assert torch.equal(impl._scale_f32(a, 0), torch.full((4, ), float(round_index)))
            assert torch.equal(impl._scale_f32(p, 1), torch.full((4, ), float(round_index + 1)))
            assert torch.equal(impl._scale_f32(m, 2), torch.full((4, ), float(round_index + 2)))
