# Copyright (c) OpenMMLab. All rights reserved.

import pytest
import torch
import triton

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA FLA kernels required')


def tuners():
    from fla.modules.l2norm import l2norm_fwd_kernel
    from fla.ops.gla.chunk import chunk_gla_fwd_kernel_o
    from fla.ops.kda.chunk_intra import chunk_kda_fwd_kernel_inter_solve_fused, chunk_kda_fwd_kernel_intra_sub_chunk
    from fla.ops.kda.gate import kda_gate_chunk_cumsum_vector_kernel
    from fla.ops.kda.wy_fast import recompute_w_u_fwd_kda_kernel
    from triton.runtime.autotuner import Autotuner
    result = []
    for kernel in [l2norm_fwd_kernel, kda_gate_chunk_cumsum_vector_kernel,
                   chunk_kda_fwd_kernel_intra_sub_chunk, chunk_kda_fwd_kernel_inter_solve_fused,
                   recompute_w_u_fwd_kda_kernel, chunk_gla_fwd_kernel_o]:
        while not isinstance(kernel, Autotuner):
            kernel = kernel.fn
        result.append(kernel)
    return result


@pytest.fixture(autouse=True)
def preserve_configs():
    saved = [(t, t.configs, dict(t.cache)) for t in tuners()]
    yield
    for tuner, configs, cache in saved:
        tuner.configs = configs
        tuner.cache.clear()
        tuner.cache.update(cache)


def test_kda_fixed_policy_all_forward_kernels():
    from lmdeploy.pytorch.backends.cuda.kda import _configure_invariant_kda_kernels
    _configure_invariant_kda_kernels()
    expected = [({'BT': 8}, 4, 3), ({'BS': 32}, 2, 3), ({}, 1, 2),
                ({'BK': 32}, 1, 3), ({}, 4, 2), ({'BK': 64, 'BV': 128}, 8, 2)]
    for tuner, (parameters, warps, stages) in zip(tuners(), expected):
        assert len(tuner.configs) == 1
        cfg = tuner.configs[0]
        assert cfg.kwargs == parameters and cfg.num_warps == warps and cfg.num_stages == stages


def test_single_config_overrules_wrong_cached_or_asset_winner(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.kda import _configure_invariant_kda_kernels
    _configure_invariant_kda_kernels()
    tuner = tuners()[0]
    wrong = triton.Config({'BT': 16}, num_warps=16, num_stages=3)
    monkeypatch.setattr(tuner, 'should_check_fla_cache', lambda key: True)
    monkeypatch.setattr(tuner, 'maybe_load_cached_config',
                        lambda key, **kwargs: tuner.cache.update({key.autotune_key: wrong}))
    calls = []
    monkeypatch.setattr(tuner.fn, 'run', lambda *args, **kwargs: calls.append(kwargs))
    def forbidden(*args, **kwargs):
        raise AssertionError('single-config BI must not benchmark or select disk winners')
    monkeypatch.setattr(tuner, '_bench', forbidden)
    monkeypatch.setattr(tuner, 'check_disk_cache', forbidden)
    x = torch.zeros(8, 128)
    tuner.run(x=x, y=x.clone(), rstd=torch.empty(8), eps=1e-6, T=8, D=128, BD=128, NB=1)
    assert any(cfg is wrong for cfg in tuner.cache.values())
    assert calls[0]['BT'] == 8 and calls[0]['num_warps'] == 4 and calls[0]['num_stages'] == 3


def test_off_constructor_does_not_configure_fla(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant, kda
    monkeypatch.setattr(batch_invariant, 'is_batch_invariant_policy_enabled', lambda: False)
    def forbidden():
        raise AssertionError('OFF must keep its original FLA tuning policy')
    monkeypatch.setattr(kda, '_configure_invariant_kda_kernels', forbidden)
    kda.CudaKdaImpl()


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('rows', [1, 8, 33, 384, 2048])
def test_actual_fla_fixed_l2norm_matches_bare_jit_and_prefix(rows, dtype):
    from fla.modules.l2norm import l2norm_fwd, l2norm_fwd_kernel

    from lmdeploy.pytorch.backends.cuda.kda import _configure_invariant_kda_kernels
    _configure_invariant_kda_kernels()
    x = torch.randn(2048, 128, device='cuda', dtype=dtype)
    actual, _ = l2norm_fwd(x[:rows])
    full, _ = l2norm_fwd(x)
    expected = torch.empty_like(actual)
    rstd = torch.empty(rows, device='cuda')
    l2norm_fwd_kernel.fn[(triton.cdiv(rows, 8),)](
        x[:rows], expected, rstd, 1e-6, rows, 128, 128, triton.cdiv(rows, 65536), 8,
        num_warps=4, num_stages=3)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(actual.view(torch.uint8), full[:rows].view(torch.uint8))


def test_actual_fla_fixed_norm_graph_replay():
    from fla.modules.l2norm import l2norm_fwd

    from lmdeploy.pytorch.backends.cuda.kda import _configure_invariant_kda_kernels
    _configure_invariant_kda_kernels()
    x = torch.randn(2048, 128, device='cuda', dtype=torch.bfloat16)
    l2norm_fwd(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = l2norm_fwd(x)
    for _ in range(3):
        x.normal_()
        graph.replay()
        expected, _ = l2norm_fwd(x)
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
    graph.reset()
