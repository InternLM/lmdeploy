# Copyright (c) OpenMMLab. All rights reserved.
"""Check FlashKDA's packed activations and compact state ownership."""

import pytest
import torch


@pytest.mark.parametrize(('backend', 'checkpoint'), [('direct', False), ('direct', True), ('fla', False)])
@pytest.mark.parametrize('state_dtype', [torch.float32, torch.bfloat16])
def test_indexed_flashkda_prefill(backend, checkpoint, state_dtype):
    from lmdeploy.pytorch import envs

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Requires SM90.')
    from lmdeploy.pytorch.backends.cuda.flashkda import load_fla_flashkda_prefill, load_flashkda_prefill
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata
    from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_kda

    if backend == 'fla':
        if not envs.fla_flash_kda:
            pytest.skip('Enable FLA_FLASH_KDA to test the FLA wheel.')
        run = load_fla_flashkda_prefill()
    else:
        if not envs.flash_kda_lib:
            pytest.skip('Enable LMDEPLOY_FLASH_KDA_LIB to test the direct provider.')
        run = load_flashkda_prefill(envs.flash_kda_lib_path)
    torch.manual_seed(42)
    lengths = [0, 137, 79, 67, 65, 32, 81]
    heads, dim = 8, 128
    packed = torch.randn(1, sum(lengths), 3, heads, dim, device='cuda', dtype=torch.bfloat16)
    q, k, v = packed.unbind(2)
    gate = torch.randn_like(q).contiguous()
    beta = torch.randn(1, sum(lengths), heads, device='cuda', dtype=q.dtype)
    a_log = torch.randn(heads, device='cuda') / 8
    dt_bias = torch.randn(heads * dim, device='cuda')
    # Covers an empty row, shared sources, in-place advance, terminal snapshot
    # (both separate and coalesced), read-only unit zero and invalid sources.
    src = torch.tensor([1, 2, 3, 3, 0, -1, 99], device='cuda')
    dst = torch.tensor([1, 2, 4, 5, 6, 7, 8], device='cuda')
    cp = [-1, 10, 11, 5, 0, 12, 13] if checkpoint else None
    offsets = [0, 64, 79, 67, 0, 32, 64] if checkpoint else None
    meta = SSMPrefillMetadata.from_lengths(
        lengths, [0] * len(lengths), checkpoint_ids=cp, checkpoint_offsets=offsets).to_device('cuda')
    backing = torch.randn(14, 2, heads, dim, dim, device='cuda', dtype=state_dtype) / 8
    backing[0].zero_()
    before = backing.clone()
    pool = backing[:, 1]

    def candidate():
        return run(q, k, v, gate, beta, pool, src, dst, meta, a_log, dt_bias, -5.)

    def reference():
        expected = before.clone()
        out = indexed_chunk_kda(
            q, k, v, gate, beta, expected[:, 1], src, dst, A_log=a_log, dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
            safe_gate=True, lower_bound=-5., cu_seqlens=meta.cu_seqlens, chunk_indices=meta.chunk_indices,
            chunk_offsets=meta.chunk_offsets, checkpoint_ids=meta.checkpoint_ids,
            checkpoint_offsets=meta.checkpoint_offsets)
        return out, expected

    def compare(actual, expected):
        x, y = actual.float(), expected.float()
        assert (x - y).norm() <= .02 * y.norm()

    empty = SSMPrefillMetadata.from_lengths([0] * len(lengths), [0] * len(lengths)).to_device('cuda')
    result = run(q[:, :0], k[:, :0], v[:, :0], gate[:, :0], beta[:, :0], pool,
                 src, dst, empty, a_log, dt_bias, -5.)
    assert result.shape == q[:, :0].shape and torch.equal(backing, before)
    candidate()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = candidate()
    for source in (2, 3):
        src[1] = source
        packed.mul_(.75)
        backing.copy_(before)
        output, expected = reference()
        graph.replay()
        for x, y in zip(captured.split(lengths, dim=1), output.split(lengths, dim=1)):
            compare(x, y)
        for unit in range(len(pool)):
            if torch.equal(expected[unit, 1], before[unit, 1]):
                assert torch.equal(pool[unit], before[unit, 1])
            else:
                compare(pool[unit], expected[unit, 1])
        assert torch.equal(backing[:, 0], before[:, 0])
        if checkpoint:
            assert torch.equal(pool[11], pool[4])

        if backend == 'direct':
            # Replay the same packed step into a supplied output with
            # identical source states, including interior checkpoints.
            expected_state = backing.clone()
            backing.copy_(before)
            bridge = torch.full_like(gate, float('nan'))
            result = run(q, k, v, gate, beta, pool, src, dst, meta, a_log, dt_bias, -5., out=bridge)
            assert result is bridge
            assert torch.equal(bridge.view(torch.uint8), captured.view(torch.uint8))
            assert torch.equal(backing.view(torch.uint8), expected_state.view(torch.uint8))


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_terminal_only_flashkda_omits_native_snapshot(dtype):
    from torch.utils._python_dispatch import TorchDispatchMode

    from lmdeploy.pytorch import envs
    if not envs.flash_kda_lib or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Enable the direct provider on SM90.')
    from lmdeploy.pytorch.backends.cuda.flashkda import load_flashkda_prefill
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata

    run = load_flashkda_prefill(envs.flash_kda_lib_path)
    snapshot_args = []

    class ObserveForward(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.ops._flashkda_C.fwd.default:
                # The dispatcher can omit trailing optional arguments equal to their defaults.
                bound = dict(zip((arg.name for arg in func._schema.arguments), args), **kwargs)
                snapshot_args.append((bound.get('checkpoint_state'), bound.get('checkpoint_offsets')))
            return func(*args, **kwargs)

    torch.manual_seed(53)
    lengths = [137, 64, 128]
    q, k, v = torch.randn(1, sum(lengths), 3, 2, 128, device='cuda', dtype=torch.bfloat16).unbind(2)
    gate = torch.randn_like(q).contiguous()
    beta = torch.randn(q.shape[:3], device='cuda', dtype=q.dtype)
    src = torch.tensor([1, 1, 2], device='cuda')
    dst = torch.tensor([3, 4, 5], device='cuda')
    a_log = torch.zeros(2, device='cuda')
    bias = torch.zeros(256, device='cuda')
    initial = torch.randn(7, 2, 128, 128, device='cuda', dtype=dtype)
    reference, actual = initial.clone(), initial.clone()
    plain = SSMPrefillMetadata.from_lengths(lengths, [0] * 3).to_device('cuda')
    terminal = SSMPrefillMetadata.from_lengths(lengths, [0] * 3, checkpoint_ids=[6, 4, -1],
                                               checkpoint_offsets=[137, 64, 64]).to_device('cuda')
    expected = run(q, k, v, gate, beta, reference, src, dst, plain, a_log, bias, -5.)
    with ObserveForward():
        output = run(q, k, v, gate, beta, actual, src, dst, terminal, a_log, bias, -5.)
    assert snapshot_args == [(None, None)]
    reference[6].copy_(reference[3])
    assert torch.equal(output, expected)
    assert torch.equal(actual, reference)


@pytest.mark.parametrize(('fla', 'direct', 'checkpoint', 'expected'), [
    (False, False, False, 'indexed'),
    (True, False, False, 'fla'),
    (True, False, True, 'indexed'),
    (False, True, False, 'direct'),
    (True, True, False, 'direct'),
    (True, True, True, 'direct'),
])
def test_indexed_flashkda_dispatch(monkeypatch, fla, direct, checkpoint, expected):
    from importlib.util import find_spec

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Requires SM90.')
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.backends.cuda import flashkda
    from lmdeploy.pytorch.kernels.cuda import indexed_chunk_gated_delta as chunk
    from tests.pytorch.kernel.test_compact_backend import _case

    calls = []

    def track(name, op):
        def run(*args, **kwargs):
            calls.append(name)
            return op(*args, **kwargs)
        return run

    monkeypatch.setenv('FLA_FLASH_KDA', str(int(fla)))
    monkeypatch.setattr(envs, 'fla_flash_kda', fla)
    monkeypatch.setattr(envs, 'flash_kda_lib', direct)
    monkeypatch.setattr(chunk, 'indexed_chunk_kda', track('indexed', chunk.indexed_chunk_kda))
    if fla and not direct:
        wheel = pytest.importorskip('flash_kda')
        monkeypatch.setattr(wheel, '_fwd_raw', track('fla', wheel._fwd_raw))
    if direct:
        if not envs.flash_kda_lib_path and find_spec('lmdeploy_flashkda') is None:
            pytest.skip('Requires the indexed FlashKDA provider.')
        load = flashkda.load_flashkda_prefill
        monkeypatch.setattr(flashkda, 'load_flashkda_prefill', lambda path: track('direct', load(path)))
    run, meta, _, conv, rec, _, _ = _case(monkeypatch, 'kda', [1, 72, 137], [0, 2048, 128], 1, checkpoint)
    before = rec[meta.ssm_state_meta.input_state_ids].clone()
    output = run(meta, conv, rec)
    assert calls == [expected]
    assert torch.isfinite(output).all()
    assert torch.equal(before, rec[meta.ssm_state_meta.input_state_ids])


@pytest.mark.parametrize(('switch', 'path', 'old_switch', 'old_path', 'enabled', 'library'), [
    (None, None, None, None, False, ''),
    ('1', None, None, None, True, ''),
    (None, '/new.so', None, None, True, '/new.so'),
    (None, None, '1', None, True, ''),
    (None, None, None, '/old.so', True, '/old.so'),
    ('0', '/new.so', '1', '/old.so', False, '/new.so'),
    ('1', '', '0', '/old.so', True, ''),
])
def test_flashkda_startup_env(monkeypatch, switch, path, old_switch, old_path, enabled, library):
    import runpy

    from lmdeploy.pytorch import envs

    for name, value in (
        ('LMDEPLOY_FLASH_KDA_LIB', switch),
        ('LMDEPLOY_FLASH_KDA_LIB_PATH', path),
        ('LMDEPLOY_GLM53_FLASHKDA', old_switch),
        ('LMDEPLOY_GLM53_FLASHKDA_LIBRARY', old_path),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    config = runpy.run_path(envs.__file__)
    assert config['flash_kda_lib'] is enabled
    assert config['flash_kda_lib_path'] == library


@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
@torch.inference_mode()
def test_pcg_prefill_conv_replay(index_dtype):
    """Use the existing indexed path as a bytewise oracle, including
    history."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Requires SM90.')
    from lmdeploy.pytorch.kernels.cuda.causal_conv1d import indexed_causal_conv1d_fwd

    torch.manual_seed(313)
    device = 'cuda'
    rows, channels = 8192, 24576
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn((1, rows, channels), dtype=torch.bfloat16, device=device)
        weights = torch.randn((channels, 4), device=device)
        seq = torch.zeros(rows, dtype=torch.int32, device=device)
        history = x.new_empty((32, channels, 3))
        active = history.clone()
        reference = history.clone()

        def ids(values):
            return torch.tensor(values, device=device, dtype=index_dtype)

        sources = ids([0, 2, 3, 4, 0, 2, 9, 10])
        ends = ids([11, 12, 13, 14, 15, 16, 9, 18])
        checkpoints = ids([20, 21, 22, 23, 24, 25, 26, 27])
        offsets = ids([0] * 8)
        cu = ids([0] * 8 + [rows])

        def run(pool, graph_path):
            return indexed_causal_conv1d_fwd(
                x.transpose(1, 2), weights, pool, sources, ends, seq_idx=seq, cu_seqlens=cu,
                activation='silu', checkpoint_ids=checkpoints, checkpoint_offsets=offsets, pcg_prefill=graph_path)

        def prepare(lengths):
            assert sum(lengths) == rows
            x.normal_()
            weights.normal_()
            history.normal_()
            history[0].zero_()
            active.copy_(history)
            reference.copy_(history)
            cu[1:].copy_(ids(lengths).cumsum(0))
            seq.copy_(torch.arange(len(lengths), dtype=torch.int32).repeat_interleave(torch.tensor(lengths)))
            offsets.copy_(ids([max(0, v - 1) for v in lengths]))

        layouts = [[1024] * 8, [0, 1, 2, 3, 4, 819, 2051, 5312], [1, 2, 4093, 7, 1, 1, 0, 4087],
                   [13, 3, 8, 15, 18, 4096, 2, 4037]]
        prepare(layouts[0])
        run(active, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run(active, True)
        for lengths in layouts:
            prepare(lengths)
            graph.replay()
            expected = run(reference, False)
            assert out.stride() == expected.stride()
            assert torch.equal(out.transpose(1, 2).view(torch.uint8), expected.transpose(1, 2).view(torch.uint8))
            assert torch.equal(active.view(torch.uint8), reference.view(torch.uint8))
            assert torch.equal(active[-1], history[-1])
