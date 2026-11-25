# Copyright (c) OpenMMLab. All rights reserved.
"""Speculative KDA ring: the batched flat path must match per-request calls.

The model feeds spec tokens request-blocked (flat index r*steps+s, matching
metadata.cu_seqlens = [0, steps, 2*steps, ...]) and expects the output back in
that same order, so this compares the batched kernel against one independent
call per request instead of against another batched variant.
"""
import pytest
import torch


def _setup():
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires Ascend NPU')
    from fla_npu.ops.ascendc import recurrent_kda

    states, ring, heads, dim, batch, num_spec = 12, 2, 8, 128, 5, 1
    steps = num_spec + 1
    torch.manual_seed(0)
    dev = 'npu'

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=dev)

    q, k, v = (rand(batch, steps, heads, dim) for _ in range(3))
    gate = rand(batch, steps, heads, dim) * 0.1
    beta = rand(batch, steps, heads)
    ops = dict(A_log=torch.rand(heads, dtype=torch.float32, device=dev),
               dt_bias=torch.rand(heads * dim, dtype=torch.float32, device=dev),
               layout='BSND', scale=dim**-0.5, output_final_state=False,
               inplace_final_state=True, state_v_first=True,
               use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
               use_beta_sigmoid_in_kernel=True, safe_gate=True,
               lower_bound=-5.0)
    pool = torch.randn(states, ring, heads, dim, dim, dtype=torch.float32,
                       device=dev)
    ids = torch.tensor([1, 3, 5, 7, 9], dtype=torch.int64, device=dev)
    history = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=dev)
    return recurrent_kda, dev, ring, batch, steps, q, k, v, gate, beta, ops, \
        pool, ids, history


def _flat(x):
    """[batch, steps, ...] -> [1, batch*steps, ...], request-blocked."""
    return x.reshape(1, -1, *x.shape[2:])


def _batched(recurrent_kda, ring, steps, q, k, v, gate, beta, ops, pool,
             ids, history):
    """Mirror AscendKdaImpl's ring-pool spec branch on flat tensors."""
    reqs = ids.numel()
    window = torch.arange(1, reqs + 1, dtype=torch.int32, device=q.device)
    step_cu = torch.arange(reqs + 1, dtype=torch.int32, device=q.device)
    outs, padded = [], None
    for step in range(steps):
        if padded is None:
            initial = pool[ids, (history + step).remainder(ring)].contiguous()
            padded = torch.cat([torch.zeros_like(initial[:1]), initial], dim=0)
        out, _ = recurrent_kda(
            q[:, step::steps].contiguous(), k[:, step::steps].contiguous(),
            v[:, step::steps].contiguous(), gate[:, step::steps].contiguous(),
            beta[:, step::steps].contiguous(), padded,
            cu_seqlens=step_cu, ssm_state_indices=window, **ops)
        outs.append(out)
        pool[ids, (history + step + 1).remainder(ring)] = padded[1:].to(
            pool.dtype)
    return torch.stack(outs, dim=2).reshape(q.shape)


def _single(recurrent_kda, dev, ring, steps, q, k, v, gate, beta, ops, pool,
            ids, history):
    """One independent call per request over its whole window."""
    outs = []
    for r, sid in enumerate(ids.tolist()):
        bank = torch.zeros(steps + 1, *pool.shape[2:], dtype=pool.dtype,
                           device=dev)
        bank[1] = pool[sid, int(history[r].item()) % ring]
        # one token per row; the op rejects a 1-D index on a multi-token seq
        table = torch.arange(1, steps + 1, dtype=torch.int64,
                             device=dev)[None, :].contiguous()
        cu = torch.tensor([0, steps], dtype=torch.int32, device=dev)
        sl = slice(r * steps, (r + 1) * steps)
        out, _ = recurrent_kda(q[:, sl].contiguous(), k[:, sl].contiguous(),
                               v[:, sl].contiguous(), gate[:, sl].contiguous(),
                               beta[:, sl].contiguous(), bank,
                               cu_seqlens=cu, ssm_state_indices=table, **ops)
        outs.append(out)
        # a single chained call only materialises the window's final state
        pool[sid, int((history[r] + steps).item()) % ring] = bank[steps].to(
            pool.dtype)
    return torch.cat(outs, dim=1)


def test_batched_flat_path_matches_per_request_calls():
    (recurrent_kda, dev, ring, batch, steps, q, k, v, gate, beta, ops, pool,
     ids, history) = _setup()
    ref, got = pool.clone(), pool.clone()
    out_ref = _single(recurrent_kda, dev, ring, steps, _flat(q), _flat(k),
                      _flat(v), _flat(gate), _flat(beta), ops, ref, ids,
                      history)
    out_got = _batched(recurrent_kda, ring, steps, _flat(q), _flat(k),
                       _flat(v), _flat(gate), _flat(beta), ops, got, ids,
                       history)
    assert torch.equal(out_ref, out_got)
    final = (history + steps).remainder(ring)
    assert torch.equal(ref[ids, final], got[ids, final])
